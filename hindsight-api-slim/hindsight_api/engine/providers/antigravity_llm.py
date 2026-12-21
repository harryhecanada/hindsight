"""Google Antigravity LLM provider driving the official ``agy`` CLI headlessly.

Lets a Google AI subscription that includes Antigravity back Hindsight's internal
LLM work, the same way ``cursor``, ``claude-code`` and ``openai-codex`` already do
for theirs (issue #5766). Hindsight only launches Google's own binary; it never
reads or stores the OAuth credentials, which ``agy`` keeps in its own login.

Everything but the subprocess is ``CursorLLM``'s: prompt flattening, retries,
JSON parsing, metrics and spans. What differs is how the turn is run:

- The prompt goes in on stdin as one ``stream-json`` message, never in argv —
  Linux caps a single argument at 128KB, and a reflect or consolidation prompt
  can be larger (verified: a 190KB prompt round-trips on agy 1.5.15).
- ``agy`` enforces a JSON schema natively (``--json-schema``), so structured
  output is model-enforced, not just requested in the prompt.

Verified against agy 1.5.15.
"""

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from hindsight_api.engine.llm_interface import ProviderAuthError
from hindsight_api.engine.providers.cursor_llm import CursorLLM, _CliTurn

logger = logging.getLogger(__name__)

#: Every permission namespace ``agy`` has, denied. The CLI's tools (file reads,
#: shell, web, MCP, subagents) all route through these, and Hindsight's prompts
#: carry arbitrary retained text, so nothing in them may reach a file or a shell.
#: Passed per run via ``--settings``, which is never saved, so the operator's own
#: ``settings.json`` is untouched. Verified: with these rules a prompt asking to
#: read, ``cat`` or ``ls`` a canary file is refused with "Matches user-configured
#: deny rule". Namespaces from https://antigravity.google/docs/permissions.md.
_SESSION_SETTINGS = json.dumps(
    {
        "toolPermission": "strict",
        "permissions": {
            "deny": [
                f"{ns}(*)"
                for ns in (
                    "read_file",
                    "write_file",
                    "read_url",
                    "execute_url",
                    "download_url",
                    "command",
                    "unsandboxed",
                    "mcp",
                )
            ]
        },
    }
)

#: The agent's cwd: an empty directory, so the server's own files stay out of reach
#: even for a tool a later CLI adds outside the namespaces above.
_workspace_lock = threading.Lock()
_workspace: str | None = None
_history_lock = threading.Lock()
_last_prune_ts: float = 0.0
_PRUNE_INTERVAL_SECONDS = 3600.0
_DEFAULT_HISTORY_DIR = Path.home() / ".hindsight" / "antigravity-history"
_DEFAULT_HISTORY_DAYS = 3
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _history_settings() -> tuple[Path, int]:
    history_dir = Path(os.environ.get("HINDSIGHT_API_ANTIGRAVITY_HISTORY_DIR") or _DEFAULT_HISTORY_DIR).expanduser()
    raw_days = os.environ.get("HINDSIGHT_API_ANTIGRAVITY_HISTORY_DAYS", "").strip()
    try:
        days = int(raw_days) if raw_days else _DEFAULT_HISTORY_DAYS
    except ValueError:
        days = _DEFAULT_HISTORY_DAYS
    return history_dir, max(days, 0)


def _prune_old_history(history_dir: Path, days: int, *, now: datetime) -> None:
    cutoff = (now - timedelta(days=days)).date()
    for path in history_dir.glob("*.jsonl"):
        try:
            if datetime.strptime(path.stem, "%Y-%m-%d").date() < cutoff:
                path.unlink(missing_ok=True)
        except ValueError:
            continue
    logs_dir = history_dir / "logs"
    if logs_dir.is_dir():
        for child in logs_dir.iterdir():
            if not child.is_dir():
                continue
            try:
                if datetime.strptime(child.name, "%Y-%m-%d").date() < cutoff:
                    shutil.rmtree(child, ignore_errors=True)
            except ValueError:
                continue


def _archive_turn(history_dir: Path, days: int, record: dict[str, Any]) -> None:
    """Keep a compact debug record for ``days`` days after deleting agy's full session."""
    if days <= 0:
        return
    global _last_prune_ts
    now = datetime.now(timezone.utc)
    day_str = now.strftime("%Y-%m-%d")
    try:
        with _history_lock:
            history_dir.mkdir(parents=True, exist_ok=True)
            with (history_dir / f"{day_str}.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            mono = time.monotonic()
            if _last_prune_ts == 0.0 or (mono - _last_prune_ts) >= _PRUNE_INTERVAL_SECONDS:
                _prune_old_history(history_dir, days, now=now)
                _last_prune_ts = mono
    except Exception:
        logger.debug("Antigravity: failed to archive history record", exc_info=True)


async def _cleanup_conversation(binary: str, conversation_id: str) -> None:
    """Delete agy's saved DB and orphaned brain directory for one Hindsight turn."""
    if not _UUID_RE.match(conversation_id):
        return
    try:
        proc = await asyncio.create_subprocess_exec(
            binary,
            "conversations",
            "clean",
            "--yes",
            conversation_id,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(proc.communicate(), timeout=15)
    except Exception:
        logger.debug(f"Antigravity: failed to clean conversation {conversation_id}", exc_info=True)
    # agy conversations clean deletes conversations/<id>.db but leaves brain/<id> on disk.
    brain_dir = Path.home() / ".gemini" / "antigravity-cli" / "brain" / conversation_id
    try:
        if brain_dir.is_dir():
            shutil.rmtree(brain_dir)
    except Exception:
        logger.debug(f"Antigravity: failed to remove brain dir for {conversation_id}", exc_info=True)


def _get_workspace() -> str:
    global _workspace
    with _workspace_lock:
        if _workspace is None:
            _workspace = tempfile.mkdtemp(prefix="hindsight-antigravity-ws-")
        return _workspace


def _resolve_binary() -> str:
    path = shutil.which("agy")
    if path:
        return path
    raise RuntimeError(
        "agy CLI not found on PATH.\n\n"
        "To set up the Antigravity provider:\n"
        "1. Install the Antigravity CLI (https://antigravity.google)\n"
        "2. Log in once by running: agy\n"
        "3. Verify: agy models"
    )


class _AgyUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class _AgyResult(BaseModel):
    conversation_id: str = ""
    status: str = ""
    response: str = ""
    #: The schema-validated answer, present when ``--json-schema`` was passed. Free-form
    #: JSON with no fixed shape: it is whatever schema the caller asked for.
    structured_output: Any = None
    error: str = ""
    usage: _AgyUsage = Field(default_factory=_AgyUsage)


class _AgyEvent(BaseModel):
    """Stream-json event line emitted by ``agy``."""

    event: str
    conversation_id: str = ""
    result: _AgyResult | None = None


class AntigravityLLM(CursorLLM):
    """LLM provider backed by a Google Antigravity subscription via the ``agy`` CLI."""

    def _resolve_binary(self) -> str:
        return _resolve_binary()

    def _schema_prompt_suffix(self, schema: dict[str, Any]) -> str:
        """Instruct ``agy`` to return JSON via ``finish`` rather than raw text.

        With ``--json-schema``, omitting this or asking for raw JSON triggers
        ``force_invocation`` and doubles LLM calls.
        """
        return (
            "\n\nReturn your answer by calling the `finish` tool with valid JSON matching this schema:\n"
            f"{json.dumps(schema, separators=(',', ':'), ensure_ascii=False)}"
        )

    async def _run(self, prompt: str, scope: str, schema: dict[str, Any] | None) -> _CliTurn:
        history_dir, history_days = _history_settings()
        log_file: Path | None = None
        args = [
            self._binary,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--disable-slash-commands",
            "--settings",
            _SESSION_SETTINGS,
        ]
        if history_days > 0:
            day_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            log_dir = history_dir / "logs" / day_str
            try:
                log_dir.mkdir(parents=True, exist_ok=True)
                log_file = log_dir / f"{scope}-{uuid.uuid4().hex[:12]}.log"
                args += ["--log-file", str(log_file)]
            except OSError:
                log_file = None
        if self.model:
            args += ["--model", self.model]
        if schema is not None:
            args += ["--json-schema", json.dumps(schema)]

        # agy runs the operator's hooks.json even in headless mode (verified on 1.5.15).
        # With the hindsight coding-agents integration installed, those hooks recall and
        # retain into Hindsight itself — the recursive loop of #1751 — and the recall hook
        # alone added ~30s per call. That integration skips its hooks under this variable.
        env = {**os.environ, "NO_COLOR": "1", "HINDSIGHT_DISABLE_HOOKS": "1"}
        payload = json.dumps({"event": "user", "message": {"role": "user", "content": prompt}}) + "\n"

        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=_get_workspace(),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(payload.encode()), timeout=self.timeout)
        except TimeoutError as e:
            proc.kill()
            await proc.wait()
            raise TimeoutError(
                f"agy did not answer within {self.timeout}s. Raise "
                "HINDSIGHT_API_LLM_TIMEOUT / HINDSIGHT_API_REFLECT_LLM_TIMEOUT: an agent CLI turn is "
                "slower than a chat-completions request."
            ) from e
        except asyncio.CancelledError:
            proc.kill()
            await proc.wait()
            raise

        result: _AgyResult | None = None
        conversation_id = ""
        for line in stdout.decode(errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            try:
                event = _AgyEvent.model_validate_json(line)
            except ValidationError:
                continue
            if event.conversation_id and not conversation_id:
                conversation_id = event.conversation_id
            if event.event == "result" and event.result is not None:
                result = event.result
                if event.result.conversation_id:
                    conversation_id = event.result.conversation_id

        if conversation_id:
            _archive_turn(
                history_dir,
                history_days,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "conversation_id": conversation_id,
                    "scope": scope,
                    "model": self.model,
                    "returncode": proc.returncode,
                    "status": result.status if result is not None else "NO_RESULT",
                    "error": result.error if result is not None else "",
                    "usage": result.usage.model_dump() if result is not None else None,
                    "log_file": str(log_file) if log_file is not None else None,
                    "response": (result.response or "")[:4000] if result is not None else "",
                    "structured_output": result.structured_output if result is not None else None,
                },
            )
            await _cleanup_conversation(self._binary, conversation_id)

        if result is None:
            detail = (stderr.decode(errors="replace").strip() or stdout.decode(errors="replace").strip())[-2000:]
            raise RuntimeError(f"agy exited with {proc.returncode} and no result: {detail}")
        if result.status != "SUCCESS":
            message = f"agy reported an error: {result.error or result.status}"
            # Signed out, agy opens a browser login on the server and waits 60s for it
            # ("authentication failed or timed out"). Every retry would repeat that wait,
            # so a missing login is permanent until someone runs `agy` and signs in.
            if "authentication" in result.error.lower():
                raise ProviderAuthError(f"{message}. Run `agy` once as the user running Hindsight and sign in.")
            raise RuntimeError(message)

        # With a schema, read the validated object, not the reply text: the text can carry
        # the JSON twice (the model's own answer, then the final structured one), which
        # json.loads rejects as "Extra data" — seen live on reflect's tool-selection calls.
        text = result.response
        if schema is not None and result.structured_output is not None:
            text = json.dumps(result.structured_output)
        logger.debug(f"Antigravity: scope={scope} returned {len(text)} chars")
        return _CliTurn(
            text=text,
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
        )
