"""Unit tests for the Antigravity (``agy`` CLI) LLM provider.

The CLI is a fake subprocess. Retries and JSON parsing are CursorLLM's and tested
there; what is tested here is the seam specific to ``agy``: the prompt on stdin as a
stream-json message, the native schema flag, the denied tools, the disabled hooks,
and finding the ``result`` event in the output stream.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from hindsight_api.config import PROVIDER_DEFAULT_MODELS
from hindsight_api.engine.llm_interface import ProviderAuthError
from hindsight_api.engine.llm_wrapper import create_llm_provider, requires_api_key
from hindsight_api.engine.providers.antigravity_llm import AntigravityLLM


class _Answer(BaseModel):
    answer: str


class _FakeProc:
    def __init__(self, stdout: str, returncode: int = 0) -> None:
        self._stdout = stdout.encode()
        self.returncode = returncode
        self.stdin_payload: bytes | None = None
        self.killed = False

    async def communicate(self, payload: bytes | None = None):
        self.stdin_payload = payload
        return self._stdout, b""

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> None:
        return None


class _HangingProc(_FakeProc):
    async def communicate(self, payload: bytes | None = None):
        await asyncio.sleep(10)
        raise AssertionError("should have timed out")


@dataclass
class _Spawned:
    """What the provider handed to ``create_subprocess_exec``, one entry per call."""

    procs: list[_FakeProc] = field(default_factory=list)
    args: list[list[str]] = field(default_factory=list)
    envs: list[dict[str, str]] = field(default_factory=list)


def _stream(response: str, status: str = "SUCCESS", error: str = "", structured: Any = None) -> str:
    result = {
        "status": status,
        "response": response,
        "structured_output": structured,
        "error": error,
        "usage": {"input_tokens": 900, "output_tokens": 12, "thinking_tokens": 0},
    }
    return (
        json.dumps({"event": "init", "tools": ["view_file"]})
        + "\n"
        + json.dumps({"event": "result", "result": result})
        + "\n"
    )


async def _call(
    stdout: str,
    *,
    spawned: _Spawned,
    proc_cls: type[_FakeProc] = _FakeProc,
    timeout: float | None = None,
    max_retries: int = 0,
    **kwargs: Any,
) -> Any:
    with patch("hindsight_api.engine.providers.antigravity_llm.shutil.which", return_value="/usr/bin/agy"):
        llm = AntigravityLLM(
            provider="antigravity", api_key="", base_url="", model="gemini-3.8-flash-low", timeout=timeout
        )
    seen = spawned

    async def fake_exec(*args, **kw):
        seen.args.append(list(args))
        seen.envs.append(kw["env"])
        seen.procs.append(proc_cls(stdout))
        return seen.procs[-1]

    with patch("hindsight_api.engine.providers.antigravity_llm.asyncio.create_subprocess_exec", fake_exec):
        result = await llm.call(
            messages=[{"role": "user", "content": "hi"}], max_retries=max_retries, initial_backoff=0, **kwargs
        )
    return result


@pytest.mark.asyncio
async def test_prompt_goes_on_stdin_with_tools_denied_and_hooks_off():
    seen = _Spawned()
    result = await _call(_stream("hello"), spawned=seen)
    assert result.content == "hello"
    assert result.usage.input_tokens == 900 and result.usage.output_tokens == 12

    payload = json.loads(seen.procs[0].stdin_payload)
    assert payload == {"event": "user", "message": {"role": "user", "content": "hi"}}
    args = seen.args[0]
    assert "hi" not in args  # never in argv: Linux caps one argument at 128KB
    assert args[args.index("--model") + 1] == "gemini-3.8-flash-low"
    settings = json.loads(args[args.index("--settings") + 1])
    assert "command(*)" in settings["permissions"]["deny"]
    assert "read_file(*)" in settings["permissions"]["deny"]
    assert seen.envs[0]["HINDSIGHT_DISABLE_HOOKS"] == "1"


@pytest.mark.asyncio
async def test_structured_output_passes_the_schema_flag_and_parses_the_reply():
    seen = _Spawned()
    result = await _call(_stream('{"answer": "42"}'), response_format=_Answer, spawned=seen)
    assert result.content == _Answer(answer="42")
    schema = json.loads(seen.args[0][seen.args[0].index("--json-schema") + 1])
    assert "answer" in schema["properties"]
    prompt = json.loads(seen.procs[0].stdin_payload)["message"]["content"]
    assert "finish" in prompt
    assert "Respond with ONLY the JSON" not in prompt


@pytest.mark.asyncio
async def test_structured_output_wins_over_a_reply_that_repeats_the_json():
    # Seen live: the reply text held the JSON twice, which json.loads rejects.
    doubled = '{"answer": "42"}\n{"answer":"42"}'
    result = await _call(_stream(doubled, structured={"answer": "42"}), response_format=_Answer, spawned=_Spawned())
    assert result.content == _Answer(answer="42")


@pytest.mark.asyncio
async def test_a_trailing_comma_is_repaired_without_a_retry():
    """#7231: a reply with a small slip (and no structured_output) is repaired, not re-run."""
    spawned = _Spawned()
    result = await _call(_stream('{"answer": "42",}'), response_format=_Answer, spawned=spawned, max_retries=2)
    assert result.content == _Answer(answer="42")
    assert len(spawned.procs) == 1


@pytest.mark.asyncio
async def test_error_result_raises():
    with pytest.raises(RuntimeError, match="quota exceeded"):
        await _call(_stream("", status="ERROR", error="quota exceeded"), spawned=_Spawned())


@pytest.mark.asyncio
async def test_missing_login_is_permanent_and_not_retried():
    # Signed out, each attempt waits 60s on a browser login: retrying only multiplies that.
    spawned = _Spawned()
    with pytest.raises(ProviderAuthError, match="sign in"):
        await _call(
            _stream("", status="ERROR", error="authentication failed or timed out"), spawned=spawned, max_retries=3
        )
    assert len(spawned.procs) == 1


@pytest.mark.asyncio
async def test_timeout_kills_the_child_and_names_the_timeout_setting():
    spawned = _Spawned()
    with pytest.raises(TimeoutError, match="HINDSIGHT_API_LLM_TIMEOUT"):
        await _call("", spawned=spawned, proc_cls=_HangingProc, timeout=0.05)
    assert spawned.procs[0].killed


@pytest.mark.asyncio
async def test_output_without_result_event_raises():
    with pytest.raises(RuntimeError, match="no result"):
        await _call("not json\n", spawned=_Spawned())


def test_provider_is_registered():
    assert not requires_api_key("antigravity")
    assert PROVIDER_DEFAULT_MODELS["antigravity"]
    with patch("hindsight_api.engine.providers.antigravity_llm.shutil.which", return_value="/usr/bin/agy"):
        llm = create_llm_provider(provider="antigravity", api_key="", base_url="", model="m", reasoning_effort="low")
    assert isinstance(llm, AntigravityLLM)


@pytest.mark.asyncio
async def test_archives_history_cleans_conversation_and_prunes_old_files(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from hindsight_api.engine.providers import antigravity_llm

    history_dir = tmp_path / "history"
    old_day = (datetime.now(timezone.utc) - timedelta(days=5)).strftime("%Y-%m-%d")
    old_jsonl = history_dir / f"{old_day}.jsonl"
    old_log_dir = history_dir / "logs" / old_day
    old_log_dir.mkdir(parents=True)
    old_jsonl.write_text("{}\n")
    (old_log_dir / "old.log").write_text("old")

    conv_id = "12345678-1234-1234-1234-123456789abc"
    fake_home = tmp_path / "home"
    brain_dir = fake_home / ".gemini" / "antigravity-cli" / "brain" / conv_id
    brain_dir.mkdir(parents=True)
    (brain_dir / "note.txt").write_text("x")

    monkeypatch.setenv("HINDSIGHT_API_ANTIGRAVITY_HISTORY_DIR", str(history_dir))
    monkeypatch.setenv("HINDSIGHT_API_ANTIGRAVITY_HISTORY_DAYS", "3")
    monkeypatch.setattr(antigravity_llm.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(antigravity_llm, "_last_prune_ts", 0.0)

    stream = (
        json.dumps({"event": "init", "conversation_id": conv_id})
        + "\n"
        + json.dumps(
            {
                "event": "result",
                "result": {
                    "conversation_id": conv_id,
                    "status": "SUCCESS",
                    "response": "ok",
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                },
            }
        )
        + "\n"
    )
    spawned = _Spawned()
    result = await _call(stream, spawned=spawned)
    assert result.content == "ok"

    assert len(spawned.args) == 2
    assert spawned.args[1][1:] == ["conversations", "clean", "--yes", conv_id]
    assert not brain_dir.exists()
    assert not old_jsonl.exists()
    assert not old_log_dir.exists()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    records = (history_dir / f"{today}.jsonl").read_text().splitlines()
    assert len(records) == 1
    assert json.loads(records[0])["conversation_id"] == conv_id


@pytest.mark.asyncio
async def test_invalid_conversation_id_is_not_cleaned(tmp_path, monkeypatch):
    from hindsight_api.engine.providers import antigravity_llm

    conv_id = "../escape"
    monkeypatch.setenv("HINDSIGHT_API_ANTIGRAVITY_HISTORY_DIR", str(tmp_path / "history"))
    monkeypatch.setattr(antigravity_llm, "_last_prune_ts", 0.0)
    stream = (
        json.dumps({"event": "init", "conversation_id": conv_id})
        + "\n"
        + json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "ok"}})
        + "\n"
    )
    spawned = _Spawned()
    await _call(stream, spawned=spawned)
    assert len(spawned.args) == 1
