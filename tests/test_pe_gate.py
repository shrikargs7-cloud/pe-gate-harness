"""Local unit, concurrency (12 sessions), cancellation, and helper script tests."""

from __future__ import annotations

import asyncio
import json
import pathlib
import subprocess
import sys
import types
import zipfile
from typing import Any

import openai
import pytest
import taskbridge

from harness.config import PEGateConfig
from harness.ledger import classify_corpus
from harness.llm_client import Reply, marked, strip_images
from harness.orchestrator import (
    extract_contract_json,
    solve,
    verdict_has_critical_only_minor,
    verdict_is_pass,
)
from harness.tools_sandbox import (
    AUDIT_SPREADSHEETS_SCRIPT,
    VERIFY_DELIVERABLES_SCRIPT,
)


# ── Mock Helpers ─────────────────────────────────────────────────────────────


class MockSession:
  """In-memory taskbridge.Session double supporting async exec & file I/O."""

  def __init__(
      self,
      session_id: str,
      instruction: str,
      *,
      workdir: str = "/app",
      time_left_sec: float | None = 3600.0,
      cancel_on_exec_count: int | None = None,
  ) -> None:
    self.session = session_id
    self.instruction = instruction
    self.workdir = workdir
    self.limits = {"agent_timeout_sec": 21600, "exec_timeout_sec": 600}
    self.mcp_servers: list[dict[str, Any]] = []
    self.final_message = ""
    self.files: dict[str, bytes] = {}
    self.logs: list[str] = []
    self.usages: list[tuple[str, int, int, int]] = []
    self._time_left = time_left_sec
    self._exec_count = 0
    self._cancel_on = cancel_on_exec_count

  def time_left(self) -> float | None:
    return self._time_left

  async def log(self, text: str) -> None:
    self.logs.append(text)

  async def usage(
      self, model: str, inp: int, out: int, cached: int = 0
  ) -> None:
    self.usages.append((model, inp, out, cached))

  async def read_file(self, path: str) -> bytes:
    if path not in self.files:
      raise taskbridge.TaskError(f"file not found: {path}")
    return self.files[path]

  async def write_file(
      self, path: str, data: str | bytes, append: bool = False
  ) -> int:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    if append and path in self.files:
      self.files[path] += raw
    else:
      self.files[path] = raw
    return len(self.files[path])

  async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
    self._exec_count += 1
    if self._cancel_on is not None and self._exec_count >= self._cancel_on:
      raise taskbridge.Cancelled("timeout")
    if "inventory.py" in command:
      payload = {
          "files": [
              {"path": "/app/drawings/S101_Rev0.pdf", "ext": ".pdf", "size": 50000, "mtime": 100},
              {"path": "/app/drawings/S101_Rev2_IFC.pdf", "ext": ".pdf", "size": 52000, "mtime": 200},
              {"path": "/app/specs/calc_inputs.csv", "ext": ".csv", "size": 1200, "mtime": 200},
          ],
          "truncated": False,
          "cli_tools": {"python3": "/usr/bin/python3", "pdftoppm": "/usr/bin/pdftoppm"},
          "python_packages": ["numpy", "openpyxl"],
      }
      return {"exit_code": 0, "output": json.dumps(payload), "truncated": False, "timed_out": False}
    if "verify_deliverables.py" in command:
      contract = json.loads(self.files.get("/tmp/_pegate/contract.json", b"{}").decode("utf-8"))
      missing = []
      for d in contract.get("deliverables") or []:
        p = d.get("path")
        if p and p not in self.files:
          missing.append(f"Missing required deliverable file: {p}")
      rep = {"ok": not missing, "checked": [], "critical_issues": missing, "warnings": []}
      return {"exit_code": 0, "output": json.dumps(rep), "truncated": False, "timed_out": False}
    return {"exit_code": 0, "output": f"ran: {command}", "truncated": False, "timed_out": False}


class _FakeStream:
  def __init__(self, chunks: list[Any]) -> None:
    self._chunks = chunks

  def __aiter__(self):
    async def _gen():
      for c in self._chunks:
        yield c
    return _gen()


def _text_chunk(text: str, finish: str = "stop", inp: int = 100, out: int = 50) -> Any:
  delta = types.SimpleNamespace(content=text, tool_calls=None, model_extra={})
  choice = types.SimpleNamespace(delta=delta, finish_reason=finish)
  usage = types.SimpleNamespace(
      prompt_tokens=inp,
      completion_tokens=out,
      prompt_tokens_details=types.SimpleNamespace(cached_tokens=10),
  )
  return types.SimpleNamespace(choices=[choice], usage=usage)


def _tool_chunk(call_id: str, name: str, args_json: str) -> Any:
  fn = types.SimpleNamespace(name=name, arguments=args_json, model_extra={})
  tc = types.SimpleNamespace(index=0, id=call_id, function=fn, model_extra={})
  delta = types.SimpleNamespace(content=None, tool_calls=[tc], model_extra={})
  choice = types.SimpleNamespace(delta=delta, finish_reason="tool_calls")
  usage = types.SimpleNamespace(
      prompt_tokens=120,
      completion_tokens=40,
      prompt_tokens_details=types.SimpleNamespace(cached_tokens=20),
  )
  return types.SimpleNamespace(choices=[choice], usage=usage)


class ScriptedOpenAIClient:
  """Per-session scripted streaming OpenAI client double."""

  def __init__(self, script: list[Any]) -> None:
    self._script = list(script)
    self.calls: list[dict[str, Any]] = []
    self.chat = types.SimpleNamespace(
        completions=types.SimpleNamespace(create=self._create)
    )

  async def _create(self, **kwargs: Any) -> Any:
    self.calls.append(kwargs)
    if not self._script:
      return _FakeStream([_text_chunk("PASS")])
    nxt = self._script.pop(0)
    if isinstance(nxt, Exception):
      raise nxt
    return _FakeStream([nxt])

  async def close(self) -> None:
    pass


# ── Unit Tests ───────────────────────────────────────────────────────────────


def test_revision_ledger_flags_superseded_and_governing() -> None:
  entries = [
      {"path": "/app/drawings/S101_Rev0.pdf", "ext": ".pdf", "size": 100, "mtime": 1},
      {"path": "/app/drawings/S101_Rev1.pdf", "ext": ".pdf", "size": 110, "mtime": 2},
      {"path": "/app/drawings/S101_Rev2_IFC.pdf", "ext": ".pdf", "size": 120, "mtime": 3},
      {"path": "/app/archive/old_loads.xlsx", "ext": ".xlsx", "size": 50, "mtime": 1},
      {"path": "/app/specs/Addendum_1_Specs.pdf", "ext": ".pdf", "size": 90, "mtime": 4},
      {"path": "/app/data/soil_borings.csv", "ext": ".csv", "size": 80, "mtime": 2},
  ]
  res = classify_corpus(entries)
  superseded_paths = {x["path"] for x in res["superseded_files"]}
  governing_paths = {x["path"] for x in res["governing_files"]}

  assert "/app/drawings/S101_Rev0.pdf" in superseded_paths
  assert "/app/drawings/S101_Rev1.pdf" in superseded_paths
  assert "/app/archive/old_loads.xlsx" in superseded_paths
  assert "/app/drawings/S101_Rev2_IFC.pdf" in governing_paths
  assert "/app/specs/Addendum_1_Specs.pdf" in governing_paths
  assert len(res["revision_groups"]) == 1


def test_contract_extraction_and_verdict_parsing() -> None:
  plan = """
Here is the contract:
```json contract
{
  "discipline": "Structural",
  "deliverables": [{"path": "/app/out/report.md", "format": "md"}],
  "safety_gates": [{"name": "Diaphragm shear DCR", "limit": "DCR <= 1.0"}]
}
```
Step 1: Compute loads.
"""
  c = extract_contract_json(plan)
  assert c is not None
  assert c["discipline"] == "Structural"
  assert c["deliverables"][0]["path"] == "/app/out/report.md"

  assert verdict_is_pass("PASS")
  assert verdict_is_pass(" **PASS.** \n")
  assert not verdict_is_pass("CRITICAL: missing file")
  assert verdict_has_critical_only_minor("MINOR: tidy header formatting")
  assert not verdict_has_critical_only_minor("CRITICAL: DCR 1.2 > 1.0\nMINOR: typo")


def test_claude_cache_marking_and_image_fallback() -> None:
  msgs = [
      {"role": "system", "content": "sys"},
      {
          "role": "user",
          "content": [
              {"type": "text", "text": "Inspect title block"},
              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
          ],
      },
  ]
  m = marked(msgs, cache_mark=True)
  assert m[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
  assert m[1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
  # Original messages must remain untouched
  assert isinstance(msgs[0]["content"], str)

  changed = strip_images(msgs)
  assert changed is True
  assert isinstance(msgs[1]["content"], str)
  assert "image attachment omitted" in msgs[1]["content"]


def test_reply_filters_unsigned_thinking_and_keeps_gemini_extra() -> None:
  r = Reply()
  r.text = "done"
  r.extra = {
      "thinking_blocks": [
          {"type": "thinking", "thinking": "unsigned"},
          {"type": "thinking", "thinking": "signed", "signature": "sig123"},
      ],
      "extra_content": {"google": {"thought_signature": "tsig"}},
  }
  msg = r.message()
  assert len(msg["thinking_blocks"]) == 1
  assert msg["thinking_blocks"][0]["signature"] == "sig123"
  assert msg["extra_content"]["google"]["thought_signature"] == "tsig"


@pytest.mark.asyncio
async def test_pe_gate_catches_missing_deliverable_and_repairs() -> None:
  session = MockSession("sess-repair", "Produce /app/out/calc.md with DCR <= 1.0")
  cfg = PEGateConfig(
      model_name="claude-opus-5-5",
      base_url="http://localhost:4000/v1",
      api_key="test",
      reasoning_effort="max",
      ablation_rung="R3",
  )

  plan_reply = _text_chunk(
      '```json contract\n{"discipline":"Structural","deliverables":[{"path":"/app/out/calc.md","format":"md"}],"safety_gates":[{"name":"DCR","limit":"<= 1.0"}]}\n```\nPlan ready.'
  )
  # Worker finishes prematurely WITHOUT writing /app/out/calc.md
  worker_premature = _text_chunk("Done! Summary written.")
  # Verifier Round 1 sees Deterministic Gate failure -> flags CRITICAL
  verifier_fail = _text_chunk("CRITICAL:\n1. Missing /app/out/calc.md")
  # Worker Repair Round 1 writes the file, then summarizes
  worker_fix_call = _tool_chunk(
      "c1", "write_file", json.dumps({"path": "/app/out/calc.md", "content": "DCR = 0.72 <= 1.0 PASS"})
  )
  worker_fix_done = _text_chunk("Fixed: wrote /app/out/calc.md with DCR = 0.72.")
  # Verifier Round 2 passes!
  verifier_pass = _text_chunk("PASS")

  client = ScriptedOpenAIClient([
      plan_reply,
      worker_premature,
      verifier_fail,
      worker_fix_call,
      worker_fix_done,
      verifier_pass,
  ])
  final = await solve(session, config=cfg, openai_client=client)

  assert "/app/out/calc.md" in session.files
  assert "DCR = 0.72" in final
  tel_lines = [l for l in session.logs if l.startswith("[PEGATE_TELEMETRY]")]
  assert len(tel_lines) == 1
  tel = json.loads(tel_lines[0].split(" ", 1)[1])
  assert tel["deterministic_gate_failures"] == 1
  assert tel["adversarial_gate_catches"] == 1
  assert tel["repair_rounds"] == 1
  assert tel["superseded_files_flagged"] == 1
  assert tel["exit_reason"] == "completed"


@pytest.mark.asyncio
async def test_12_concurrent_sessions_are_isolated() -> None:
  async def run_one(idx: int) -> tuple[int, str, dict[str, bytes], dict[str, Any]]:
    path = f"/app/out/task_{idx}.md"
    session = MockSession(f"sess-{idx}", f"Write {path} for task {idx}")
    cfg = PEGateConfig(
        model_name="gemini-3.8-flash",
        base_url="http://localhost:4000/v1",
        api_key="test",
        reasoning_effort="high",
        ablation_rung="R3",
    )
    script = [
        _text_chunk(
            f'```json contract\n{{"discipline":"Civil","deliverables":[{{"path":"{path}","format":"md"}}],"safety_gates":[]}}\n```'
        ),
        _tool_chunk(f"call_{idx}", "write_file", json.dumps({"path": path, "content": f"result-{idx}"})),
        _text_chunk(f"Delivered {path} for task {idx}"),
        _text_chunk("PASS"),
    ]
    final = await solve(session, config=cfg, openai_client=ScriptedOpenAIClient(script))
    tel_line = [l for l in session.logs if l.startswith("[PEGATE_TELEMETRY]")][-1]
    tel = json.loads(tel_line.split(" ", 1)[1])
    return idx, final, session.files, tel

  results = await asyncio.gather(*(run_one(i) for i in range(12)))
  assert len(results) == 12
  for idx, final, files, tel in results:
    expected_path = f"/app/out/task_{idx}.md"
    assert expected_path in files
    assert files[expected_path] == f"result-{idx}".encode("utf-8")
    assert f"task {idx}" in final
    assert tel["session_id"] == f"sess-{idx}"
    assert tel["exit_reason"] == "completed"
    # Verify no other task's deliverable leaked into this session
    other_paths = [p for p in files if p.startswith("/app/out/task_") and p != expected_path]
    assert other_paths == []


@pytest.mark.asyncio
async def test_cancellation_flushes_telemetry_cleanly() -> None:
  session = MockSession("sess-cancel", "Long task", cancel_on_exec_count=1)
  cfg = PEGateConfig(
      model_name="claude-opus-5-5",
      base_url="http://localhost:4000/v1",
      api_key="test",
      reasoning_effort="max",
      ablation_rung="R3",
  )
  with pytest.raises(taskbridge.Cancelled):
    await solve(session, config=cfg, openai_client=ScriptedOpenAIClient([]))

  tel_lines = [l for l in session.logs if l.startswith("[PEGATE_TELEMETRY]")]
  assert len(tel_lines) == 1
  tel = json.loads(tel_lines[0].split(" ", 1)[1])
  assert tel["exit_reason"] == "cancelled"


def test_sandbox_helper_scripts_execute_cleanly(tmp_path: pathlib.Path) -> None:
  # Write real helper scripts to temp folder and test on valid + faulty deliverables
  audit_script = tmp_path / "audit_spreadsheets.py"
  verify_script = tmp_path / "verify_deliverables.py"
  audit_script.write_text(AUDIT_SPREADSHEETS_SCRIPT, encoding="utf-8")
  verify_script.write_text(VERIFY_DELIVERABLES_SCRIPT, encoding="utf-8")

  bad_csv = tmp_path / "schedule.csv"
  bad_csv.write_text("item,load\nB1,12.5\nB2,#REF!\nB3,NaN\n", encoding="utf-8")
  out = subprocess.check_output([sys.executable, str(audit_script), str(bad_csv)], text=True)
  audit = json.loads(out)[0]
  assert audit["issue_count"] == 2

  good_zip = tmp_path / "submission.zip"
  with zipfile.ZipFile(good_zip, "w") as zf:
    zf.writestr("calc.txt", "ok")
  bad_py = tmp_path / "solution.py"
  bad_py.write_text("def broken(:\n  pass\n", encoding="utf-8")

  contract = tmp_path / "contract.json"
  contract.write_text(
      json.dumps({
          "deliverables": [
              {"path": str(good_zip)},
              {"path": str(bad_py)},
              {"path": str(tmp_path / "missing.md")},
          ]
      }),
      encoding="utf-8",
  )
  v_out = subprocess.check_output([sys.executable, str(verify_script), str(contract)], text=True)
  rep = json.loads(v_out)
  assert rep["ok"] is False
  assert any("SyntaxError" in msg for msg in rep["critical_issues"])
  assert any("Missing required deliverable" in msg for msg in rep["critical_issues"])
