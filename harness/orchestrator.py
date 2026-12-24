"""PE-Gate 4-Stage Engineering Orchestrator (R0 / R1 / R2 / R3 ablation-ready)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import taskbridge

from .agent_loop import RoleRunner
from .config import PEGateConfig
from .ledger import build_revision_ledger
from .llm_client import LLMClient
from .mcp_bridge import MCPBridge
from .telemetry import SessionTelemetry
from .tools_sandbox import (
    install_sandbox_helpers,
    run_deterministic_contract_gate,
)

BASELINE_PLANNER_PROMPT = """You plan a professional physical-engineering task in an offline Linux container (bash starts in {workdir}).{mcp}
Inspect the project files using read-only tools (do NOT modify any deliverable files).
Output a clear plan listing: every required deliverable (exact path and format), data sources, calculation method, and verification checks."""

PEGATE_PLANNER_PROMPT = """You are a Principal Engineer performing Document Control & Design Criteria Planning in an offline Linux container (bash starts in {workdir}).{mcp}
Inspect the task prompt and the Document Revision Ledger below. You may inspect additional files using read-only tools, but do NOT modify any project/deliverable files.

Your reply MUST contain TWO sections:
1. A JSON code block tagged ```json contract``` matching this exact schema:
```json
{{
  "discipline": "Structural | Civil | Electrical | Mechanical",
  "deliverables": [
    {{"path": "/exact/path/or/dir", "format": "xlsx|pdf|md|zip|py|ifc|mcp_app", "must_include": "key contents"}}
  ],
  "governing_files": ["/path/to/active/file"],
  "superseded_files_to_ignore": ["/path/to/old/rev"],
  "safety_gates": [
    {{"name": "constraint name", "code_clause": "ASCE/IBC/NEC/ASHRAE/spec", "limit": "e.g. DCR <= 1.0 or Vdrop <= 3%", "units": "kips, ft, V, etc."}}
  ]
}}
```
2. A concise step-by-step **Engineering Execution Plan** citing exact governing files/revisions, equations/solvers to run, and how an independent PE will verify every Safety Gate."""

BASELINE_WORKER_PROMPT = """You are an expert physical engineer working in an offline Linux container (bash starts in {workdir}).{mcp}
Follow the plan below (correcting it wherever source files show otherwise). Compute with Python scripts rather than by hand, check units, and write every deliverable at the exact requested path and format.
When finished, reply without calling a tool: list every deliverable path and summarize the key verified engineering results."""

PEGATE_WORKER_PROMPT = """You are a licensed Professional Engineer (PE) executing a billable engineering package in an offline Linux container (bash starts in {workdir}).{mcp}

MANDATORY PE-GATE RULES:
1. **Governing-Truth Discipline:** NEVER pull inputs from files flagged as SUPERSEDED in the Revision Ledger unless explicitly comparing deltas. Cite file + revision + page/sheet for key design inputs.
2. **Zero Mental Math & Strict Units:** Never compute multi-step engineering formulas in prose. Write and run Python scripts (using explicit unit labels/checks, e.g. `pint` or documented conversion assertions) in `/tmp/_pegate/` so deliverable folders stay clean.
3. **Visual Blueprint Inspection:** When a task involves PDF drawings, schedules, callouts, or plans, do NOT rely solely on raw text extraction. Render target pages with `python3 /tmp/_pegate/helpers/inspect_pdf_tiles.py <pdf> <page> 180` and inspect `overview.png`, quadrant crops, and `title_block.png` using `inspect_image`.
4. **Deliverable Hygiene & Formats:** Produce real native files (`.xlsx`, `.docx`, `.pdf`, `.zip`, `.ifc`, `.py`) via Python libraries or task MCP tools. Keep all scratch/temporary scripts inside `/tmp/_pegate/` — NEVER leave scratch files inside deliverable folders or `submission.zip`.
5. **Pre-Submit Self-Audit:** Before finishing, run `python3 /tmp/_pegate/helpers/audit_spreadsheets.py <xlsx/csv>` on any spreadsheet you created, and confirm every required file/MCP update exists and matches the contract.

When finished, reply without calling a tool with a clear executive engineering summary listing every deliverable path (or MCP app update), governing inputs, Safety Gate margins (DCR/limits/units), and final results."""

ADVERSARIAL_PE_VERIFIER_PROMPT = """You are an independent **Senior PE Checker** performing an adversarial sign-off audit in an offline Linux container (bash starts in {workdir}).{mcp}
You have a fresh context and MUST NOT trust the engineer's summary blindly. Do NOT create or modify any deliverable files (you may write temporary verification scripts ONLY under `/tmp/_pegate/audit_*.py`).

Audit Protocol:
1. Review the **Deterministic Contract Gate** findings below (missing files, empty/corrupt ZIPs, Excel `#REF!`/`#DIV/0!`/`NaN` errors).
2. Open every actual deliverable file (and inspect MCP app state if applicable) against the original task prompt and governing files.
3. Write and run an **independent Python verification script** (`/tmp/_pegate/audit_check.py`) reading raw source inputs to recompute key governing loads/capacities/unit conversions and verify every hard **Safety Gate** (DCR <= 1.0, clearances, ampacity/voltage drop, clashes, code clauses).
4. Visually spot-check any generated or governing blueprint/drawing if `inspect_image` is available and relevant.

Verdict Format:
- If ALL deliverables exist, parse cleanly, and satisfy EVERY hard Safety Gate and prompt requirement, reply with the single word: `PASS`
- Otherwise, reply with a concise numbered list grouped under `CRITICAL` (must fix: missing/corrupt deliverable, wrong revision used, unit error, Safety Gate FAIL, wrong formula/code clause) and `MINOR` (optional polish), giving exact file paths and numbers so the engineer can fix them immediately."""

BASELINE_VERIFIER_PROMPT = """You review an engineer's completed deliverables in an offline Linux container (bash starts in {workdir}).{mcp}
Inspect every deliverable against the task prompt and plan (do NOT modify any deliverable files). Recompute key numbers with Python.
If everything satisfies the task, reply with the single word `PASS`. Otherwise return a numbered list of specific gaps to fix."""

CONTRACT_JSON_RE = re.compile(
    r"```(?:json\s*contract|json)\s*(\{.*?\})\s*```", re.S | re.I
)


def extract_contract_json(plan_text: str) -> dict[str, Any] | None:
  """Extracts the structured JSON contract block emitted by the PE-Gate Planner."""
  for match in CONTRACT_JSON_RE.finditer(plan_text or ""):
    try:
      data = json.loads(match.group(1))
      if isinstance(data, dict) and (
          "deliverables" in data or "safety_gates" in data
      ):
        return data
    except json.JSONDecodeError:
      continue
  return None


def verdict_is_pass(verdict: str) -> bool:
  cleaned = (verdict or "").strip("*_`# \r\n\t.")
  return cleaned.upper() in ("", "PASS")


def verdict_has_critical_only_minor(verdict: str) -> bool:
  """Returns True if verdict explicitly lists zero CRITICAL items (only MINOR)."""
  upper = (verdict or "").upper()
  return "MINOR" in upper and "CRITICAL" not in upper


async def solve(
    session: taskbridge.Session,
    *,
    config: PEGateConfig | None = None,
    openai_client: Any | None = None,
) -> str:
  """Top-level task entrypoint invoked per WebSocket task session."""
  cfg = config or PEGateConfig.from_env()
  session_id = getattr(session, "session", "") or getattr(session, "id", "unknown")
  telemetry = SessionTelemetry(
      session_id=str(session_id),
      model=cfg.model_name,
      ablation_rung=cfg.ablation_rung,
  )
  llm = LLMClient(session, cfg, telemetry, client=openai_client)
  mcp = MCPBridge(session, result_limit=cfg.tool_result_chars)

  total = session.time_left()

  def until(share: float) -> float:
    return 0.0 if total is None else total * share

  def has_time_for(wrap_up_threshold: float) -> bool:
    left = session.time_left()
    return left is None or (left - wrap_up_threshold) >= cfg.min_step_sec

  summary = ""
  try:
    mcp_note = await mcp.connect(builtin_tool_count=5)
    await session.log(
        f"[PE-Gate] rung={cfg.ablation_rung} model={cfg.model_name} "
        f"effort={cfg.reasoning_effort} mcp_tools={len(mcp.registry)}"
    )

    # ── Stage 1: Deterministic Revision & Governing-Truth Ledger (R1+) ──────
    ledger_digest = ""
    if cfg.enable_ledger:
      t0 = time.monotonic()
      manifest, ledger_digest = await build_revision_ledger(session)
      telemetry.superseded_files_flagged = len(
          manifest.get("superseded_files") or []
      )
      telemetry.record_phase("ledger", time.monotonic() - t0)
      await session.log(
          f"[PE-Gate] ledger mapped {manifest.get('total_files', 0)} files "
          f"({telemetry.superseded_files_flagged} superseded flagged)"
      )

    # ── Install Offline Engineering Helpers (R2+ or R3+) ────────────────────
    if cfg.enable_visual_and_units or cfg.enable_adversarial_gate:
      await install_sandbox_helpers(session)

    # ── Stage 2: Spec-to-Contract Planner ───────────────────────────────────
    t0 = time.monotonic()
    planner_runner = RoleRunner(
        role_name="planner",
        session=session,
        config=cfg,
        llm=llm,
        mcp=mcp,
        telemetry=telemetry,
        read_only=True,
        include_mcp=True,
        enable_images=cfg.enable_visual_and_units,
        update_final=False,
    )
    planner_sys = (
        PEGATE_PLANNER_PROMPT if cfg.enable_ledger else BASELINE_PLANNER_PROMPT
    ).format(workdir=session.workdir, mcp=mcp_note)
    planner_user = session.instruction
    if ledger_digest:
      planner_user += f"\n\n{ledger_digest}"
    planner_runner.init_messages(planner_sys, planner_user)
    plan_text = await planner_runner.run(until(1.0 - cfg.plan_share))
    telemetry.record_phase("planner", time.monotonic() - t0)
    await session.log(f"[PE-Gate] plan ready ({len(plan_text)} chars)")

    contract = extract_contract_json(plan_text) if cfg.enable_ledger else None
    if contract is not None:
      await session.write_file(
          "/tmp/_pegate/contract.json", json.dumps(contract, indent=2)
      )

    # ── Stage 3: Tiled Visual & Unit-Safe Engineering Worker ────────────────
    t0 = time.monotonic()
    worker_runner = RoleRunner(
        role_name="worker",
        session=session,
        config=cfg,
        llm=llm,
        mcp=mcp,
        telemetry=telemetry,
        read_only=False,
        include_mcp=True,
        enable_images=cfg.enable_visual_and_units,
        update_final=True,
    )
    worker_sys = (
        PEGATE_WORKER_PROMPT
        if cfg.enable_visual_and_units
        else BASELINE_WORKER_PROMPT
    ).format(workdir=session.workdir, mcp=mcp_note)
    worker_prompt = f"{session.instruction}\n\n## Engineering Plan\n{plan_text}"
    if ledger_digest:
      worker_prompt += f"\n\n{ledger_digest}"
    worker_runner.init_messages(worker_sys, worker_prompt)
    summary = await worker_runner.run(until(cfg.check_share))
    telemetry.record_phase("worker", time.monotonic() - t0)

    # ── Stage 4: Deterministic Contract Gate + Adversarial Senior PE Checker ─
    for round_idx in range(1, cfg.max_fix_rounds + 1):
      check_threshold = until(cfg.check_share / 2.0)
      if not has_time_for(check_threshold):
        break

      det_report_text = ""
      det_failed = False
      if cfg.enable_adversarial_gate:
        t0 = time.monotonic()
        det_report = await run_deterministic_contract_gate(session)
        telemetry.record_phase("deterministic_gate", time.monotonic() - t0)
        if not det_report.get("ok", True):
          det_failed = True
          telemetry.deterministic_gate_failures += len(
              det_report.get("critical_issues") or []
          )
        det_report_text = (
            "\n\n## Deterministic Deliverable Contract Gate Report\n```json\n"
            + json.dumps(det_report, indent=2)
            + "\n```"
        )

      t0 = time.monotonic()
      verifier_runner = RoleRunner(
          role_name=f"verifier_r{round_idx}",
          session=session,
          config=cfg,
          llm=llm,
          mcp=mcp,
          telemetry=telemetry,
          read_only=True,
          include_mcp=True,
          enable_images=cfg.enable_visual_and_units,
          update_final=False,
      )
      verifier_sys = (
          ADVERSARIAL_PE_VERIFIER_PROMPT
          if cfg.enable_adversarial_gate
          else BASELINE_VERIFIER_PROMPT
      ).format(workdir=session.workdir, mcp=mcp_note)
      review_prompt = (
          f"## Task\n{session.instruction}\n\n"
          f"## Plan & Contract\n{plan_text}\n\n"
          f"## Engineer's Delivery Summary\n{summary}"
          f"{det_report_text}"
      )
      verifier_runner.init_messages(verifier_sys, review_prompt)
      verdict = await verifier_runner.run(check_threshold)
      telemetry.record_phase("verifier", time.monotonic() - t0)
      await session.log(f"[PE-Gate] verifier round {round_idx}: {verdict[:600]}")

      passed = (
          (not det_failed)
          and (
              verdict_is_pass(verdict)
              or (
                  cfg.enable_adversarial_gate
                  and verdict_has_critical_only_minor(verdict)
              )
          )
      )
      if passed:
        break

      telemetry.adversarial_gate_catches += 1
      if not has_time_for(float(cfg.wrap_up_sec)):
        break

      telemetry.repair_rounds += 1
      t0 = time.monotonic()
      repair_msg = (
          f"PE-Gate Audit (Round {round_idx}) found issues that MUST be fixed "
          "before sign-off:\n"
          f"{det_report_text}\n\n"
          f"### Senior PE Reviewer Findings\n{verdict}\n\n"
          "Fix every CRITICAL gap now (re-running Python verification and "
          "spreadsheet/ZIP checks), then reply with your updated final "
          "delivery summary."
      )
      worker_runner.append_user(repair_msg)
      repaired = await worker_runner.run(float(cfg.wrap_up_sec))
      summary = repaired or summary
      telemetry.record_phase("repair", time.monotonic() - t0)

    if telemetry.exit_reason == "running":
      telemetry.exit_reason = "completed"
    return summary or session.final_message
  except taskbridge.Cancelled:
    telemetry.exit_reason = "cancelled"
    raise
  except Exception as exc:
    telemetry.exit_reason = f"error:{type(exc).__name__}"
    await session.log(f"[PE-Gate] fatal error: {type(exc).__name__}: {exc}")
    raise
  finally:
    await telemetry.flush(session)
    await llm.aclose()
