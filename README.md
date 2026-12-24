# PE-Gate Harness (`pe-gate`)

**PE-Gate (Professional Engineer Gatekeeper Harness)** is an Apache 2.0 autonomous engineering agent harness for **Google – Agent Harness on Physical-Engineering's Last Exam (PLE)**.

## Architecture
1. **Stage 1 — Revision & Governing-Truth Ledger (`harness/ledger.py`):** Deterministic pre-turn container inventory that maps files, solvers, PDF pages, Excel sheets, and flags superseded revisions (`Rev`, `IFC`, `Addendum`, `Superseded`).
2. **Stage 2 — Spec-to-Constraint Planner (`harness/orchestrator.py`):** Compiles deliverables, formats, governing codes, and hard Safety Gates into `/tmp/_pegate/contract.json`.
3. **Stage 3 — Tiled Visual & Unit-Safe Worker (`harness/agent_loop.py`, `harness/tools_sandbox.py`):** Combines full MCP app bridging (`harness/mcp_bridge.py`), streaming + Claude cache / Gemini thought-signature preservation (`harness/llm_client.py`), zero-mental-math Python execution, and tiled PDF/CAD vision inspection (`inspect_pdf_tiles.py` + `inspect_image`).
4. **Stage 4 — Deterministic Deliverable Gate + Adversarial Senior PE Checker:** Zero-token deliverable/ZIP/spreadsheet audit followed by a fresh-context Senior PE Reviewer recomputing governing Safety Gate margins (DCR) and driving up to 2 targeted repair rounds.

## Ablation Switches (`submission.yaml` / env)
- `PEGATE_ABLATION_RUNG=R0`: Baseline `plan-verify` + MCP + streaming
- `PEGATE_ABLATION_RUNG=R1`: `+ Revision Ledger & Contract`
- `PEGATE_ABLATION_RUNG=R2`: `+ Tiled Visual Blueprint & Unit/Spreadsheet Helpers`
- `PEGATE_ABLATION_RUNG=R3`: `+ Deterministic Gate & Adversarial PE Checker` (default)

## Local Verification (Mac — zero API cost)
```bash
uv run pytest tests/ -v
uv run python scripts/pre_submit_audit.py
uv run python scripts/analyze_and_plot.py --demo --out-dir writeup
```

## GCP Linux `amd64` Evaluation
```bash
# On the GCP VM:
bash scripts/provision_gcp_vm.sh
bash scripts/run_eval.sh check
bash scripts/run_eval.sh canary R0
bash scripts/run_eval.sh canary R3
bash scripts/run_eval.sh full R3
```
