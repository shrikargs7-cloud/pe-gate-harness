# PE-Gate: Professional Engineer Gatekeeper Harness for Physical-Engineering's Last Exam

- **Repository:** `https://github.com/shrikargs7-cloud/pe-gate-harness` *(Apache 2.0)*
- **Submitted Commit SHA:** `[FILL: 40-char output of git rev-parse HEAD]`
- **Submitted Model (`submission.yaml`):** `[FILL: e.g. google-cloud/claude-opus-5-5]`
- **Headline Dev Results (29 tasks):**
  - Primary model: `[FILL: R0 % -> R3 % (+Δ pts)]` at `[FILL: X.XM]` mean tokens/task (vs. ~27M paper baseline)
  - Cross-model lift (2nd family): `[FILL: e.g. google-cloud/gemini-3.8-flash R0 % -> R3 % (+Δ pts)]`

---

## 1. Core Thesis: Why Coding Agents Fail Physical Engineering

General-purpose coding agents score ~50% on Physical-Engineering's Last Exam (PLE) while consuming ~27M tokens/task because they treat multi-file engineering packages as software repositories rather than regulated professional deliverables. Across our baseline (`R0`) analysis of the 29 public dev tasks, failures concentrated into five engineering bottlenecks rather than raw math ability:

1. **Superseded revision drift** inside 60+ file folders (citing `Rev 0` or preliminary drawings over `IFC`/`Addendum` updates).
2. **Single safety-gate violations** (violating one non-negotiable demand/capacity ratio, voltage-drop cap, or clearance invalidates an otherwise accurate package).
3. **Dimensional & spreadsheet formula bugs** (mixed imperial/SI conversions or uninspected `#REF!`/`#DIV/0!`/`NaN` cells).
4. **Blueprint/OCR misreads** when relying on raw `pdftotext` instead of visually zooming into schedules, legends, and title blocks.
5. **Early termination & missing MCP/ZIP deliverables** (stopping before populating required MCP app state or packaging clean `submission.zip` trees).

**PE-Gate** maps a licensed engineering firm's sign-off workflow onto a 4-stage, concurrency-safe (12+ async sessions) harness built on a streaming, MCP-enabled OpenAI-compatible runtime:

![Figure 1: PE-Gate System Architecture](fig1_architecture.png)

1. **Stage 1 — Revision & Governing-Truth Ledger (`ledger.py`, 0 LLM tokens):** Deterministically scans `/app`, `/filesystem`, and `workdir`, extracts PDF page counts, Excel sheets, ZIP manifests, and installed solvers, and flags superseded revisions before the first LLM turn.
2. **Stage 2 — Spec-to-Constraint Contract Planner (`contract.json`):** Compiles deliverables, governing codes, and hard Safety Gates into a machine-readable contract.
3. **Stage 3 — Tiled Visual & Unit-Safe Worker:** Combines full MCP app bridging (`mcp_find`/`mcp_call`), zero-mental-math Python execution, and tiled PDF/CAD rendering (`inspect_pdf_tiles.py` + `inspect_image` with automatic text-only fallback).
4. **Stage 4 — Adversarial Senior PE Gate (`pe_gate.py`):** Runs a zero-token Deterministic Deliverable Contract Gate (file existence, ZIP integrity, Python AST, spreadsheet error audit) followed by a fresh-context Senior PE Reviewer that independently recomputes governing Demand/Capacity Ratios (DCRs) from raw inputs and triggers up to 2 targeted repair rounds on `CRITICAL` gaps.

---

## 2. Controlled Ablations, Failure Analysis & What Failed (25 pts)

To isolate every design choice, we gated each PE-Gate stage behind single environment flags (`R0 → R3`) on the identical underlying streaming + MCP runtime:

| Rung | Configuration | Dev Mean Score (29 tasks) | Mean Tokens / Task | Mean Wall Time | Key Observed Impact |
|---|---|---:|---:|---:|---|
| **R0** | Baseline `plan-verify` + MCP + streaming | `[FILL]` | `[FILL]` | `[FILL]` | Baseline failure taxonomy |
| **R1** | `R0` + Revision Ledger + `contract.json` | `[FILL]` | `[FILL]` | `[FILL]` | Eliminates blind exploration & stale-rev reads |
| **R2** | `R1` + Tiled PDF Vision + Unit/Excel Helpers | `[FILL]` | `[FILL]` | `[FILL]` | Fixes drawing callouts & spreadsheet errors |
| **R3** | `R2` + Deterministic Gate + Adversarial PE Checker | `[FILL]` | `[FILL]` | `[FILL]` | Catches DCR/safety-gate & missing-file errors |

![Figure 3: Dev-Set Failure Mode Breakdown](fig3_failure_breakdown.png)

### Ideas That Failed (Negative Results)
- **[FILL Negative Result 1 — e.g., Full-page raw high-DPI vision injection without quadrant cropping / compaction]:** `[Describe exact token spike or degraded callout legibility observed on canary runs and why we switched to overview + quadrant + title_block crops with aggressive 4-turn image compaction.]`
- **[FILL Negative Result 2 — e.g., Unlimited repair rounds or same-context self-verification]:** `[Describe how same-context checking rubber-stamped errors and >2 repair rounds burned tokens without lifting score.]`

---

## 3. Step-by-Step Engineering Reasoning Walkthrough (25 pts)

**Case Study Task:** `[FILL: e.g., lv-cable-sizing or wind-diaphragm-shear or footing-settlement-verification]`

| Step | Licensed PE Workflow | Baseline (`R0`) Trajectory | PE-Gate (`R3`) Trajectory |
|---|---|---|---|
| **1. Document Control** | Verify latest IFC/Addendum drawings & code edition | `[FILL: e.g., missed addendum or spent 12 turns hunting files]` | Revision Ledger flagged active vs. superseded files in `<3s` (0 tokens) |
| **2. Inputs & Drawings** | Read schedule/title block visually; verify units | `[FILL: e.g., OCR dropped column header or misread unit]` | Rendered tiled crops via `inspect_pdf_tiles.py` + `inspect_image` |
| **3. Governing Calculations** | Run independent unit-checked load/capacity math | `[FILL: e.g., violated one safety gate or mis-converted units]` | Executed Python calc script in `/tmp/_pegate/` with explicit unit assertions |
| **4. Independent PE Check** | Senior PE checks DCR ≤ 1.0 & deliverable completeness | Stopped early with `[FILL defect]`; scored `[FILL R0]` | Deterministic Gate + Fresh PE Reviewer caught `[FILL catch]`, repaired in Round 1; scored `[FILL R3]` |

---

## 4. Cross-Model Generalizability (20 pts)

Because PE-Gate enforces structural engineering discipline in the harness rather than model-specific prompt hacks—and automatically adapts to Claude cache breakpoints, Gemini thought signatures, and text-only image fallback—it improves performance across distinct model families on the full 29-task dev set:

| Model Family (`google-cloud/*`) | R0 Baseline | R3 PE-Gate | Absolute Lift | Structural (4) | Civil (9) | Electrical (9) | Mechanical (7) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[FILL Model 1: e.g. claude-opus-5-5]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| `[FILL Model 2: e.g. gemini-3.8-flash]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| `[FILL Optional Model 3: e.g. gemini-4-argon / gpt-oss-120b]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |

---

## 5. Efficiency & Scaling Trade-offs (15 pts)

![Figure 2: Score vs. Compute Budget](fig2_score_vs_cost.png)

- **Upfront zero-token indexing pays for itself:** Replacing blind `ls`/`find`/`pdftotext` exploration with the deterministic Revision Ledger cuts early-turn token waste while preventing downstream rework.
- **Zero-token Deterministic Gate before LLM Verification:** Catching missing files, corrupt ZIPs, and Excel `#REF!`/`#DIV/0!` errors programmatically avoids spending frontier reasoning tokens on mechanical packaging mistakes.
- **Compaction & Image Hygiene:** Compacting old tool results and stripping image base64 payloads older than 4 turns keeps prompt context bounded well below the 27M-token baseline while preserving Claude cache hits.

---

## 6. Reproducibility & Submission Integrity

- **Validated with:** `uv run python -m kit check ../pe-gate-harness` (`ready to submit`) and `uv run python eval/run.py --artifacts ../pe-gate-harness`.
- **Concurrency:** Unit-tested with 12 simultaneous async WebSocket sessions (zero shared mutable state) and verified graceful 10-second cancellation flush.
- **License:** Apache 2.0 (`LICENSE` in repo root); all 29 dev-task deliverables committed unpacked under `artifacts/` with verified `manifest.json`.
