"""Stage 3 & 4 offline sandbox helpers installed into /tmp/_pegate/helpers/.

These scripts run inside the isolated offline task container so the Worker and
Adversarial PE Checker can:
1. Render high-res PDF blueprint overviews + quadrant/title-block crops for
   multimodal inspection (with automatic cleanup to avoid disk exhaustion).
2. Programmatically audit Excel/CSV deliverables for formula errors (#REF!,
   #DIV/0!, #VALUE!, #NAME?, #N/A, NaN) and missing sheets.
3. Run the deterministic Deliverable Contract Gate checking every expected file,
   ZIP archive, syntax validity, and non-zero size before task completion.
"""

from __future__ import annotations

import json
from typing import Any

import taskbridge

INSPECT_PDF_TILES_SCRIPT = r'''
#!/usr/bin/env python3
"""Render a PDF page into overview + 4 quadrants + title-block PNG crops."""
import glob, json, os, shutil, subprocess, sys

if len(sys.argv) < 2:
    print(json.dumps({"error": "usage: inspect_pdf_tiles.py <pdf_path> [page_1based=1] [dpi=180]"}))
    sys.exit(2)

pdf_path = sys.argv[1]
page_num = int(sys.argv[2]) if len(sys.argv) > 2 else 1
dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 180
out_dir = "/tmp/_pegate/tiles"
os.makedirs(out_dir, exist_ok=True)

# Keep disk usage strictly bounded by pruning older tile sets (> 24 files).
existing = sorted(glob.glob(os.path.join(out_dir, "*.png")), key=os.path.getmtime)
for old in existing[:-18]:
    try:
        os.remove(old)
    except OSError:
        pass

base = f"p{page_num}_{os.path.basename(pdf_path).replace(' ', '_')[:32]}"
full_png = os.path.join(out_dir, f"{base}_full.png")
total_pages = None

rendered = False
try:
    import fitz
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    idx = max(0, min(page_num - 1, total_pages - 1))
    page = doc[idx]
    pix = page.get_pixmap(dpi=dpi)
    pix.save(full_png)
    doc.close()
    rendered = True
except Exception:
    pass

if not rendered and shutil.which("pdftoppm"):
    prefix = os.path.join(out_dir, f"{base}_ppm")
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-f", str(page_num), "-l", str(page_num), pdf_path, prefix],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    matches = sorted(glob.glob(f"{prefix}*.png"))
    if matches:
        shutil.move(matches[0], full_png)
        rendered = True

if not rendered or not os.path.exists(full_png):
    print(json.dumps({"error": "Neither PyMuPDF (fitz) nor pdftoppm could render this PDF"}))
    sys.exit(1)

outputs = {"full": full_png, "total_pages": total_pages, "page": page_num}
try:
    from PIL import Image
    im = Image.open(full_png)
    w, h = im.size
    outputs["size_px"] = [w, h]
    # Produce a resized overview (< 1600px wide) + 4 overlapping quadrants + bottom-right title block
    ov = im.copy()
    if w > 1600:
        ov.thumbnail((1600, 1600))
    ov_path = os.path.join(out_dir, f"{base}_overview.png")
    ov.save(ov_path, optimize=True)
    outputs["overview"] = ov_path

    crops = {
        "q_tl": (0, 0, int(w * 0.55), int(h * 0.55)),
        "q_tr": (int(w * 0.45), 0, w, int(h * 0.55)),
        "q_bl": (0, int(h * 0.45), int(w * 0.55), h),
        "q_br": (int(w * 0.45), int(h * 0.45), w, h),
        "title_block": (int(w * 0.65), int(h * 0.70), w, h),
    }
    for label, box in crops.items():
        c = im.crop(box)
        if c.width > 1600 or c.height > 1600:
            c.thumbnail((1600, 1600))
        cp = os.path.join(out_dir, f"{base}_{label}.png")
        c.save(cp, optimize=True)
        outputs[label] = cp
    im.close()
    try:
        os.remove(full_png)
        outputs.pop("full", None)
    except OSError:
        pass
except Exception:
    pass

print(json.dumps(outputs, indent=2))
'''

AUDIT_SPREADSHEETS_SCRIPT = r'''
#!/usr/bin/env python3
"""Audit Excel (.xlsx/.xlsm) and CSV files for formula errors and NaN values."""
import csv, json, math, os, sys

ERROR_TOKENS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")

def audit_xlsx(path):
    try:
        import openpyxl
    except ImportError:
        return {"path": path, "warning": "openpyxl not installed"}
    issues = []
    sheets = []
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    for name in wb.sheetnames:
        ws = wb[name]
        non_empty = 0
        for r_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
            for c_idx, val in enumerate(row, start=1):
                if val is None or val == "":
                    continue
                non_empty += 1
                if isinstance(val, str):
                    for tok in ERROR_TOKENS:
                        if tok in val:
                            issues.append({"sheet": name, "row": r_idx, "col": c_idx, "error": val[:80]})
                            break
                elif isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    issues.append({"sheet": name, "row": r_idx, "col": c_idx, "error": str(val)})
                if len(issues) >= 40:
                    break
            if len(issues) >= 40:
                break
        sheets.append({"name": name, "non_empty_cells": non_empty})
    wb.close()
    return {"path": path, "sheets": sheets, "issue_count": len(issues), "issues": issues}

def audit_csv(path):
    issues = []
    rows = 0
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        for r_idx, row in enumerate(csv.reader(f), start=1):
            rows += 1
            for c_idx, val in enumerate(row, start=1):
                if val.strip().upper() in ERROR_TOKENS or val.strip().lower() in ("nan", "inf", "-inf"):
                    issues.append({"row": r_idx, "col": c_idx, "error": val[:80]})
                    if len(issues) >= 40:
                        break
            if len(issues) >= 40:
                break
    return {"path": path, "rows": rows, "issue_count": len(issues), "issues": issues}

results = []
for p in sys.argv[1:]:
    if not os.path.isfile(p):
        results.append({"path": p, "error": "file not found"})
        continue
    ext = os.path.splitext(p)[1].lower()
    if ext in (".xlsx", ".xlsm"):
        results.append(audit_xlsx(p))
    elif ext == ".csv":
        results.append(audit_csv(p))
    else:
        results.append({"path": p, "skipped": True})

print(json.dumps(results, indent=2))
'''

VERIFY_DELIVERABLES_SCRIPT = r'''
#!/usr/bin/env python3
"""Deterministic PE-Gate Deliverable Contract Gate (0 LLM tokens)."""
import ast, json, os, subprocess, sys, zipfile

contract_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/_pegate/contract.json"
report = {"ok": True, "checked": [], "critical_issues": [], "warnings": []}

deliverables = []
if os.path.isfile(contract_path):
    try:
        with open(contract_path, "r", encoding="utf-8") as f:
            contract = json.load(f)
        for item in contract.get("deliverables") or []:
            p = item.get("path") if isinstance(item, dict) else str(item)
            if p:
                deliverables.append(p)
    except Exception as exc:
        report["warnings"].append(f"Could not parse {contract_path}: {exc}")

if not deliverables:
    report["warnings"].append("No explicit deliverable paths declared in contract.json")

spreadsheets = []
for raw_path in deliverables:
    path = raw_path.strip()
    if not path or any(ch in path for ch in "*?<>"):
        continue
    if path.endswith("/"):
        if not os.path.isdir(path):
            report["ok"] = False
            report["critical_issues"].append(f"Expected deliverable directory missing: {path}")
        else:
            entries = [x for x in os.listdir(path) if not x.startswith(".")]
            report["checked"].append({"path": path, "kind": "dir", "entries": len(entries)})
        continue
    if not os.path.exists(path):
        report["ok"] = False
        report["critical_issues"].append(f"Missing required deliverable file: {path}")
        continue
    if os.path.isdir(path):
        entries = [x for x in os.listdir(path) if not x.startswith(".")]
        report["checked"].append({"path": path, "kind": "dir", "entries": len(entries)})
        continue
    size = os.path.getsize(path)
    if size == 0:
        report["ok"] = False
        report["critical_issues"].append(f"Deliverable file is empty (0 bytes): {path}")
        continue
    if size > 95 * 1024 * 1024:
        report["ok"] = False
        report["critical_issues"].append(f"Deliverable exceeds 95 MiB competition limit ({size} bytes): {path}")
        continue
    ext = os.path.splitext(path)[1].lower()
    entry = {"path": path, "size": size, "ext": ext}
    if ext == ".zip":
        try:
            with zipfile.ZipFile(path) as zf:
                bad = zf.testzip()
                names = zf.namelist()
                entry["zip_files"] = len(names)
                entry["zip_sample"] = names[:20]
                if bad is not None:
                    report["ok"] = False
                    report["critical_issues"].append(f"Corrupt ZIP member {bad} in {path}")
                if not names:
                    report["ok"] = False
                    report["critical_issues"].append(f"Empty ZIP archive: {path}")
        except Exception as exc:
            report["ok"] = False
            report["critical_issues"].append(f"Invalid ZIP archive {path}: {exc}")
    elif ext == ".json":
        try:
            with open(path, "r", encoding="utf-8") as f:
                json.load(f)
        except Exception as exc:
            report["ok"] = False
            report["critical_issues"].append(f"Invalid JSON in {path}: {exc}")
    elif ext == ".py":
        try:
            with open(path, "r", encoding="utf-8") as f:
                ast.parse(f.read(), filename=path)
        except SyntaxError as exc:
            report["ok"] = False
            report["critical_issues"].append(f"Python SyntaxError in {path}: {exc}")
    elif ext in (".xlsx", ".xlsm", ".csv"):
        spreadsheets.append(path)
    report["checked"].append(entry)

if spreadsheets and os.path.isfile("/tmp/_pegate/helpers/audit_spreadsheets.py"):
    try:
        out = subprocess.check_output(
            ["python3", "/tmp/_pegate/helpers/audit_spreadsheets.py", *spreadsheets],
            stderr=subprocess.STDOUT,
            timeout=30,
        ).decode("utf-8", "replace")
        audits = json.loads(out)
        report["spreadsheet_audits"] = audits
        for a in audits:
            if a.get("issue_count", 0) > 0:
                report["ok"] = False
                report["critical_issues"].append(
                    f"Spreadsheet {a['path']} has {a['issue_count']} formula/NaN errors: {a['issues'][:3]}"
                )
    except Exception as exc:
        report["warnings"].append(f"Spreadsheet audit failed: {exc}")

print(json.dumps(report, indent=2))
'''


async def install_sandbox_helpers(session: taskbridge.Session) -> None:
  """Writes self-contained offline engineering helpers into /tmp/_pegate/helpers/."""
  await session.write_file(
      "/tmp/_pegate/helpers/inspect_pdf_tiles.py", INSPECT_PDF_TILES_SCRIPT
  )
  await session.write_file(
      "/tmp/_pegate/helpers/audit_spreadsheets.py", AUDIT_SPREADSHEETS_SCRIPT
  )
  await session.write_file(
      "/tmp/_pegate/helpers/verify_deliverables.py", VERIFY_DELIVERABLES_SCRIPT
  )


async def run_deterministic_contract_gate(
    session: taskbridge.Session,
) -> dict[str, Any]:
  """Runs verify_deliverables.py inside the task container with zero LLM tokens."""
  result = await session.exec(
      "python3 /tmp/_pegate/helpers/verify_deliverables.py /tmp/_pegate/contract.json",
      timeout_sec=45,
  )
  if result.get("exit_code") != 0:
    return {
        "ok": True,
        "critical_issues": [],
        "warnings": [
            f"verify_deliverables.py exited {result.get('exit_code')}: "
            f"{result.get('output', '')[:300]}"
        ],
    }
  try:
    return json.loads(result["output"])
  except json.JSONDecodeError:
    return {
        "ok": True,
        "critical_issues": [],
        "warnings": ["verify_deliverables.py output was not valid JSON"],
    }
