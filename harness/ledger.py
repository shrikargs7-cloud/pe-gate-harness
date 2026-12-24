"""Stage 1 (R1): Deterministic Document Revision & Governing-Truth Ledger.

Scans the task container before the first LLM reasoning turn to map the full
project corpus, detect installed engineering solvers/libraries, and classify
superseded vs. governing document revisions so the agent never designs from
outdated drawings or specs.
"""

from __future__ import annotations

import json
import re
from typing import Any

import taskbridge

SUPERSEDED_RE = re.compile(
    r"(?:^|[_\-\s/\.])(superseded|obsolete|void|archive[ds]?|old|outdated|"
    r"deprecated|do[_\-\s]?not[_\-\s]?use|preliminary|draft|for[_\-\s]?reference"
    r"|backup|bak)(?:$|[_\-\s/\.])",
    re.I,
)
GOVERNING_BOOST_RE = re.compile(
    r"(?:^|[_\-\s/\.])(ifc|issued[_\-\s]?for[_\-\s]?construction|addendum|"
    r"add[_\-\s]?\d+|rfi|final|approved|conformed|bulletin|asi|latest|"
    r"current|revised|permit)(?:$|[_\-\s/\.])",
    re.I,
)
REV_TAG_RE = re.compile(
    r"(?:^|[_\-\s\.])(?:rev(?:ision)?|r|v|add(?:endum)?|issue)"
    r"[_\-\s\.]?([0-9]{1,3}|[a-z])(?:$|[_\-\s\.])",
    re.I,
)
DATE_TAG_RE = re.compile(
    r"(20[12]\d)[_\-\.]?(0[1-9]|1[0-2])[_\-\.]?(0[1-9]|[12]\d|3[01])"
)


def parse_revision_rank(path: str) -> tuple[int, str] | None:
  """Extracts a sortable numeric revision rank and raw tag from a path."""
  name = path.rsplit("/", 1)[-1]
  stem = name.rsplit(".", 1)[0]
  matches = list(REV_TAG_RE.finditer(stem))
  if matches:
    token = matches[-1].group(1)
    if token.isdigit():
      return (1000 + int(token), f"rev:{token}")
    return (100 + (ord(token.upper()) - ord("A")), f"rev:{token.upper()}")
  dmatch = DATE_TAG_RE.search(stem)
  if dmatch:
    ymd = int("".join(dmatch.groups()))
    return (ymd, f"date:{''.join(dmatch.groups())}")
  return None


def revision_family_key(path: str) -> str:
  """Normalizes a filename stem to group multiple revisions of the same doc."""
  folder, _, name = path.rpartition("/")
  stem, _, ext = name.rpartition(".")
  if not stem:
    stem, ext = name, ""
  norm = REV_TAG_RE.sub(" ", stem)
  norm = DATE_TAG_RE.sub(" ", norm)
  norm = re.sub(
      r"\b(final|revised|draft|preliminary|ifc|superseded|old|v\d+)\b",
      " ",
      norm,
      flags=re.I,
  )
  norm = re.sub(r"[^a-z0-9]+", "_", norm.lower()).strip("_")
  return f"{folder}|{norm}|{ext.lower()}"


def classify_corpus(entries: list[dict[str, Any]]) -> dict[str, Any]:
  """Classifies files into governing, superseded, and revision-conflict groups."""
  families: dict[str, list[dict[str, Any]]] = {}
  enriched: list[dict[str, Any]] = []

  for raw in entries:
    path = raw["path"]
    rev = parse_revision_rank(path)
    item = {
        **raw,
        "rev_rank": rev[0] if rev else None,
        "rev_tag": rev[1] if rev else None,
        "status": "active",
        "reason": "",
    }
    if SUPERSEDED_RE.search(path):
      item["status"] = "superseded"
      item["reason"] = "path/name contains superseded/archive/draft marker"
    elif GOVERNING_BOOST_RE.search(path):
      item["status"] = "governing"
      item["reason"] = "path/name carries governing/IFC/addendum/final marker"
    enriched.append(item)
    families.setdefault(revision_family_key(path), []).append(item)

  revision_groups: list[dict[str, Any]] = []
  for _, group in families.items():
    if len(group) < 2:
      continue
    ranked = [g for g in group if g["rev_rank"] is not None]
    if len(ranked) < 2:
      continue
    top_rank = max(g["rev_rank"] for g in ranked)
    # Only flag siblings that strictly have a lower revision rank
    older = [g for g in ranked if g["rev_rank"] < top_rank]
    newest = [g for g in ranked if g["rev_rank"] == top_rank]
    if not older:
      continue
    for item in older:
      if item["status"] != "superseded":
        item["status"] = "superseded"
        item["reason"] = (
            f"older revision ({item['rev_tag']}) superseded by "
            f"{newest[0]['path']} ({newest[0]['rev_tag']})"
        )
    for item in newest:
      if item["status"] == "active":
        item["status"] = "governing"
        item["reason"] = f"highest revision in sibling group ({item['rev_tag']})"
    revision_groups.append({
        "governing": [g["path"] for g in newest],
        "superseded": [g["path"] for g in older],
    })

  superseded = [e for e in enriched if e["status"] == "superseded"]
  governing = [e for e in enriched if e["status"] == "governing"]
  active = [e for e in enriched if e["status"] == "active"]
  return {
      "total_files": len(enriched),
      "governing_files": governing,
      "superseded_files": superseded,
      "active_files": active,
      "revision_groups": revision_groups,
  }


CONTAINER_INVENTORY_SCRIPT = r'''
import json, os, shutil, subprocess, sys, zipfile

roots_arg = sys.argv[1:] or ["/app", "/filesystem"]
seen = set()
files = []
skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", ".cache", "_pegate"}
MAX_FILES = 600

def inspect_meta(path, ext, size):
    meta = {}
    if ext in (".xlsx", ".xlsm") and size < 25_000_000:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            meta["sheets"] = wb.sheetnames[:20]
            wb.close()
        except Exception:
            pass
    elif ext == ".pdf" and size < 50_000_000:
        try:
            import fitz
            doc = fitz.open(path)
            meta["pages"] = len(doc)
            doc.close()
        except Exception:
            if shutil.which("pdfinfo"):
                try:
                    out = subprocess.check_output(
                        ["pdfinfo", path], stderr=subprocess.DEVNULL, timeout=5
                    ).decode("utf-8", "replace")
                    for line in out.splitlines():
                        if line.startswith("Pages:"):
                            meta["pages"] = int(line.split(":", 1)[1].strip())
                            break
                except Exception:
                    pass
    elif ext == ".zip" and size < 50_000_000:
        try:
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                meta["zip_entries"] = len(names)
                meta["zip_sample"] = names[:10]
        except Exception:
            pass
    return meta

for root in roots_arg:
    if not os.path.isdir(root):
        continue
    real_root = os.path.realpath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        for fn in sorted(filenames):
            if fn.startswith("._") or fn == ".DS_Store":
                continue
            full = os.path.join(dirpath, fn)
            if full in seen:
                continue
            seen.add(full)
            try:
                st = os.stat(full)
                if not os.path.isfile(full):
                    continue
            except OSError:
                continue
            ext = os.path.splitext(fn)[1].lower()
            entry = {
                "path": full,
                "ext": ext,
                "size": st.st_size,
                "mtime": int(st.st_mtime),
            }
            meta = inspect_meta(full, ext, st.st_size)
            if meta:
                entry["meta"] = meta
            files.append(entry)
            if len(files) >= MAX_FILES:
                break
        if len(files) >= MAX_FILES:
            break

cli_tools = {}
for cmd in ("python3", "pdftoppm", "pdfinfo", "pdftotext", "libreoffice", "soffice", "gs", "unzip", "zip", "fds", "openfoam"):
    p = shutil.which(cmd)
    if p:
        cli_tools[cmd] = p

py_pkgs = {}
for mod in ("numpy", "scipy", "pandas", "openpyxl", "fitz", "pypdf", "pdfplumber", "PIL", "cv2", "ezdxf", "ifcopenshell", "pint", "docx", "pptx", "matplotlib", "sympy"):
    try:
        __import__(mod)
        py_pkgs[mod] = True
    except Exception:
        pass

print(json.dumps({
    "files": files,
    "truncated": len(files) >= MAX_FILES,
    "cli_tools": cli_tools,
    "python_packages": sorted(py_pkgs.keys()),
}))
'''


def format_ledger_digest(
    classified: dict[str, Any],
    cli_tools: dict[str, str],
    py_pkgs: list[str],
    max_files_listed: int = 120,
) -> str:
  """Builds a concise, high-signal markdown digest for Planner & Worker."""
  lines: list[str] = [
      "## PE-Gate Document Revision & Governing-Truth Ledger",
      f"- **Total project files discovered:** {classified['total_files']}",
      f"- **Available CLI tools:** {', '.join(sorted(cli_tools.keys())) or 'none detected'}",
      f"- **Available Python packages:** {', '.join(py_pkgs) or 'stdlib only'}",
  ]

  superseded = classified["superseded_files"]
  if superseded:
    lines.append(
        "\n### SUPERSEDED / OUTDATED FILES (DO NOT USE AS GOVERNING INPUTS)"
    )
    for item in superseded[:30]:
      lines.append(f"- `{item['path']}` — {item['reason']}")

  if classified["revision_groups"]:
    lines.append("\n### Revision Conflict Groups Resolved")
    for grp in classified["revision_groups"][:20]:
      lines.append(
          f"- **Use:** {', '.join(f'`{p}`' for p in grp['governing'])} "
          f"| **Superseded:** {', '.join(f'`{p}`' for p in grp['superseded'])}"
      )

  governing = classified["governing_files"]
  if governing:
    lines.append("\n### Governing / Priority Documents")
    for item in governing[:40]:
      meta_str = _fmt_meta(item)
      lines.append(
          f"- `{item['path']}` ({item['size']} B{meta_str}) — {item['reason']}"
      )

  active = classified["active_files"]
  if active:
    lines.append(
        f"\n### Active Project Files (showing up to {max_files_listed} of {len(active)})"
    )
    for item in active[:max_files_listed]:
      meta_str = _fmt_meta(item)
      lines.append(f"- `{item['path']}` ({item['size']} B{meta_str})")
    if len(active) > max_files_listed:
      lines.append(
          f"- ... (+{len(active) - max_files_listed} more files; see `/tmp/_pegate/governing_manifest.json`)"
      )

  return "\n".join(lines)


def _fmt_meta(item: dict[str, Any]) -> str:
  meta = item.get("meta") or {}
  bits = []
  if "pages" in meta:
    bits.append(f"{meta['pages']} pages")
  if "sheets" in meta:
    bits.append(f"sheets={meta['sheets'][:6]}")
  if "zip_entries" in meta:
    bits.append(f"{meta['zip_entries']} zip entries")
  return (", " + ", ".join(bits)) if bits else ""


async def build_revision_ledger(
    session: taskbridge.Session,
) -> tuple[dict[str, Any], str]:
  """Runs the deterministic inventory inside the task container and saves manifest."""
  await session.write_file(
      "/tmp/_pegate/inventory.py", CONTAINER_INVENTORY_SCRIPT
  )
  roots = []
  for candidate in (session.workdir, "/app", "/filesystem"):
    if candidate and candidate not in roots:
      roots.append(candidate)
  cmd = "python3 /tmp/_pegate/inventory.py " + " ".join(
      f"'{r}'" for r in roots
  )
  result = await session.exec(cmd, timeout_sec=60)
  if result.get("exit_code") != 0:
    fallback = {
        "total_files": 0,
        "governing_files": [],
        "superseded_files": [],
        "active_files": [],
        "revision_groups": [],
        "error": result.get("output", "")[:500],
    }
    return (
        fallback,
        "## PE-Gate Document Revision Ledger\n(Inventory script failed; inspect files with `bash`.)",
    )

  try:
    raw = json.loads(result["output"])
  except json.JSONDecodeError:
    return (
        {"total_files": 0, "superseded_files": []},
        "## PE-Gate Document Revision Ledger\n(Inventory output unparseable; inspect files with `bash`.)",
    )

  classified = classify_corpus(raw.get("files") or [])
  manifest = {
      **classified,
      "truncated": bool(raw.get("truncated")),
      "cli_tools": raw.get("cli_tools") or {},
      "python_packages": raw.get("python_packages") or [],
  }
  await session.write_file(
      "/tmp/_pegate/governing_manifest.json",
      json.dumps(manifest, indent=2),
  )
  digest = format_ledger_digest(
      classified,
      manifest["cli_tools"],
      manifest["python_packages"],
  )
  return manifest, digest
