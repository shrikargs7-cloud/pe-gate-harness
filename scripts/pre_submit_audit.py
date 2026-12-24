#!/usr/bin/env python3
"""Pre-submission compliance check for Stage 1 Kaggle Writeup & GitHub repo."""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

import yaml

SECRET_PATTERNS = [
    ("Google API Key", re.compile(r"AIza[0-9A-Za-z_\-]{35}")),
    ("OpenAI Key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
    ("HuggingFace Token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("Private Key Header", re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY")),
]


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--repo", type=pathlib.Path, default=pathlib.Path("."))
  parser.add_argument("--require-artifacts", action="store_true")
  args = parser.parse_args()

  repo = args.repo.resolve()
  errors: list[str] = []
  warnings: list[str] = []

  # 1. Required root files
  for req in ("submission.yaml", "serve.py", "LICENSE", "taskbridge.py"):
    if not (repo / req).is_file():
      errors.append(f"Missing required root file: {req}")

  # 2. Validate submission.yaml basics
  sub_path = repo / "submission.yaml"
  if sub_path.is_file():
    sub = yaml.safe_load(sub_path.read_text(encoding="utf-8")) or {}
    model_api = str(sub.get("model_api") or "")
    if not model_api.startswith("google-cloud/"):
      errors.append(
          f"submission.yaml model_api must start with 'google-cloud/' for submission (got: {model_api!r})"
      )
    if not sub.get("serve"):
      errors.append("submission.yaml missing 'serve' command")

  # 3. Validate writeup word count & required figures
  writeup = repo / "writeup" / "kaggle_writeup.md"
  if writeup.is_file():
    text = writeup.read_text(encoding="utf-8")
    words = len(re.findall(r"\S+", text))
    if words > 2000:
      errors.append(f"kaggle_writeup.md exceeds 2,000-word limit ({words} words)")
    else:
      print(f"[OK] Writeup word count: {words} / 2000")
    if "PLACEHOLDER" in text or "[FILL" in text:
      warnings.append("kaggle_writeup.md still contains PLACEHOLDER / [FILL] markers")
  else:
    warnings.append("writeup/kaggle_writeup.md not found")

  for fig in ("fig1_architecture.png", "fig2_score_vs_cost.png", "fig3_failure_breakdown.png"):
    if not (repo / "writeup" / fig).is_file():
      warnings.append(f"Missing writeup figure: writeup/{fig}")

  # 4. Artifacts check
  art_dir = repo / "artifacts"
  if args.require_artifacts:
    if not (art_dir / "manifest.json").is_file():
      errors.append("Missing artifacts/manifest.json (run eval/run.py before submitting)")
  elif not art_dir.exists():
    warnings.append("artifacts/ not generated yet (expected before GCP dev sweep)")

  # 5. Secret scan over tracked/working text files (excluding .git and .venv)
  for p in repo.rglob("*"):
    if any(part in (".git", ".venv", "__pycache__", ".pytest_cache") for part in p.parts):
      continue
    if not p.is_file() or p.stat().st_size > 2_000_000:
      continue
    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".zip", ".ifc"):
      continue
    if p.name == "pre_submit_audit.py":
      continue
    content = p.read_text(encoding="utf-8", errors="ignore")
    for label, pat in SECRET_PATTERNS:
      if pat.search(content):
        errors.append(f"Potential {label} found in {p.relative_to(repo)}")

  # 6. Print current commit SHA
  sha = subprocess.run(
      ["git", "-C", str(repo), "rev-parse", "HEAD"],
      capture_output=True, text=True, check=False,
  )
  if sha.returncode == 0:
    print(f"[INFO] Current HEAD SHA: {sha.stdout.strip()}")
  else:
    warnings.append("Repository has no commits yet")

  for w in warnings:
    print(f"[WARN] {w}")
  for e in errors:
    print(f"[FAIL] {e}")

  if errors:
    return 1
  print("[PASS] Pre-submission static compliance check passed.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
