#!/usr/bin/env python3
"""Parse PLE run results + [PEGATE_TELEMETRY] logs and generate Stage 1 Writeup figures.

Generates all 3 mandatory high-DPI figures for the Kaggle Writeup:
  - writeup/fig1_architecture.png
  - writeup/fig2_score_vs_cost.png
  - writeup/fig3_failure_breakdown.png
And prints per-discipline, per-grader, and cross-model Markdown summary tables.

Usage:
  uv run python scripts/analyze_and_plot.py --runs-dir ../ple/runs --dev-set ../ple/eval/dev_set.yaml --out-dir writeup
  uv run python scripts/analyze_and_plot.py --demo --out-dir writeup
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import yaml

TELEMETRY_RE = re.compile(r"\[PEGATE_TELEMETRY\]\s*(\{.*\})")


def load_dev_metadata(dev_set_path: pathlib.Path | None) -> dict[str, dict[str, str]]:
  if not dev_set_path or not dev_set_path.is_file():
    return {}
  data = yaml.safe_load(dev_set_path.read_text(encoding="utf-8")) or {}
  meta = {}
  for t in data.get("tasks") or []:
    meta[t["id"]] = {
        "domain": t.get("domain", "Unknown"),
        "grading": t.get("grading", "unknown"),
        "title": t.get("title", ""),
    }
  return meta


def parse_telemetry_from_run(run_dir: pathlib.Path) -> dict[str, dict[str, Any]]:
  """Scans attempt*/jobs/**/agent/serve.log and *.txt for [PEGATE_TELEMETRY] JSON."""
  found: dict[str, dict[str, Any]] = {}
  for log_path in run_dir.glob("attempt*/jobs/*/*/agent/*"):
    if not log_path.is_file() or log_path.suffix not in (".log", ".txt"):
      continue
    trial_dir = log_path.parent.parent.name
    task_id = trial_dir.split("__", 1)[0]
    try:
      text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
      continue
    matches = TELEMETRY_RE.findall(text)
    if matches:
      try:
        found[task_id] = json.loads(matches[-1])
      except json.JSONDecodeError:
        pass
  return found


def load_run_summary(
    run_dir: pathlib.Path, dev_meta: dict[str, dict[str, str]]
) -> dict[str, Any] | None:
  results_file = run_dir / "results.json"
  if not results_file.is_file():
    return None
  raw = json.loads(results_file.read_text(encoding="utf-8"))
  telemetry = parse_telemetry_from_run(run_dir)
  tasks_raw = raw.get("tasks") or {}
  if isinstance(tasks_raw, list):
    tasks_iter = [(t.get("id", f"t{i}"), t) for i, t in enumerate(tasks_raw)]
  else:
    tasks_iter = list(tasks_raw.items())

  scores: list[float] = []
  total_tokens = 0
  by_domain: dict[str, list[float]] = collections.defaultdict(list)
  by_grading: dict[str, list[float]] = collections.defaultdict(list)
  rungs: collections.Counter[str] = collections.Counter()
  models: collections.Counter[str] = collections.Counter()

  for tid, info in tasks_iter:
    score = float(info.get("score") or info.get("normalized_score") or info.get("reward") or 0.0)
    scores.append(score)
    meta = dev_meta.get(tid, {})
    by_domain[meta.get("domain", "Unknown")].append(score)
    by_grading[meta.get("grading", "unknown")].append(score)
    t_log = telemetry.get(tid) or {}
    tok = int(t_log.get("total_tokens") or info.get("total_tokens") or 0)
    total_tokens += tok
    if t_log.get("ablation_rung"):
      rungs[t_log["ablation_rung"]] += 1
    if t_log.get("model"):
      models[t_log["model"]] += 1

  mean_score = sum(scores) / len(scores) if scores else 0.0
  mean_tokens_m = (total_tokens / len(scores) / 1e6) if scores else 0.0
  return {
      "run_name": run_dir.name,
      "model": models.most_common(1)[0][0] if models else raw.get("model", "unknown"),
      "rung": rungs.most_common(1)[0][0] if rungs else "unknown",
      "n_tasks": len(scores),
      "mean_score": mean_score,
      "mean_tokens_m": mean_tokens_m,
      "by_domain": {k: sum(v) / len(v) for k, v in by_domain.items()},
      "by_grading": {k: sum(v) / len(v) for k, v in by_grading.items()},
  }


def draw_fig1_architecture(out_path: pathlib.Path) -> None:
  """Figure 1: Clean publication-quality PE-Gate architecture diagram."""
  fig, ax = plt.subplots(figsize=(13.6, 5.8), dpi=220)
  ax.set_xlim(0, 13.6)
  ax.set_ylim(0, 5.8)
  ax.axis("off")

  ax.text(
      6.8,
      5.42,
      "PE-Gate: 4-Stage Professional Engineer Gatekeeper Architecture",
      ha="center",
      va="center",
      fontsize=14.5,
      fontweight="bold",
      color="#0F172A",
  )

  stages = [
      (0.30, 2.55, 2.95, 2.35, "#EFF6FF", "#2563EB", "Stage 1 (R1)\nRevision Ledger",
       "• Maps 60+ project files\n• Flags Rev / IFC / Superseded\n• Detects solvers & MCP apps\n• Deterministic (0 LLM tokens)"),
      (3.65, 2.55, 2.95, 2.35, "#F0FDF4", "#16A34A", "Stage 2 (R1)\nContract Planner",
       "• Read-only file inspection\n• Emits contract.json\n• Exact deliverables & paths\n• Hard Safety Gate limits"),
      (7.00, 2.55, 3.00, 2.35, "#FFFBEB", "#D97706", "Stage 3 (R2)\nVisual & Unit Worker",
       "• Zero mental math (Python)\n• Tiled PDF/CAD vision crops\n• Full MCP app tool bridge\n• Context & image compaction"),
      (10.40, 2.55, 2.95, 2.35, "#FEF2F2", "#DC2626", "Stage 4 (R3)\nAdversarial PE Gate",
       "• Deterministic Contract Gate\n• Fresh-context Senior PE\n• Independent DCR audit\n• Blocks premature exit"),
  ]

  for x, y, w, h, fc, ec, title, body in stages:
    box = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=2.0,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.42, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=ec)
    ax.text(x + 0.16, y + h - 0.90, body, ha="left", va="top",
            fontsize=8.6, color="#1E293B", linespacing=1.45)

  arrow_kw = dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", lw=2.0, color="#334155")
  for x1, x2 in [(3.32, 3.58), (6.67, 6.93), (10.07, 10.33)]:
    ax.annotate("", xy=(x2, 3.72), xytext=(x1, 3.72), arrowprops=arrow_kw)

  # Repair feedback loop curving cleanly BELOW Stage 4 -> Stage 3
  ax.annotate(
      "",
      xy=(8.50, 2.47),
      xytext=(11.88, 2.47),
      arrowprops=dict(
          arrowstyle="-|>,head_width=0.28,head_length=0.45",
          connectionstyle="arc3,rad=-0.26",
          lw=2.0,
          color="#DC2626",
          linestyle="--",
      ),
  )
  ax.text(
      10.19,
      1.62,
      "CRITICAL Fail / Missing Deliverable / #REF!\nTargeted Repair Loop (up to 2 rounds)",
      ha="center",
      va="center",
      fontsize=8.8,
      fontweight="bold",
      color="#B91C1C",
  )

  # Shared runtime foundation bar
  base = patches.FancyBboxPatch(
      (0.30, 0.25), 13.05, 0.92, boxstyle="round,pad=0.05,rounding_size=0.12",
      facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.6,
  )
  ax.add_patch(base)
  ax.text(
      6.825,
      0.88,
      "Shared Per-Session Async Runtime (serve.py + taskbridge.py)",
      ha="center",
      va="center",
      fontsize=9.6,
      color="#0F172A",
      fontweight="bold",
  )
  ax.text(
      6.825,
      0.50,
      "12+ Concurrent Isolated Sessions   |   Streaming + Claude Cache Breakpoints + Gemini Thought Signatures   |   MCP Bridge   |   Telemetry JSONL",
      ha="center",
      va="center",
      fontsize=8.6,
      color="#334155",
  )

  fig.tight_layout()
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)


def draw_fig2_score_vs_cost(
    points: list[dict[str, Any]], out_path: pathlib.Path, is_demo: bool = False
) -> None:
  """Figure 2: Dev Score vs. Mean Tokens per Task (Pareto frontier)."""
  fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=220)
  palette = {"R0": "#64748B", "R1": "#2563EB", "R2": "#D97706", "R3": "#16A34A"}
  markers = ["o", "s", "^", "D"]
  models = sorted({p["model"] for p in points})
  model_marker = {m: markers[i % len(markers)] for i, m in enumerate(models)}

  for p in points:
    c = palette.get(p["rung"], "#0F172A")
    mk = model_marker[p["model"]]
    ax.scatter(
        p["mean_tokens_m"], p["mean_score"] * 100.0,
        s=115, color=c, marker=mk, edgecolors="#0F172A", linewidths=1.0, zorder=4,
    )
    ax.annotate(
        f"{p['rung']} ({p['model'].split('/')[-1]})",
        (p["mean_tokens_m"], p["mean_score"] * 100.0),
        xytext=(7, 5), textcoords="offset points", fontsize=8.0, color="#1E293B",
    )

  # Connect ablation rungs per model
  for m in models:
    m_pts = sorted(
        [p for p in points if p["model"] == m],
        key=lambda x: x["rung"],
    )
    if len(m_pts) >= 2:
      ax.plot(
          [p["mean_tokens_m"] for p in m_pts],
          [p["mean_score"] * 100.0 for p in m_pts],
          linestyle="--", alpha=0.55, color="#475569", zorder=2,
      )

  ax.axvline(27.0, color="#DC2626", linestyle=":", linewidth=1.3, label="PLE Paper Baseline Avg (~27M tok)")
  ax.set_xlabel("Mean Total Tokens per Task (Millions)", fontsize=10, fontweight="bold")
  ax.set_ylabel("Dev Set Mean Score (%)", fontsize=10, fontweight="bold")
  title = "Figure 2: Dev-Set Score vs. Compute Budget Across Ablations & Models"
  if is_demo:
    title += " [PLACEHOLDER - REPLACE WITH GCP RUNS]"
  ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
  ax.grid(True, linestyle="--", alpha=0.35)
  ax.legend(loc="lower right", fontsize=8.5)
  fig.tight_layout()
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)


def draw_fig3_failure_breakdown(
    counts_before: dict[str, int],
    counts_after: dict[str, int],
    out_path: pathlib.Path,
    is_demo: bool = False,
) -> None:
  """Figure 3: Dev-set failure mode breakdown (Baseline R0 vs. PE-Gate R3)."""
  categories = list(counts_before.keys())
  x = list(range(len(categories)))
  width = 0.36

  fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=220)
  b1 = ax.bar(
      [i - width / 2 for i in x],
      [counts_before[c] for c in categories],
      width, label="Baseline (R0)", color="#94A3B8", edgecolor="#334155",
  )
  b2 = ax.bar(
      [i + width / 2 for i in x],
      [counts_after[c] for c in categories],
      width, label="PE-Gate (R3)", color="#2563EB", edgecolor="#1E3A8A",
  )

  for bars in (b1, b2):
    for bar in bars:
      h = bar.get_height()
      ax.annotate(
          f"{int(h)}",
          xy=(bar.get_x() + bar.get_width() / 2, h),
          xytext=(0, 3), textcoords="offset points",
          ha="center", va="bottom", fontsize=8.5, fontweight="bold",
      )

  ax.set_xticks(x)
  ax.set_xticklabels(categories, rotation=18, ha="right", fontsize=8.5)
  ax.set_ylabel("Number of Dev Tasks Affected (out of 29)", fontsize=9.5, fontweight="bold")
  title = "Figure 3: Dev-Set Failure Mode Breakdown — Baseline (R0) vs. PE-Gate (R3)"
  if is_demo:
    title += " [PLACEHOLDER - REPLACE WITH GCP RUNS]"
  ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(fontsize=9)
  fig.tight_layout()
  fig.savefig(out_path, dpi=220, bbox_inches="tight")
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--runs-dir", type=pathlib.Path, default=None)
  parser.add_argument("--dev-set", type=pathlib.Path, default=None)
  parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("writeup"))
  parser.add_argument("--demo", action="store_true", help="Render placeholder charts to verify pipeline")
  args = parser.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  draw_fig1_architecture(args.out_dir / "fig1_architecture.png")

  if args.demo or not args.runs_dir or not args.runs_dir.is_dir():
    demo_points = [
        {"rung": "R0", "model": "claude-opus-5-5", "mean_tokens_m": 18.5, "mean_score": 0.49},
        {"rung": "R1", "model": "claude-opus-5-5", "mean_tokens_m": 15.2, "mean_score": 0.54},
        {"rung": "R2", "model": "claude-opus-5-5", "mean_tokens_m": 16.4, "mean_score": 0.60},
        {"rung": "R3", "model": "claude-opus-5-5", "mean_tokens_m": 19.1, "mean_score": 0.67},
        {"rung": "R0", "model": "gemini-3.8-flash", "mean_tokens_m": 14.0, "mean_score": 0.36},
        {"rung": "R3", "model": "gemini-3.8-flash", "mean_tokens_m": 15.8, "mean_score": 0.51},
    ]
    demo_before = {
        "Safety-Gate\nViolation": 7,
        "Superseded\nRevision": 4,
        "Unit /\nFormula Bug": 5,
        "Drawing /\nOCR Misread": 4,
        "Early Stop /\nMissing File": 5,
        "Timeout /\nTool Error": 3,
    }
    demo_after = {
        "Safety-Gate\nViolation": 2,
        "Superseded\nRevision": 0,
        "Unit /\nFormula Bug": 1,
        "Drawing /\nOCR Misread": 2,
        "Early Stop /\nMissing File": 0,
        "Timeout /\nTool Error": 1,
    }
    draw_fig2_score_vs_cost(demo_points, args.out_dir / "fig2_score_vs_cost.png", is_demo=True)
    draw_fig3_failure_breakdown(demo_before, demo_after, args.out_dir / "fig3_failure_breakdown.png", is_demo=True)
    print(f"Generated Fig 1 + placeholder Fig 2 & Fig 3 in {args.out_dir}/")
    return

  dev_meta = load_dev_metadata(args.dev_set)
  summaries = []
  for sub in sorted(args.runs_dir.iterdir()):
    if sub.is_dir():
      s = load_run_summary(sub, dev_meta)
      if s:
        summaries.append(s)

  if not summaries:
    print(f"No results.json found under {args.runs_dir}; rerun with --demo for sample charts.")
    return

  print("| Run | Model | Rung | Tasks | Mean Score | Mean Tokens (M) |")
  print("|---|---|---|---:|---:|---:|")
  for s in summaries:
    print(
        f"| {s['run_name']} | {s['model']} | {s['rung']} | {s['n_tasks']} | "
        f"{s['mean_score']*100:.1f}% | {s['mean_tokens_m']:.2f}M |"
    )

  draw_fig2_score_vs_cost(summaries, args.out_dir / "fig2_score_vs_cost.png", is_demo=False)
  print(f"Updated {args.out_dir / 'fig1_architecture.png'} and {args.out_dir / 'fig2_score_vs_cost.png'}")


if __name__ == "__main__":
  main()
