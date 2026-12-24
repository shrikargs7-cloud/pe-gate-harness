#!/usr/bin/env bash
# Convenience runner executed on the GCP Linux amd64 VM from ~/ple-competition/ple
# Usage:
#   ./scripts/run_eval.sh check
#   ./scripts/run_eval.sh canary [R0|R1|R2|R3]
#   ./scripts/run_eval.sh full   [R0|R1|R2|R3]
#   ./scripts/run_eval.sh verify-artifacts
set -euo pipefail

MODE="${1:-canary}"
RUNG="${2:-R3}"
PLE_DIR="${PLE_DIR:-$HOME/ple-competition/ple}"
HARNESS_DIR="${HARNESS_DIR:-$HOME/ple-competition/pe-gate-harness}"
ENV_FILE="${ENV_FILE:-$PLE_DIR/local.env}"

# 4-task cross-discipline canary spanning all 4 disciplines & all 3 grader types:
# - Structural (checks):        wind-diaphragm-shear
# - Civil (rubric + MCP):       footing-settlement-verification
# - Electrical (checks-judge):  lv-cable-sizing
# - Mechanical (checks):        data-hall-mep-routing
CANARY_TASKS="wind-diaphragm-shear,footing-settlement-verification,lv-cable-sizing,data-hall-mep-routing"

if [[ ! -d "$PLE_DIR" ]]; then
  echo "ERROR: PLE_DIR not found: $PLE_DIR" >&2
  exit 1
fi
if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: ENV_FILE not found: $ENV_FILE (create local.env with MODEL_PROXY_URL, MODEL_PROXY_KEY, HF_TOKEN)" >&2
  exit 1
fi

cd "$PLE_DIR"

case "$MODE" in
  check)
    uv run python -m kit check "$HARNESS_DIR" --env-file "$ENV_FILE"
    ;;
  canary)
    echo "Running 4-task cross-discipline canary (rung=$RUNG)..."
    export PEGATE_ABLATION_RUNG="$RUNG"
    uv run python eval/run.py "$HARNESS_DIR" \
      --env-file "$ENV_FILE" \
      --tasks "$CANARY_TASKS" \
      --no-export \
      --out "runs/pegate-${RUNG}-canary-$(date +%Y%m%d-%H%M%S)"
    ;;
  full)
    echo "Running full 29-task dev sweep (rung=$RUNG)..."
    export PEGATE_ABLATION_RUNG="$RUNG"
    EXTRA_FLAG=""
    if [[ "$RUNG" != "R3" ]]; then
      EXTRA_FLAG="--no-export"
    fi
    uv run python eval/run.py "$HARNESS_DIR" \
      --env-file "$ENV_FILE" \
      $EXTRA_FLAG \
      --out "runs/pegate-${RUNG}-full-$(date +%Y%m%d-%H%M%S)"
    ;;
  verify-artifacts)
    uv run python -m kit artifacts "$HARNESS_DIR"
    uv run python eval/run.py --artifacts "$HARNESS_DIR" --env-file "$ENV_FILE"
    ;;
  *)
    echo "Unknown mode: $MODE (use: check | canary | full | verify-artifacts)" >&2
    exit 2
    ;;
esac
