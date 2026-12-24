"""Per-session configuration and ablation flags for PE-Gate."""

from __future__ import annotations

import dataclasses
import os

MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")


def _bool_env(name: str, default: bool) -> bool:
  raw = os.environ.get(name)
  if raw is None or raw.strip() == "":
    return default
  return raw.strip().lower() in ("1", "true", "yes", "on")


def _int_env(name: str, default: int) -> int:
  raw = os.environ.get(name)
  if raw is None or raw.strip() == "":
    return default
  return int(raw.strip())


def _opt_int_env(name: str) -> int | None:
  raw = os.environ.get(name)
  if raw is None or raw.strip() == "":
    return None
  val = int(raw.strip())
  return val if val > 0 else None


@dataclasses.dataclass(frozen=True)
class PEGateConfig:
  """Immutable harness settings read at session start (no shared mutable state)."""

  model_name: str
  base_url: str | None
  api_key: str
  reasoning_effort: str
  max_output_tokens: int = 32_000
  compact_at_tokens: int = 150_000
  tool_result_chars: int = 24_000
  command_timeout_sec: int = 120
  plan_share: float = 0.12
  check_share: float = 0.25
  wrap_up_sec: int = 240
  min_step_sec: int = 120
  max_fix_rounds: int = 2
  enable_ledger: bool = True
  enable_visual_and_units: bool = True
  enable_adversarial_gate: bool = True
  dev_max_tokens: int | None = None
  ablation_rung: str = "R3"

  @property
  def cache_mark(self) -> bool:
    return "claude" in self.model_name.lower()

  @classmethod
  def from_env(cls) -> "PEGateConfig":
    model_name = os.environ.get("MODEL_NAME", "")
    effort = os.environ.get("REASONING_EFFORT") or (
        "max"
        if any(m in model_name.lower() for m in MAX_EFFORT_MODELS)
        else "high"
    )

    rung_override = (os.environ.get("PEGATE_ABLATION_RUNG") or "").strip().upper()
    if rung_override == "R0":
      enable_ledger, enable_visual, enable_gate = False, False, False
    elif rung_override == "R1":
      enable_ledger, enable_visual, enable_gate = True, False, False
    elif rung_override == "R2":
      enable_ledger, enable_visual, enable_gate = True, True, False
    elif rung_override == "R3":
      enable_ledger, enable_visual, enable_gate = True, True, True
    else:
      enable_ledger = _bool_env("PEGATE_ENABLE_LEDGER", True)
      enable_visual = _bool_env("PEGATE_ENABLE_VISUAL_AND_UNITS", True)
      enable_gate = _bool_env("PEGATE_ENABLE_ADVERSARIAL_GATE", True)
      if not (enable_ledger or enable_visual or enable_gate):
        rung_override = "R0"
      elif enable_ledger and not enable_visual and not enable_gate:
        rung_override = "R1"
      elif enable_ledger and enable_visual and not enable_gate:
        rung_override = "R2"
      elif enable_ledger and enable_visual and enable_gate:
        rung_override = "R3"
      else:
        rung_override = "CUSTOM"

    return cls(
        model_name=model_name,
        base_url=os.environ.get("MODEL_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get("MODEL_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or "none",
        reasoning_effort=effort,
        max_output_tokens=_int_env("MAX_OUTPUT_TOKENS", 32_000),
        compact_at_tokens=_int_env("COMPACT_AT_TOKENS", 150_000),
        tool_result_chars=_int_env("TOOL_RESULT_CHARS", 24_000),
        command_timeout_sec=_int_env("COMMAND_TIMEOUT_SEC", 120),
        max_fix_rounds=_int_env("PEGATE_MAX_FIX_ROUNDS", 2),
        enable_ledger=enable_ledger,
        enable_visual_and_units=enable_visual,
        enable_adversarial_gate=enable_gate,
        dev_max_tokens=_opt_int_env("PEGATE_DEV_MAX_TOKENS"),
        ablation_rung=rung_override,
    )
