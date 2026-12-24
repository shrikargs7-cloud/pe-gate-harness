"""Per-session structured telemetry for ablation, cost, and failure analysis."""

from __future__ import annotations

import collections
import dataclasses
import json
import time
from typing import Any


@dataclasses.dataclass
class SessionTelemetry:
  """Tracks token usage, phase durations, tool calls, and PE-Gate catches."""

  session_id: str
  model: str
  ablation_rung: str
  started_at: float = dataclasses.field(default_factory=time.monotonic)
  phase_seconds: dict[str, float] = dataclasses.field(default_factory=dict)
  tool_counts: dict[str, int] = dataclasses.field(
      default_factory=lambda: collections.defaultdict(int)
  )
  model_calls: int = 0
  input_tokens: int = 0
  output_tokens: int = 0
  cache_read_tokens: int = 0
  compactions: int = 0
  repair_rounds: int = 0
  deterministic_gate_failures: int = 0
  adversarial_gate_catches: int = 0
  superseded_files_flagged: int = 0
  images_inspected: int = 0
  exit_reason: str = "running"

  @property
  def total_tokens(self) -> int:
    return self.input_tokens + self.output_tokens

  def record_phase(self, phase: str, elapsed_sec: float) -> None:
    self.phase_seconds[phase] = round(
        self.phase_seconds.get(phase, 0.0) + max(0.0, elapsed_sec), 2
    )

  def record_usage(
      self, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0
  ) -> None:
    self.model_calls += 1
    self.input_tokens += max(0, int(input_tokens))
    self.output_tokens += max(0, int(output_tokens))
    self.cache_read_tokens += max(0, int(cache_read_tokens))

  def record_tool(self, name: str) -> None:
    self.tool_counts[name] += 1

  def to_dict(self) -> dict[str, Any]:
    return {
        "session_id": self.session_id,
        "model": self.model,
        "ablation_rung": self.ablation_rung,
        "wall_seconds": round(time.monotonic() - self.started_at, 2),
        "phase_seconds": dict(self.phase_seconds),
        "model_calls": self.model_calls,
        "input_tokens": self.input_tokens,
        "output_tokens": self.output_tokens,
        "cache_read_tokens": self.cache_read_tokens,
        "total_tokens": self.total_tokens,
        "compactions": self.compactions,
        "repair_rounds": self.repair_rounds,
        "deterministic_gate_failures": self.deterministic_gate_failures,
        "adversarial_gate_catches": self.adversarial_gate_catches,
        "superseded_files_flagged": self.superseded_files_flagged,
        "images_inspected": self.images_inspected,
        "tool_counts": dict(self.tool_counts),
        "exit_reason": self.exit_reason,
    }

  async def flush(self, session: Any) -> None:
    payload = json.dumps(self.to_dict(), sort_keys=True)
    try:
      await session.log(f"[PEGATE_TELEMETRY] {payload}")
    except Exception:
      # Never let telemetry logging fail a task flush during cancellation.
      pass
