#!/usr/bin/env python3
"""WebSocket serve entrypoint for the PE-Gate PLE harness."""

from __future__ import annotations

import sys

import taskbridge

from harness.config import PEGateConfig
from harness.orchestrator import solve


async def _entrypoint(session: taskbridge.Session) -> str:
  cfg = PEGateConfig.from_env()
  print(
      f"pe-gate: workdir={session.workdir} model={cfg.model_name} "
      f"rung={cfg.ablation_rung} mcp={len(session.mcp_servers)}",
      file=sys.stderr,
      flush=True,
  )
  return await solve(session, config=cfg)


if __name__ == "__main__":
  taskbridge.run(_entrypoint)
