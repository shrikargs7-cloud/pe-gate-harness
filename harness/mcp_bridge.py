"""MCP client bridge for task-hosted engineering application servers."""

from __future__ import annotations

import json
import re
from typing import Any

import taskbridge

DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128

MCP_DIRECT_NOTE = (
    "\n\nThe task exposes project application tools (functions named "
    "`<server>__<tool>`). Use them whenever the task interacts with project "
    "apps (email, documents, spreadsheets, CAD, forms, etc.)."
)

MCP_CATALOG_NOTE = (
    "\n\nThe task exposes project application tools, listed below by server. "
    "Call `mcp_find` to inspect parameters, then `mcp_call` to invoke a tool.\n"
    "{catalog}"
)


def _unique_name(name: str, taken: dict[str, Any]) -> str:
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def mcp_meta_tools() -> list[dict[str, Any]]:
  return [
      {
          "type": "function",
          "function": {
              "name": "mcp_find",
              "description": (
                  "Show the description and JSON parameter schema of task MCP "
                  "tools matching a query."
              ),
              "parameters": {
                  "type": "object",
                  "properties": {
                      "query": {
                          "type": "string",
                          "description": (
                              "A tool name or keywords describing what you need."
                          ),
                      }
                  },
                  "required": ["query"],
              },
          },
      },
      {
          "type": "function",
          "function": {
              "name": "mcp_call",
              "description": "Invoke one of the task's MCP tools by exact name.",
              "parameters": {
                  "type": "object",
                  "properties": {
                      "tool": {
                          "type": "string",
                          "description": "Exact MCP tool name as listed.",
                      },
                      "arguments": {"type": "object"},
                  },
                  "required": ["tool", "arguments"],
              },
          },
      },
  ]


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for one task MCP server and its discovered tools."""

  def __init__(
      self,
      session: taskbridge.Session,
      spec: dict[str, Any],
      result_limit: int = 24_000,
  ):
    super().__init__(session, spec["url"], client="pe-gate-harness")
    self.name = spec["name"]
    self.result_limit = result_limit
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    result = await self.call_tool(name, arguments)
    parts: list[str] = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[: self.result_limit])
      elif kind == "resource_link":
        parts.append(json.dumps(item)[: self.result_limit])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class MCPBridge:
  """Session-scoped registry of all MCP servers attached to a task."""

  def __init__(self, session: taskbridge.Session, result_limit: int = 24_000):
    self.session = session
    self.result_limit = result_limit
    self.registry: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.direct_functions: list[dict[str, Any]] = []
    self.use_catalog: bool = False
    self.prompt_note: str = ""

  async def connect(self, builtin_tool_count: int = 5) -> str:
    for spec in getattr(self.session, "mcp_servers", None) or []:
      server = MCPServer(self.session, spec, result_limit=self.result_limit)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        raw = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.registry[_unique_name(raw, self.registry)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )

    if not self.registry:
      self.prompt_note = ""
      return ""

    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.registry.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and builtin_tool_count + len(functions) <= MAX_TOOLS
    ):
      self.direct_functions = functions
      self.use_catalog = False
      self.prompt_note = MCP_DIRECT_NOTE
    else:
      self.direct_functions = []
      self.use_catalog = True
      servers: dict[str, list[str]] = {}
      for name, (server, _) in self.registry.items():
        servers.setdefault(server.name, []).append(name)
      catalog = "\n".join(
          f"{s}: {', '.join(names)}" for s, names in servers.items()
      )
      self.prompt_note = MCP_CATALOG_NOTE.format(catalog=catalog)
    return self.prompt_note

  def tool_definitions(self) -> list[dict[str, Any]]:
    if not self.registry:
      return []
    if self.use_catalog:
      return mcp_meta_tools()
    return list(self.direct_functions)

  def read_only_summary(self) -> str:
    if not self.registry:
      return "None"
    by_server: dict[str, list[str]] = {}
    for name, (server, _) in self.registry.items():
      by_server.setdefault(server.name, []).append(name)
    return "\n".join(
        f"- {srv} ({len(names)} tools): {', '.join(names[:25])}"
        + (" ..." if len(names) > 25 else "")
        for srv, names in by_server.items()
    )

  def find(self, query: str) -> str:
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item: tuple[str, tuple[MCPServer, dict[str, Any]]]) -> int:
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.registry.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no MCP tool matches {query!r}; check the tool names listed in "
          "the system prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters: "
        f"{json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > self.result_limit:
      found.pop()
    return "\n\n".join(found)

  async def invoke(self, name: str, arguments: dict[str, Any]) -> str:
    if name not in self.registry:
      return f"error: no MCP tool named {name!r}; use mcp_find"
    server, t = self.registry[name]
    return await server.call(t["name"], arguments)
