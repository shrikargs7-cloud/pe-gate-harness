"""Reusable streaming tool-calling role runner with vision & context compaction."""

from __future__ import annotations

import base64
import json
import posixpath
from typing import Any

import taskbridge

from .config import PEGateConfig
from .llm_client import BudgetExceeded, CutOff, LLMClient, OutOfTime, visible
from .mcp_bridge import MCPBridge
from .telemetry import SessionTelemetry

KEEP_RECENT_RESULTS = 12
UNREAD_KEEP = 600
MAX_IMAGE_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap per multimodal crop
MAX_NUDGES = 2

SUMMARY_PROMPT = (
    "The conversation is getting long, so earlier turns will be compacted. "
    "Write concise engineering notes preserving: (1) required deliverable paths "
    "and formats, (2) governing files & revision numbers used, (3) every file "
    "created/modified with its path and verified numbers/units, (4) any open "
    "Safety Gate checks, and (5) exact remaining steps."
)


def make_tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


def builtin_tools(
    *, read_only: bool, enable_images: bool
) -> list[dict[str, Any]]:
  tools = [
      make_tool(
          "bash",
          "Run a bash command in the task container and return its exit code "
          "and output. Each call starts a fresh subshell in workdir.",
          ["command"],
          command={"type": "string"},
          timeout_sec={
              "type": "integer",
              "description": "Timeout in seconds (default 120).",
          },
      ),
      make_tool(
          "read_file",
          "Read a UTF-8 text file from the task container.",
          ["path"],
          path={"type": "string"},
      ),
  ]
  if not read_only:
    tools.extend([
        make_tool(
            "write_file",
            "Create or overwrite a text file in the task container; creates "
            "parent directories automatically.",
            ["path", "content"],
            path={"type": "string"},
            content={"type": "string"},
            append={
                "type": "boolean",
                "description": "Append to the end of the file instead.",
            },
        ),
        make_tool(
            "edit_file",
            "Replace exact text in a file. old_text must match uniquely unless "
            "replace_all is true.",
            ["path", "old_text", "new_text"],
            path={"type": "string"},
            old_text={"type": "string"},
            new_text={"type": "string"},
            replace_all={"type": "boolean"},
        ),
    ])
  if enable_images:
    tools.append(
        make_tool(
            "inspect_image",
            "Visually inspect a PNG/JPEG engineering drawing, blueprint crop, "
            "or chart saved inside the task container (max 2 MiB; use "
            "/tmp/_pegate/helpers/inspect_pdf_tiles.py for PDFs).",
            ["path"],
            path={"type": "string"},
            focus={
                "type": "string",
                "description": (
                    "Optional note on what detail, dimension, callout, or "
                    "title-block field to read."
                ),
            },
        )
    )
  return tools


def clip(text: str, limit: int) -> str:
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut ...]\n"
      f"{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  def reject(constant: str) -> None:
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the "
        "call again"
    )


class RoleRunner:
  """Executes one role conversation (Planner, Worker, or PE Verifier)."""

  def __init__(
      self,
      *,
      role_name: str,
      session: taskbridge.Session,
      config: PEGateConfig,
      llm: LLMClient,
      mcp: MCPBridge,
      telemetry: SessionTelemetry,
      read_only: bool = False,
      include_mcp: bool = True,
      enable_images: bool = False,
      update_final: bool = False,
  ) -> None:
    self.role_name = role_name
    self.session = session
    self.config = config
    self.llm = llm
    self.mcp = mcp
    self.telemetry = telemetry
    self.read_only = read_only
    self.enable_images = enable_images and llm.supports_images
    self.update_final = update_final
    self.tools = builtin_tools(
        read_only=read_only, enable_images=self.enable_images
    )
    if include_mcp:
      self.tools.extend(mcp.tool_definitions())
    self.messages: list[dict[str, Any]] = []
    self._pending_images: list[dict[str, Any]] = []

  def init_messages(self, system: str, prompt: str) -> None:
    self.messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]

  def append_user(self, content: str) -> None:
    self.messages.append({"role": "user", "content": content})

  def _resolve_path(self, path: str) -> str:
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  def _estimate_prompt_tokens(self) -> int:
    total_chars = 0
    for m in self.messages:
      stripped = {k: v for k, v in m.items() if k != "output_items"}
      total_chars += len(json.dumps(stripped))
    return total_chars // 4

  def _unread_tools(self) -> list[dict[str, Any]]:
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False, reserve: float = 180.0) -> bool:
    unread_ids = {id(m) for m in self._unread_tools()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    cuts: list[int] = []
    size = max(
        self._estimate_prompt_tokens(),
        self.llm.last_prompt_tokens if force else 0,
    )
    target = results if force else results[:-KEEP_RECENT_RESULTS]
    for n, m in target:
      if force and self.llm.context_window and size <= self.llm.compact_at():
        break
      if isinstance(m.get("content"), str) and len(m["content"]) > 600 and id(m) not in unread_ids:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... trimmed to save context; re-run tool if needed ...]"
        )
        cuts.append(n)

    # Also drop old image payloads (> 4 messages ago) so base64 images don't bloat history.
    for m in self.messages[:-4]:
      if isinstance(m.get("content"), list) and any(
          isinstance(p, dict) and p.get("type") == "image_url"
          for p in m["content"]
      ):
        texts = [
            p.get("text", "")
            for p in m["content"]
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        m["content"] = "\n".join(texts + ["[earlier image compacted]"])
        cuts.append(-1)

    if cuts:
      self.telemetry.compactions += 1
      await self.session.log(
          f"[{self.role_name}] compacted {len(cuts)} older tool/image items"
      )
      self.llm.last_prompt_tokens = self._estimate_prompt_tokens()
      if (
          not force
          or not self.llm.context_window
          or self.llm.last_prompt_tokens <= self.llm.compact_at()
      ):
        return True

    cut = len(self.messages) - 6
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:
      return bool(cuts) or self._cut_unread()

    try:
      notes = await self.llm.stream(
          self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          [],
          "none",
          reserve,
      )
    except Exception as exc:
      await self.session.log(
          f"[{self.role_name}] compaction summary failed: {str(exc)[:180]}"
      )
      return bool(cuts) or self._cut_unread()

    await self.llm.report_usage(notes)
    text = visible(notes.text)
    if notes.finish is None or not text:
      return bool(cuts) or self._cut_unread()
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": (
                "Engineering notes from earlier turns (compacted to save "
                "context):\n"
                + text
            ),
        }]
        + self.messages[cut:]
    )
    self.telemetry.compactions += 1
    self.llm.last_prompt_tokens = self._estimate_prompt_tokens()
    await self.session.log(
        f"[{self.role_name}] replaced {cut - 2} messages with engineering notes"
    )
    return True

  def _cut_unread(self) -> bool:
    unread = [
        m
        for m in self._unread_tools()
        if isinstance(m.get("content"), str) and len(m["content"]) > 2 * UNREAD_KEEP
    ]
    if not unread:
      return False
    for m in unread:
      keep = max(UNREAD_KEEP, len(m["content"]) // 2)
      m["content"] = clip(m["content"], keep)
    self.llm.last_prompt_tokens = self._estimate_prompt_tokens()
    return True

  async def _exec_tool(self, name: str, args: dict[str, Any], reserve: float) -> str:
    self.telemetry.record_tool(name)
    await self.session.log(
        f"[{self.role_name}] {name} {json.dumps(args)[:320]}"
    )
    limit = self.config.tool_result_chars
    try:
      if name == "mcp_call":
        target = str(args.get("tool", ""))
        m_args = args.get("arguments") or {}
        if isinstance(m_args, str):
          m_args = json.loads(m_args)
        return clip(await self.mcp.invoke(target, m_args), limit)
      if name in self.mcp.registry:
        return clip(await self.mcp.invoke(name, args), limit)
      if name == "mcp_find":
        return self.mcp.find(str(args.get("query", "")))
      if name == "bash":
        cap = int(self.session.limits.get("exec_timeout_sec") or 600)
        left = self.session.time_left()
        if left is not None:
          cap = min(cap, max(1, int(left - reserve)))
        t_sec = taskbridge.positive_int(
            args.get("timeout_sec"), self.config.command_timeout_sec, cap
        )
        res = await self.session.exec(args["command"], t_sec)
        note = " (timed out)" if res.get("timed_out") else ""
        return clip(
            f"exit code {res['exit_code']}{note}\n{res['output'] or '(no output)'}",
            limit,
        )
      if name == "read_file":
        path = args["path"]
        data = await self.session.read_file(self._resolve_path(path))
        if b"\0" in data[:8192]:
          return (
              f"{path} is binary ({len(data)} bytes); inspect via bash/python3 "
              "or inspect_image if it is a PNG/JPEG."
          )
        return clip(data.decode("utf-8", "replace") or "(empty file)", limit)
      if name == "write_file" and not self.read_only:
        path = args["path"]
        size = await self.session.write_file(
            self._resolve_path(path),
            args["content"],
            append=bool(args.get("append", False)),
        )
        return f"wrote {size} bytes to {path}"
      if name == "edit_file" and not self.read_only:
        path = args["path"]
        old_text = args["old_text"]
        new_text = args["new_text"]
        replace_all = bool(args.get("replace_all", False))
        text = (await self.session.read_file(self._resolve_path(path))).decode(
            "utf-8"
        )
        count = text.count(old_text) if old_text else 0
        if count == 0:
          return f"error: old_text not found in {path}"
        if count > 1 and not replace_all:
          return (
              f"error: old_text occurs {count} times in {path}; add context or "
              "set replace_all=true"
          )
        await self.session.write_file(
            self._resolve_path(path),
            text.replace(old_text, new_text, -1 if replace_all else 1),
        )
        return f"replaced {count if replace_all else 1} occurrence(s) in {path}"
      if name == "inspect_image":
        return await self._inspect_image(args["path"], args.get("focus", ""))
      return f"error: unknown or disallowed tool {name!r}"
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  async def _inspect_image(self, path: str, focus: str) -> str:
    if not self.llm.supports_images:
      return (
          "image inspection is unavailable for this text-only model; extract "
          "text/geometry using bash/python3 instead."
      )
    resolved = self._resolve_path(path)
    data = await self.session.read_file(resolved)
    if not data:
      return f"error: {path} is empty"
    if len(data) > MAX_IMAGE_BYTES:
      return (
          f"error: {path} is {len(data)} bytes (> 2 MiB limit); downsample or "
          "crop it with PIL or /tmp/_pegate/helpers/inspect_pdf_tiles.py first."
      )
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else "png"
    mime = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }.get(ext, "image/png")
    b64 = base64.b64encode(data).decode("ascii")
    self._pending_images.append({
        "path": path,
        "focus": focus,
        "data_url": f"data:{mime};base64,{b64}",
    })
    self.telemetry.images_inspected += 1
    return (
        f"Loaded image {path} ({len(data)} bytes). The image is attached in "
        "the following user message for visual inspection."
    )

  async def run(self, until_remaining_sec: float) -> str:
    """Runs turns until the model gives a final text reply or time budget expires."""
    nudges, head = 0, ""
    wrap_up_prompt = (
        "Time budget for this phase is up. Stop calling tools and immediately "
        "reply with your concise, complete summary."
    )
    while True:
      left = self.session.time_left()
      wrap_up = left is not None and left <= until_remaining_sec
      if wrap_up:
        self.messages.append({"role": "user", "content": wrap_up_prompt})
        reserve = max(
            5.0,
            min(
                float(self.config.wrap_up_sec),
                max(0.0, left - 10.0),
            ),
        )
        try:
          reply = await self.llm.complete(
              self.messages,
              self.tools,
              "none",
              reserve=max(0.0, left - reserve),
              on_context_full=lambda: self.compact(force=True, reserve=5.0),
              head=head,
              update_final=self.update_final,
          )
          text = visible(head + reply.text)
          if self.update_final and text:
            self.session.final_message = text
          return text or head or self.session.final_message
        except (CutOff, OutOfTime, BudgetExceeded):
          return head or self.session.final_message

      try:
        reply = await self.llm.complete(
            self.messages,
            self.tools,
            "auto",
            reserve=until_remaining_sec,
            on_context_full=lambda: self.compact(
                force=True, reserve=until_remaining_sec
            ),
            head=head,
            update_final=self.update_final,
        )
      except BudgetExceeded as exc:
        self.telemetry.exit_reason = "budget_cap"
        await self.session.log(f"[{self.role_name}] {exc}")
        return head or self.session.final_message
      except (CutOff, OutOfTime):
        return head or self.session.final_message

      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      if self.update_final and text:
        self.session.final_message = text

      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  "Your reply hit the output token limit. Continue directly "
                  "from where it stopped (write large artifacts to files with "
                  "write_file instead of printing them in full)."
              ),
          })
          continue
        if visible(reply.text) or nudges >= MAX_NUDGES:
          return text or self.session.final_message
        nudges += 1
        self.messages.append({
            "role": "user",
            "content": "Continue and conclude with your complete answer.",
        })
        continue

      nudges, head = 0, ""
      self._pending_images.clear()
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self._exec_tool(call["name"], args, until_remaining_sec)
            if isinstance(args, dict)
            else args
        )
        if reply.finish == "length" and isinstance(args, str):
          result += (
              " Your reply hit the output token limit; write large files in "
              "parts using append=true."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )

      if self._pending_images and self.llm.supports_images:
        blocks: list[dict[str, Any]] = []
        for img in self._pending_images:
          label = f"Image `{img['path']}`"
          if img["focus"]:
            label += f" (focus: {img['focus']})"
          blocks.append({"type": "text", "text": label})
          blocks.append(
              {"type": "image_url", "image_url": {"url": img["data_url"]}}
          )
        self.messages.append({"role": "user", "content": blocks})
        self._pending_images.clear()

      left = self.session.time_left()
      if left is not None and self.messages[-1]["role"] == "tool":
        step_min = max(0, int((left - until_remaining_sec) // 60))
        self.messages[-1]["content"] += (
            f"\n[{step_min} min left in {self.role_name} phase; "
            f"{int(left // 60)} min total remaining]"
        )

      if self.llm.last_prompt_tokens > self.llm.compact_at():
        await self.compact(force=False, reserve=until_remaining_sec)
