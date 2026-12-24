"""Per-session streaming OpenAI-compatible client with model quirk adaptation.

Supports all 12 Google-sponsored PLE models (Claude Opus 5.5 cache breakpoints
and signed thinking_blocks, Gemini 4 thought signatures in extra_content,
Responses API fallback, proactive/reactive compaction, and automatic multimodal
fallback for text-only open-weight models). Zero mutable module-level state.
"""

from __future__ import annotations

import asyncio
import json
import re
import types
from typing import Any

import openai
import taskbridge

from .config import PEGateConfig
from .telemetry import SessionTelemetry

RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)|extra (inputs|fields)|unexpected",
    re.I,
)
IMAGE_UNSUPPORTED = re.compile(
    r"image_url|image|vision|multimodal|media|content.*string",
    re.I,
)
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}
RETRY_WAITS = (5, 15, 30, 60, 120)
MIN_OUTPUT = 1024
CONTEXT_MARGIN = 1024


class OutOfTime(Exception):
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):
  """Raised when a streamed reply is cut off by its per-call deadline."""


class BudgetExceeded(Exception):
  """Raised when optional dev token budget is exceeded."""


class StreamBadRequest(openai.OpenAIError):
  """Raised when an SSE stream reports a non-retryable bad request error."""


class StreamCut(openai.OpenAIError):
  """Raised when an SSE stream ends before reporting a finish reason."""


def visible(text: str | None) -> str:
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def merged(old: Any, new: Any, key: str = "") -> Any:
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def signed(block: Any) -> bool:
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(
    messages: list[dict[str, Any]], cache_mark: bool
) -> list[dict[str, Any]]:
  if not cache_mark or not messages:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m = out[i]
    content = m.get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    elif isinstance(content, list) and content:
      copied = [dict(part) if isinstance(part, dict) else part for part in content]
      if isinstance(copied[-1], dict):
        copied[-1]["cache_control"] = {"type": "ephemeral"}
      out[i] = {**m, "content": copied}
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def strip_images(messages: list[dict[str, Any]]) -> bool:
  """Replaces any multimodal image_url blocks with text placeholders in place."""
  changed = False
  for m in messages:
    content = m.get("content")
    if not isinstance(content, list):
      continue
    has_img = any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in content
    )
    if not has_img:
      continue
    changed = True
    texts = [
        p.get("text", "")
        for p in content
        if isinstance(p, dict) and p.get("type") == "text"
    ]
    texts.append(
        "[image attachment omitted: active model endpoint does not accept "
        "image_url inputs; use bash/python text/CAD extraction instead]"
    )
    m["content"] = "\n".join(t for t in texts if t)
  return changed


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      content = m["content"]
      if isinstance(content, list):
        converted = []
        for part in content:
          if isinstance(part, dict) and part.get("type") == "text":
            converted.append({"type": "input_text", "text": part.get("text", "")})
          elif isinstance(part, dict) and part.get("type") == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            converted.append({"type": "input_image", "image_url": url})
        content = converted
      items.append({"role": m["role"], "content": content})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = next(calls, None) if item.get("type") == "function_call" else None
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


def stream_error(error: Any) -> openai.OpenAIError:
  def field(name: str) -> Any:
    return error.get(name) if isinstance(error, dict) else getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class Reply:
  """Accumulates a streamed completion response and its tool calls."""

  def __init__(self) -> None:
    self.text: str = ""
    self.reasoning: str = ""
    self.calls: dict[int, dict[str, Any]] = {}
    self.usage: Any = None
    self.finish: str | None = None
    self.extra: dict[str, Any] = {}
    self._by_index: dict[int, int] = {}
    self._by_id: dict[str, int] = {}
    self._last: int | None = None

  def add_call(self, part: Any) -> None:
    index = getattr(part, "index", None)
    call_id = getattr(part, "id", None) or ""
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if key is not None and call_id and self.calls[key]["id"] not in ("", call_id):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    msg: dict[str, Any] = {
        **self.extra,
        "role": "assistant",
        "content": self.text or None,
    }
    if self.calls:
      msg["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      msg["reasoning_content"] = self.reasoning
    return drop_thinking(msg, unless=signed)


class LLMClient:
  """Session-scoped OpenAI-compatible client with adaptive parameter fallback."""

  def __init__(
      self,
      session: taskbridge.Session,
      config: PEGateConfig,
      telemetry: SessionTelemetry,
      client: Any | None = None,
  ) -> None:
    self.session = session
    self.config = config
    self.telemetry = telemetry
    self._owns_client = client is None
    self.client = client or openai.AsyncOpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        max_retries=0,
        timeout=900,
    )
    self.output_ceiling = config.max_output_tokens
    self.context_window: int | None = None
    self.max_output = self.output_ceiling
    self.token_limit = "max_completion_tokens"
    self.effort: dict[str, Any] = (
        {"reasoning_effort": config.reasoning_effort}
        if config.reasoning_effort
        else {}
    )
    self.responses = config.model_name.lower().startswith(RESPONSES_MODELS)
    self.supports_images = True
    self.last_prompt_tokens = 0

  async def aclose(self) -> None:
    if self._owns_client and hasattr(self.client, "close"):
      try:
        await self.client.close()
      except Exception:
        pass

  def learn_context(self, error: str) -> bool:
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.last_prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    if not self.context_window:
      return None
    return self.context_window - self.last_prompt_tokens - CONTEXT_MARGIN

  def output_limit(self) -> int:
    room = self.room()
    if room is None:
      return self.output_ceiling
    return max(MIN_OUTPUT, min(self.output_ceiling, room))

  def compact_at(self) -> int:
    if not self.context_window:
      return self.config.compact_at_tokens
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(
            self.config.compact_at_tokens,
            self.context_window - room - CONTEXT_MARGIN,
        ),
    )

  def _use_responses(self, error: str) -> bool:
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def _use_max_tokens(self, error: str) -> bool:
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def _drop_effort(self, error: str) -> bool:
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def _shrink_output(self, error: str) -> bool:
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def _drop_images(self, error: str, messages: list[dict[str, Any]]) -> bool:
    if not self.supports_images or not IMAGE_UNSUPPORTED.search(error):
      return False
    if not strip_images(messages):
      return False
    self.supports_images = False
    return True

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
      update_final: bool = False,
  ) -> Reply:
    if (
        self.config.dev_max_tokens is not None
        and self.telemetry.total_tokens >= self.config.dev_max_tokens
    ):
      raise BudgetExceeded(
          f"dev token ceiling reached ({self.telemetry.total_tokens} >= "
          f"{self.config.dev_max_tokens})"
      )

    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read() -> None:
      if self.responses:
        await self._respond(reply, messages, tools, tool_choice)
        return
      kwargs: dict[str, Any] = {
          "model": self.config.model_name,
          "messages": marked(messages, self.config.cache_mark),
          "stream": True,
          "stream_options": {"include_usage": True},
          **self.effort,
          self.token_limit: self.max_output,
      }
      if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice
      stream = await self.client.chat.completions.create(**kwargs)
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    timeout = None if left is None else max(1.0, left - reserve)
    try:
      await asyncio.wait_for(read(), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if update_final and head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc

    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(messages)}"
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def _respond(
      self,
      reply: Reply,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      tool_choice: str,
  ) -> None:
    effort = self.effort.get("reasoning_effort")
    kwargs: dict[str, Any] = {
        "model": self.config.model_name,
        "input": response_input(messages),
        "stream": True,
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": self.max_output,
    }
    if tools:
      kwargs["tools"] = [
          {"type": "function", **t["function"], "strict": False} for t in tools
      ]
      kwargs["tool_choice"] = tool_choice
    if effort:
      kwargs["reasoning"] = {"effort": effort}
    stream = await self.client.responses.create(**kwargs)
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def report_usage(self, reply: Reply) -> None:
    usage = reply.usage
    if usage is None:
      return
    inp = usage.prompt_tokens or 0
    out = usage.completion_tokens or 0
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    self.last_prompt_tokens = inp
    self.telemetry.record_usage(inp, out, cached)
    await self.session.usage(self.config.model_name, inp, out, cached)

  async def complete(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      on_context_full: Any,
      head: str | None = None,
      update_final: bool = False,
  ) -> Reply:
    waits = iter(RETRY_WAITS)
    while True:
      try:
        reply = await self.stream(
            messages,
            tools,
            tool_choice,
            reserve,
            head=head,
            update_final=update_final,
        )
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        await self.report_usage(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400:
          if await self._remedy(str(exc), messages, on_context_full):
            continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure: Exception = exc
      except StreamBadRequest as exc:
        if await self._remedy(str(exc), messages, on_context_full):
          continue
        raise
      except (openai.APIError, StreamCut) as exc:
        failure = exc

      wait = next(waits, None)
      if wait is None:
        raise failure
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:260]}); no time left to wait "
            f"{wait}s"
        )
        raise OutOfTime(str(failure)[:260]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:260]}); retrying in {wait}s"
      )
      await asyncio.sleep(wait)

  async def _remedy(
      self,
      error: str,
      messages: list[dict[str, Any]],
      on_context_full: Any,
  ) -> bool:
    if CONTEXT_FULL.search(error):
      sent, measured = self.max_output, self.learn_context(error)
      if measured and (self.room() or 0) >= MIN_OUTPUT and self.output_limit() < sent:
        return True
      return bool(
          await on_context_full()
          or (not measured and self.output_limit() < sent)
      )
    return (
        self._drop_images(error, messages)
        or self._use_responses(error)
        or self._use_max_tokens(error)
        or self._drop_effort(error)
        or self._shrink_output(error)
    )
