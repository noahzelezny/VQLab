"""Span types of a rendered Qwen3.5 / 3.6 chat conversation, and the
converter of Chuck (Anthropic-style) messages into the chat-template
messages that render it.

One home below both users: `score agreement` reports top-1 agreement per
span type over Chuck traces, and `fit dspark data` tags each training
token with its span (the drafter is weighted and scored per span).
"""
from __future__ import annotations

import re
from enum import IntEnum

import numpy as np


class Span(IntEnum):
    """What a token is, read from the rendered template's markers."""
    PROMPT = 0        # system / user turns and template framing
    THINKING = 1      # inside <think>...</think>
    TOOL_ARGS = 2     # inside <tool_call>...</tool_call>
    TOOL_RESULT = 3   # inside <tool_response>...</tool_response> (not model output)
    TEXT = 4          # plain assistant text
    PLAN = 5          # assistant text lines that are numbered or bulleted steps


# Qwen3.5 / 3.6 chat-template markers (both families' templates).
_TURN = re.compile(r"<\|im_start\|>(\w+)\n(.*?)(?:<\|im_end\|>|\Z)", re.DOTALL)
_INNER = {"assistant": ((re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL),
                         Span.THINKING),
                        (re.compile(r"<tool_call>.*?(?:</tool_call>|\Z)", re.DOTALL),
                         Span.TOOL_ARGS)),
          "user": ((re.compile(r"<tool_response>.*?(?:</tool_response>|\Z)", re.DOTALL),
                    Span.TOOL_RESULT),),
          "tool": ((re.compile(r"<tool_response>.*?(?:</tool_response>|\Z)", re.DOTALL),
                    Span.TOOL_RESULT),)}
_PLAN_LINE = re.compile(r"^[ \t]*(?:\d+[.)]|[-*]|Step \d+:?)[ \t]+.*$", re.MULTILINE)


def classify(text: str) -> np.ndarray:
    """Span type (int8) of every character of a rendered conversation.

    Outside any turn, and in system / user turns, it is PROMPT; an assistant
    turn is TEXT except its think blocks, tool calls and plan-step lines; a
    tool response anywhere is TOOL_RESULT."""
    out = np.full(len(text), Span.PROMPT, dtype=np.int8)
    for turn in _TURN.finditer(text):
        role, start = turn.group(1), turn.start(2)
        body = turn.group(2)
        if role == "assistant":   # its closing marker is model output too
            out[start:turn.end()] = Span.TEXT
            for line in _PLAN_LINE.finditer(body):
                out[start + line.start():start + line.end()] = Span.PLAN
        for pat, span in _INNER.get(role, ()):
            for m in pat.finditer(body):
                out[start + m.start():start + m.end()] = span
    return out


def tool_schema(t: dict) -> dict:
    """A Chuck (Anthropic-style) tool definition as the OpenAI form chat
    templates render."""
    return {"type": "function",
            "function": {"name": t["name"],
                         "description": t.get("description", ""),
                         "parameters": (t.get("input_schema") or t.get("parameters")
                                        or {})}}


def _assistant(parts: list[dict]) -> dict:
    thinking = "".join(p.get("thinking", "") for p in parts
                       if p.get("type") == "thinking")
    text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
    calls = [{"type": "function",
              "function": {"name": p["name"], "arguments": p.get("input") or {}}}
             for p in parts if p.get("type") == "tool_use"]
    msg: dict = {"role": "assistant", "content": text.strip()}
    if thinking:
        msg["reasoning_content"] = thinking.strip()
    if calls:
        msg["tool_calls"] = calls
    return msg


def _result_text(content: object) -> str:
    if isinstance(content, list):
        return "".join(c.get("text", "") if isinstance(c, dict) else str(c)
                       for c in content)
    return str(content)


def chat_messages(role: str, content: str | list[dict]) -> list[dict]:
    """One Chuck message (a string, or Anthropic-style parts) as the
    chat-template messages it renders as: assistant parts -> one message
    with reasoning_content / content / tool_calls, each tool_result part ->
    a `tool` message, each text part -> a `role` message. The one converter
    of Chuck messages (score agreement's traces, `chuck export calls` rows in fit dspark)."""
    if isinstance(content, str):
        return [{"role": role, "content": content}]
    if role == "assistant":
        return [_assistant(content)]
    out = []
    for p in content:
        if p.get("type") == "tool_result":
            out.append({"role": "tool", "content": _result_text(p.get("content"))})
        elif p.get("type") == "text":
            out.append({"role": role, "content": p.get("text", "")})
    return out


def token_spans(char_spans: np.ndarray, offsets: list[tuple[int, int]]) -> np.ndarray:
    """Each token's span type: that of its first character (a zero-width
    token takes the span at its offset, PROMPT past the end)."""
    n = len(char_spans)
    return np.array([char_spans[s] if s < n else Span.PROMPT for s, _ in offsets],
                    dtype=np.int8)
