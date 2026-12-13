"""Production HTTP/SSE Serving Layer (OpenAI + Anthropic + Ops/Telemetry) for flash-next-tinygrad.

Drop-in compatible with `~/local-api-router` and Strata/llama.cpp/Claude/Pi harnesses:
  - OpenAI API:
      * GET  /v1/models
      * POST /v1/chat/completions (streaming SSE & non-streaming, tools/tool_choice,
        enable_thinking & reasoning_effort, multimodal image_url data URIs,
        usage.prompt_tokens_details.cached_tokens, llama.cpp/Strata `timings`).
  - Anthropic API:
      * POST /v1/messages (and /v1/v1/messages, query strip ?beta=true; streaming SSE
        message_start / content_block_start / thinking_delta / text_delta /
        input_json_delta / content_block_stop / message_delta / message_stop;
        cache_read_input_tokens, tool_use & tool_result blocks).
  - Ops & Telemetry:
      * GET /health
      * GET /metrics (JSON or Prometheus exposition with ?format=prometheus / Accept: text/plain)
  - Router TOML snippet generator: `generate_router_toml_entry()`.

Zero external HTTP dependencies (stdlib `ThreadingHTTPServer`, matching `local-api-router` and Strata).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import sys
import time
import traceback
from typing import Any, Dict, Iterable, Iterator, List, Optional, Protocol, Sequence, Set, Tuple, Union
import urllib.parse
import uuid

from flash_next.config import DEFAULT_HIPPO_PATHS, EngineConfig
from flash_next.interfaces import SamplingParams
from flash_next.kv.paged_pool import PagedKVPool
from flash_next.kv.radix_cache import RadixPrefixCache
from flash_next.scheduler import (
    ContinuousBatchScheduler,
    DEFAULT_EOS_TOKEN_IDS,
    MockBackendRunner,
    TokenEvent,
)
from flash_next.vision import (
    ElasticVisionManager,
    IMAGE_PAD_TOKEN_ID,
    ImageGrid,
    VISION_END_TOKEN_ID,
    VISION_START_TOKEN_ID,
    build_mrope_position_ids,
)


# Verified Qwen3.8-Flash-Next special token IDs
SPECIAL_TOKENS: Dict[str, int] = {
    "<|endoftext|>": 248044,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<|vision_start|>": VISION_START_TOKEN_ID,
    "<|vision_end|>": VISION_END_TOKEN_ID,
    "<|image_pad|>": IMAGE_PAD_TOKEN_ID,
    "<|video_pad|>": 248057,
    "<tool_call>": 248058,
    "</tool_call>": 248059,
    "<tool_response>": 248066,
    "</tool_response>": 248067,
    "<think>": 248068,
    "</think>": 248069,
}
ID_TO_SPECIAL: Dict[int, str] = {v: k for k, v in SPECIAL_TOKENS.items()}


# ----------------------------------------------------------------------
# Tokenizer Protocol & Lossless CPU/Mock Tokenizer
# ----------------------------------------------------------------------
class TokenizerProtocol(Protocol):
    eos_token_ids: Set[int]
    def encode(self, text: str) -> List[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...
    def decode_token(self, token_id: int) -> str: ...



class _TokenStreamDecoder:
    """Safe incremental token->text decoder (preserves multi-byte UTF-8 across BPE tokens)."""

    def __init__(self, tokenizer: Any) -> None:
        self._tok = tokenizer
        self._stream = None
        if hasattr(tokenizer, "token_to_bytes"):
            from flash_next.loaders.tokenizer import StreamingDetokenizer
            self._stream = StreamingDetokenizer(tokenizer, skip_special_tokens=False)

    def push(self, token_id: int) -> str:
        if self._stream is not None:
            return self._stream.push(int(token_id))
        return self._tok.decode_token(int(token_id))

    def flush(self) -> str:
        if self._stream is not None:
            return self._stream.flush()
        return ""


def _normalize_messages_for_jinja(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI messages for Qwen3.8 chat_template.jinja (parse JSON tool arguments)."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        nm = dict(m)
        tcs = nm.get("tool_calls")
        if isinstance(tcs, list):
            new_tcs = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    new_tcs.append(tc)
                    continue
                ntc = dict(tc)
                fn = ntc.get("function")
                if isinstance(fn, dict):
                    nfn = dict(fn)
                    raw_args = nfn.get("arguments")
                    if isinstance(raw_args, str):
                        s = raw_args.strip()
                        if s:
                            try:
                                parsed = json.loads(s)
                                nfn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                nfn["arguments"] = {"raw": raw_args}
                        else:
                            nfn["arguments"] = {}
                    ntc["function"] = nfn
                new_tcs.append(ntc)
            nm["tool_calls"] = new_tcs
        out.append(nm)
    return out


class SimpleTextTokenizer:
    """Lossless deterministic tokenizer for CPU/mock testing preserving real Qwen3.8 special IDs."""

    _SPLIT_RE = re.compile(
        "(" + "|".join(re.escape(k) for k in sorted(SPECIAL_TOKENS.keys(), key=len, reverse=True)) + ")"
    )
    _PIECE_RE = re.compile(r"\S+|\s+")

    def __init__(self) -> None:
        self.eos_token_ids: Set[int] = set(DEFAULT_EOS_TOKEN_IDS)
        self._lock = threading.RLock()
        self._str_to_id: Dict[str, int] = dict(SPECIAL_TOKENS)
        self._id_to_str: Dict[int, str] = dict(ID_TO_SPECIAL)
        self._next_id = 1000

    def _intern(self, piece: str) -> int:
        tid = self._str_to_id.get(piece)
        if tid is not None:
            return tid
        while self._next_id in self._id_to_str:
            self._next_id += 1
        tid = self._next_id
        self._next_id += 1
        self._str_to_id[piece] = tid
        self._id_to_str[tid] = piece
        return tid

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        ids: List[int] = []
        with self._lock:
            for seg in self._SPLIT_RE.split(text):
                if not seg:
                    continue
                if seg in SPECIAL_TOKENS:
                    ids.append(SPECIAL_TOKENS[seg])
                else:
                    for m in self._PIECE_RE.finditer(seg):
                        ids.append(self._intern(m.group(0)))
        return ids

    def decode_token(self, token_id: int) -> str:
        with self._lock:
            return self._id_to_str.get(int(token_id), f"<tok_{token_id}>")

    def decode(self, token_ids: Sequence[int]) -> str:
        with self._lock:
            return "".join(self._id_to_str.get(int(t), f"<tok_{t}>") for t in token_ids)


# ----------------------------------------------------------------------
# Reasoning (<think>) & Tool Call (<tool_call>) Incremental Stream Parser
# ----------------------------------------------------------------------
@dataclass
class ParsedToolCall:
    call_id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class StreamEvent:
    kind: str  # "reasoning" | "content" | "tool_call"
    text: str = ""
    tool_call: Optional[ParsedToolCall] = None


def _coerce_xml_param(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s in ("true", "false", "null") or s[0] in ("{", "[", '"') or (
        s[0] in "-0123456789" and re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", s)
    ):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    return s


def parse_tool_call_body(body: str, *, id_prefix: str = "call_") -> Optional[ParsedToolCall]:
    """Parse either Qwen3.8 XML (`<function=NAME><parameter=K>V</parameter></function>`) or JSON tool call."""
    text = body.strip()
    if not text:
        return None
    cid = f"{id_prefix}{uuid.uuid4().hex[:12]}"

    # 1) Qwen3.8 XML format
    fm = re.search(r"<function=([^>\s]+)>", text)
    if fm:
        fname = fm.group(1).strip()
        args: Dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", text, re.S):
            pname = pm.group(1).strip()
            pval = pm.group(2)
            args[pname] = _coerce_xml_param(pval)
        return ParsedToolCall(call_id=cid, name=fname, arguments=args)

    # 2) JSON format (Qwen3 / Hermes)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "name" in obj:
            raw_args = obj.get("arguments", obj.get("input", {}))
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    raw_args = {"raw": raw_args}
            if not isinstance(raw_args, dict):
                raw_args = {}
            return ParsedToolCall(call_id=cid, name=str(obj["name"]), arguments=raw_args)
    except json.JSONDecodeError:
        pass
    return None


class ReasoningAndToolStreamParser:
    """Incremental parser splitting token text into reasoning, content, and structured tool_call events."""

    _TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")

    def __init__(
        self,
        *,
        thinking_enabled: bool = True,
        prompt_opened_think: bool = False,
        tool_id_prefix: str = "call_",
    ) -> None:
        self.thinking_enabled = thinking_enabled
        self.in_think = bool(thinking_enabled and prompt_opened_think)
        self._expect_optional_open_think = bool(thinking_enabled and prompt_opened_think)
        self._in_tool_call = False
        self._tool_buf = ""
        self._buf = ""
        self._strip_leading_ws_after_think = False
        self._tool_id_prefix = tool_id_prefix

    @classmethod
    def _partial_tag_suffix_len(cls, s: str) -> int:
        """Length of longest suffix of `s` that is a proper prefix of any control tag."""
        max_hold = 0
        for tag in cls._TAGS:
            lim = min(len(s), len(tag) - 1)
            for k in range(lim, 0, -1):
                if s.endswith(tag[:k]) and k > max_hold:
                    max_hold = k
                    break
        return max_hold

    def feed(self, piece: str) -> List[StreamEvent]:
        if not piece:
            return []
        self._buf += piece
        return self._drain(final=False)

    def flush(self) -> List[StreamEvent]:
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> List[StreamEvent]:
        events: List[StreamEvent] = []
        while self._buf:
            if self._in_tool_call:
                end_idx = self._buf.find("</tool_call>")
                if end_idx >= 0:
                    self._tool_buf += self._buf[:end_idx]
                    self._buf = self._buf[end_idx + len("</tool_call>") :]
                    self._in_tool_call = False
                    parsed = parse_tool_call_body(self._tool_buf, id_prefix=self._tool_id_prefix)
                    self._tool_buf = ""
                    if parsed is not None:
                        events.append(StreamEvent(kind="tool_call", tool_call=parsed))
                    continue
                if final:
                    # Unclosed tool call: try best-effort parse or emit as content
                    self._tool_buf += self._buf
                    self._buf = ""
                    self._in_tool_call = False
                    parsed = parse_tool_call_body(self._tool_buf, id_prefix=self._tool_id_prefix)
                    if parsed is not None:
                        events.append(StreamEvent(kind="tool_call", tool_call=parsed))
                    elif self._tool_buf.strip():
                        events.append(StreamEvent(kind="content", text=self._tool_buf))
                    self._tool_buf = ""
                    break
                # Hold back possible partial `</tool_call>` suffix
                hold = self._partial_tag_suffix_len(self._buf)
                if len(self._buf) > hold:
                    self._tool_buf += self._buf[: len(self._buf) - hold]
                    self._buf = self._buf[len(self._buf) - hold :]
                break

            if self.in_think:
                # If prompt pre-opened <think> and model also emits a leading <think>, swallow it cleanly
                if self._expect_optional_open_think:
                    stripped = self._buf.lstrip()
                    if not stripped:
                        if final:
                            self._buf = ""
                        break
                    if stripped.startswith("<think>"):
                        idx = self._buf.find("<think>") + len("<think>")
                        self._buf = self._buf[idx:]
                        if self._buf.startswith("\n"):
                            self._buf = self._buf[1:]
                        self._expect_optional_open_think = False
                        continue
                    if not final and any("<think>".startswith(stripped) for _ in (0,)):
                        break
                    self._expect_optional_open_think = False

                end_idx = self._buf.find("</think>")
                if end_idx >= 0:
                    pre = self._buf[:end_idx]
                    if pre:
                        events.append(StreamEvent(kind="reasoning", text=pre))
                    self._buf = self._buf[end_idx + len("</think>") :]
                    self.in_think = False
                    self._strip_leading_ws_after_think = True
                    continue
                if final:
                    if self._buf:
                        events.append(StreamEvent(kind="reasoning", text=self._buf))
                        self._buf = ""
                    break
                hold = self._partial_tag_suffix_len(self._buf)
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    events.append(StreamEvent(kind="reasoning", text=self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            # Normal content mode (outside <think> and outside <tool_call>)
            if self._strip_leading_ws_after_think:
                stripped = self._buf.lstrip("\r\n")
                if not stripped:
                    self._buf = ""
                    break
                self._buf = stripped
                self._strip_leading_ws_after_think = False

            # Locate earliest control tag
            next_pos = -1
            next_tag = ""
            for tag in ("<think>", "</think>", "<tool_call>"):
                p = self._buf.find(tag)
                if p >= 0 and (next_pos < 0 or p < next_pos):
                    next_pos = p
                    next_tag = tag

            if next_pos >= 0:
                if next_pos > 0:
                    events.append(StreamEvent(kind="content", text=self._buf[:next_pos]))
                self._buf = self._buf[next_pos + len(next_tag) :]
                if next_tag == "<think>":
                    if self.thinking_enabled:
                        self.in_think = True
                        self._expect_optional_open_think = False
                        if self._buf.startswith("\n"):
                            self._buf = self._buf[1:]
                elif next_tag == "</think>":
                    self._strip_leading_ws_after_think = True
                elif next_tag == "<tool_call>":
                    self._in_tool_call = True
                    self._tool_buf = ""
                continue

            if final:
                if self._buf:
                    events.append(StreamEvent(kind="content", text=self._buf))
                    self._buf = ""
                break

            hold = self._partial_tag_suffix_len(self._buf)
            emit_len = len(self._buf) - hold
            if emit_len > 0:
                events.append(StreamEvent(kind="content", text=self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
            break

        return events


# ----------------------------------------------------------------------
# Chat Template Rendering & Multimodal Expansion
# ----------------------------------------------------------------------
def resolve_thinking_flags(req: Dict[str, Any]) -> Tuple[bool, str]:
    """Resolve unified `(enable_thinking, reasoning_effort)` from OpenAI or Anthropic requests.

    Compatible with both Strata (`reasoning_effort: "none"`) and tinygrad (`enable_thinking: false`)
    as well as Anthropic (`thinking: {"type": "enabled"|"disabled"}`).
    """
    ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
    # Explicit Anthropic thinking block
    anth_thinking = req.get("thinking")
    if isinstance(anth_thinking, dict):
        ttype = str(anth_thinking.get("type", "enabled")).lower()
        if ttype == "disabled":
            return False, "none"
        return True, "xhigh"

    # Explicit enable_thinking flag
    if "enable_thinking" in req:
        et = bool(req["enable_thinking"])
        if not et:
            return False, "none"
    if "enable_thinking" in ctk:
        et = bool(ctk["enable_thinking"])
        if not et:
            return False, "none"

    # reasoning_effort
    effort = req.get("reasoning_effort", ctk.get("reasoning_effort", "xhigh"))
    effort_s = str(effort or "xhigh").lower()
    if effort_s in ("none", "off", "disabled", "no_think"):
        return False, "none"
    if effort_s == "high":
        effort_s = "xhigh"
    if effort_s not in ("xhigh", "medium", "low"):
        effort_s = "xhigh"
    return True, effort_s


def _extract_images_and_text_from_content(
    content: Any,
    images_out: List[str],
) -> str:
    """Flatten OpenAI or Anthropic multimodal message content into Qwen3.8 template text + image URIs."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts: List[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
            continue
        if not isinstance(item, dict):
            continue
        itype = item.get("type", "")
        if itype == "text" or "text" in item:
            parts.append(str(item.get("text", "")))
        elif itype == "image_url" or "image_url" in item:
            img_obj = item.get("image_url", {})
            url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj)
            if url:
                images_out.append(url)
                parts.append("<|vision_start|><|image_pad|><|vision_end|>")
        elif itype == "image":
            src = item.get("source", {})
            if isinstance(src, dict) and src.get("type") == "base64":
                mt = src.get("media_type", "image/png")
                data = src.get("data", "")
                images_out.append(f"data:{mt};base64,{data}")
                parts.append("<|vision_start|><|image_pad|><|vision_end|>")
            elif isinstance(item.get("image"), str):
                images_out.append(item["image"])
                parts.append("<|vision_start|><|image_pad|><|vision_end|>")
    return "".join(parts)


def render_qwen38_prompt(
    messages: Sequence[Dict[str, Any]],
    *,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    enable_thinking: bool = True,
    reasoning_effort: str = "xhigh",
    add_generation_prompt: bool = True,
) -> Tuple[str, List[str]]:
    """Render Qwen3.8-Flash-Next ChatML prompt matching `chat_template.jinja` + extract image URIs."""
    images: List[str] = []
    sys_parts: List[str] = []
    idx = 0
    while idx < len(messages) and messages[idx].get("role") in ("system", "developer"):
        txt = _extract_images_and_text_from_content(messages[idx].get("content"), images).strip()
        if txt:
            sys_parts.append(txt)
        idx += 1
    merged_sys = "\n".join(sys_parts)

    reasoning_note = ""
    if enable_thinking:
        if reasoning_effort == "xhigh":
            reasoning_note = (
                "Reasoning effort is set to xhigh. Please think carefully through the task, "
                "validate key assumptions, consider plausible alternatives, and prioritize "
                "correctness, consistency, and clarity in the final answer."
            )
        elif reasoning_effort == "low":
            reasoning_note = (
                "Reasoning effort is set to low. Keep your thinking brief and focused, "
                "moving directly to the conclusion without unnecessary elaboration."
            )

    out: List[str] = []
    if tools:
        out.append("<|im_start|>system\n")
        if reasoning_note:
            out.append(reasoning_note + "\n\n")
        out.append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for t in tools:
            out.append("\n" + json.dumps(t, ensure_ascii=False))
        out.append(
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
            "</parameter>\n</function>\n</tool_call>"
        )
        if merged_sys:
            out.append("\n\n" + merged_sys)
        out.append("<|im_end|>\n")
    elif merged_sys or reasoning_note:
        out.append("<|im_start|>system\n")
        if reasoning_note and merged_sys:
            out.append(reasoning_note + "\n\n" + merged_sys)
        else:
            out.append(reasoning_note or merged_sys)
        out.append("<|im_end|>\n")

    for msg in messages[idx:]:
        role = msg.get("role", "user")
        content = _extract_images_and_text_from_content(msg.get("content"), images).strip()
        if role == "user":
            out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            rc = str(msg.get("reasoning_content") or "").strip()
            if rc:
                out.append(f"<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{content}")
            else:
                out.append(f"<|im_start|>assistant\n{content}")
            tcs = msg.get("tool_calls") or []
            for tc_i, tc in enumerate(tcs):
                fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                name = fn.get("name", "")
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        raw_args = {}
                prefix = "\n\n" if (tc_i == 0 and content) else ("\n" if tc_i > 0 else "")
                out.append(f"{prefix}<tool_call>\n<function={name}>\n")
                if isinstance(raw_args, dict):
                    for k, v in raw_args.items():
                        vstr = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                        out.append(f"<parameter={k}>\n{vstr}\n</parameter>\n")
                out.append("</function>\n</tool_call>")
            out.append("<|im_end|>\n")
        elif role == "tool":
            out.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")

    if add_generation_prompt:
        if enable_thinking:
            out.append("<|im_start|>assistant\n<think>\n")
        else:
            out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(out), images


def anthropic_to_openai_messages(req: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Convert an Anthropic `/v1/messages` request body into normalized messages + OpenAI-style tools."""
    messages: List[Dict[str, Any]] = []
    sys_val = req.get("system")
    if isinstance(sys_val, str) and sys_val.strip():
        messages.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        sys_txt = "\n".join(
            str(b.get("text", "")) for b in sys_val if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
        if sys_txt:
            messages.append({"role": "system", "content": sys_txt})

    for m in req.get("messages", []):
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": str(content or "")})
            continue

        if role == "assistant":
            text_parts: List[str] = []
            think_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "thinking":
                    think_parts.append(str(blk.get("thinking", "")))
                elif btype == "text":
                    text_parts.append(str(blk.get("text", "")))
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": blk.get("id", f"toolu_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {
                            "name": blk.get("name", ""),
                            "arguments": blk.get("input", {}),
                        },
                    })
            msg_obj: Dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if think_parts:
                msg_obj["reasoning_content"] = "\n".join(think_parts)
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls
            messages.append(msg_obj)
        else:
            # user message may contain text, image, or tool_result blocks
            user_blocks: List[Dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    if user_blocks:
                        messages.append({"role": "user", "content": user_blocks})
                        user_blocks = []
                    tr_content = blk.get("content", "")
                    if isinstance(tr_content, list):
                        tr_content = "\n".join(
                            str(x.get("text", "")) for x in tr_content if isinstance(x, dict)
                        )
                    messages.append({"role": "tool", "content": str(tr_content)})
                else:
                    user_blocks.append(blk)
            if user_blocks:
                messages.append({"role": "user", "content": user_blocks})

    tools: List[Dict[str, Any]] = []
    for t in req.get("tools") or []:
        if not isinstance(t, dict):
            continue
        tools.append({
            "type": "function",
            "function": {
                "name": t.get("name", ""),
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            },
        })
    return messages, tools


# ----------------------------------------------------------------------
# llama.cpp / Strata-Compatible Timings Helper
# ----------------------------------------------------------------------
def build_timings(done: TokenEvent) -> Dict[str, Any]:
    """Format request timings in llama.cpp/Strata benchmark field names."""
    cache_n = int(done.cached_tokens)
    prompt_n = max(0, int(done.prompt_tokens) - cache_n)
    prompt_ms = round(float(done.prompt_ms), 2)
    decode_ms = round(float(done.decode_ms), 2)
    gen = int(done.completion_tokens)
    timings: Dict[str, Any] = {
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n > 0 else None,
        "prompt_per_second": round(prompt_n / (prompt_ms / 1000.0), 1) if (prompt_n > 0 and prompt_ms > 0) else None,
        "predicted_n": gen,
        "predicted_ms": decode_ms,
        "predicted_per_token_ms": round(decode_ms / gen, 3) if gen > 0 else None,
        "predicted_per_second": round(gen / (decode_ms / 1000.0), 1) if (gen > 0 and decode_ms > 0) else None,
    }
    if done.drafts_proposed > 0:
        timings["draft_n"] = int(done.drafts_proposed)
        timings["draft_n_accepted"] = int(done.drafts_accepted)
    return timings


# ----------------------------------------------------------------------
# Service Core (wires Scheduler + KVPool + RadixCache + Vision + Tokenizer)
# ----------------------------------------------------------------------
class ServingEngine:
    """High-level serving facade combining scheduler, KV pool, Radix cache, vision & tokenizer."""

    def __init__(
        self,
        scheduler: ContinuousBatchScheduler,
        tokenizer: Optional[TokenizerProtocol] = None,
        vision: Optional[ElasticVisionManager] = None,
        *,
        model_id: str = "qwen3.8-flash-next",
        engine_cfg: Optional[EngineConfig] = None,
    ) -> None:
        self.scheduler = scheduler
        self.tokenizer: TokenizerProtocol = tokenizer or SimpleTextTokenizer()
        self.vision = vision
        self.model_id = model_id
        self.cfg = engine_cfg or scheduler.cfg
        self.created_at = int(time.time())
        self._lock = threading.RLock()
        self._active_requests = 0

    def prepare_prompt(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        enable_thinking: bool = True,
        reasoning_effort: str = "xhigh",
    ) -> Tuple[List[int], Optional[List[Any]], Optional[Any]]:
        """Render template, encode any multimodal images via ElasticVisionManager, build M-RoPE IDs."""
        prompt_text, image_uris = render_qwen38_prompt(
            messages,
            tools=tools,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=True,
        )
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template_src", None):
            try:
                norm_msgs = _normalize_messages_for_jinja(messages)
                prompt_text = self.tokenizer.apply_chat_template(
                    norm_msgs,
                    tools=tools,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                )
            except Exception:
                pass
        token_ids = self.tokenizer.encode(prompt_text)

        if not image_uris:
            return token_ids, None, None

        encoded_embeds: List[Any] = []
        image_grids: List[ImageGrid] = []
        for uri in image_uris:
            if self.vision is not None:
                emb, grid = self.vision.encode_image(uri)
                encoded_embeds.append(emb)
                image_grids.append(grid)
            else:
                # Fallback placeholder grid if vision disabled/unattached
                image_grids.append(ImageGrid(nx=1, ny=1, nt=1))

        # Expand each single `<|image_pad|>` placeholder into `grid.n_tokens` pads
        expanded: List[int] = []
        g_idx = 0
        for tid in token_ids:
            if tid == IMAGE_PAD_TOKEN_ID and g_idx < len(image_grids):
                expanded.extend([IMAGE_PAD_TOKEN_ID] * image_grids[g_idx].n_tokens)
                g_idx += 1
            else:
                expanded.append(tid)

        mrope = build_mrope_position_ids(expanded, image_grids)
        return expanded, encoded_embeds or None, mrope.pos_ids

    def health(self) -> Dict[str, Any]:
        with self._lock:
            active = self._active_requests
        return {
            "status": "ok",
            "ready": True,
            "model": self.model_id,
            "active_requests": active,
            "kv_pool": self.scheduler.kv_pool.telemetry(),
            "radix_cache": self.scheduler.radix_cache.stats(),
            "scheduler": self.scheduler.stats(),
            "vision": self.vision.stats() if self.vision is not None else {"loaded": False, "enabled": False},
        }

    def metrics_dict(self) -> Dict[str, Any]:
        kv = self.scheduler.kv_pool.telemetry()
        rx = self.scheduler.radix_cache.stats()
        sc = self.scheduler.stats()
        vis = self.vision.stats() if self.vision is not None else {"loaded": False, "borrowed_vram_bytes": 0}
        return {
            "model": self.model_id,
            "kv_pool": kv,
            "radix_cache": rx,
            "scheduler": sc,
            "vision": vis,
        }

    def metrics_prometheus(self) -> str:
        m = self.metrics_dict()
        kv = m["kv_pool"]
        rx = m["radix_cache"]
        sc = m["scheduler"]
        vis = m["vision"]
        lines = [
            "# HELP flash_next_kv_vram_tokens_used Hot Tier-1 VRAM KV tokens used",
            "# TYPE flash_next_kv_vram_tokens_used gauge",
            f"flash_next_kv_vram_tokens_used {kv['vram_tokens_used']}",
            f"flash_next_kv_vram_tokens_cap {kv['vram_tokens_cap']}",
            f"flash_next_kv_ram_tokens_used {kv['ram_tokens_used']}",
            f"flash_next_kv_ram_tokens_cap {kv['ram_tokens_cap']}",
            f"flash_next_kv_vram_hit_rate {kv['vram_hit_rate']}",
            f"flash_next_kv_prefix_dedup_ratio {kv['prefix_dedup_ratio']}",
            f"flash_next_kv_promotions_total {kv['promotions']}",
            f"flash_next_kv_demotions_total {kv['demotions']}",
            f"flash_next_radix_prefix_hit_rate {rx['prefix_hit_rate']}",
            f"flash_next_radix_checkpoints_live {rx['checkpoints_live']}",
            f"flash_next_scheduler_active_channels {sc['active_channels']}",
            f"flash_next_scheduler_active_decode_seqs {sc['active_decode_seqs']}",
            f"flash_next_scheduler_active_prefill_seqs {sc['active_prefill_seqs']}",
            f"flash_next_scheduler_drafter_acceptance_rate {sc['drafter_acceptance_rate']}",
            f"flash_next_scheduler_decode_tokens_per_second {sc['decode_tokens_per_second']}",
            f"flash_next_scheduler_prompt_tokens_per_second {sc['prompt_tokens_per_second']}",
            f"flash_next_vision_loaded {1 if vis.get('loaded') else 0}",
            f"flash_next_vision_borrowed_vram_bytes {vis.get('borrowed_vram_bytes', 0)}",
        ]
        return "\n".join(lines) + "\n"

    def run_generation(
        self,
        prompt_tokens: Sequence[int],
        sampling: SamplingParams,
        *,
        channel_id: str = "default",
        multimodal_embeds: Optional[Any] = None,
        mrope_positions: Optional[Any] = None,
        is_tool_result: bool = False,
        cancel_check: Optional[Any] = None,
    ) -> Iterator[TokenEvent]:
        with self._lock:
            self._active_requests += 1
        handle = self.scheduler.submit(
            prompt_tokens,
            sampling,
            channel_id=channel_id,
            eos_token_ids=getattr(self.tokenizer, "eos_token_ids", {getattr(self.tokenizer, "eos_token_id", 248046)}),
            multimodal_embeds=multimodal_embeds,
            mrope_positions=mrope_positions,
            is_tool_result=is_tool_result,
        )
        try:
            for ev in handle.stream_events():
                if cancel_check is not None and cancel_check():
                    handle.cancel()
                    break
                yield ev
                if ev.kind in ("done", "error"):
                    break
        except Exception:
            handle.cancel()
            raise
        finally:
            with self._lock:
                self._active_requests -= 1


# ----------------------------------------------------------------------
# HTTP Request Handler & Threading Server
# ----------------------------------------------------------------------
class _FlashNextHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server: "FlashNextHTTPServer"

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.verbose:
            super().log_message(format, *args)

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _send_text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _start_sse(self) -> None:
        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.flush()

    def _write_sse_openai(self, payload: Union[Dict[str, Any], str]) -> None:
        data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _write_sse_anthropic(self, event_name: str, payload: Dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False)
        self.wfile.write(f"event: {event_name}\ndata: {data}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            return obj
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
            return None

    def _clean_path(self) -> Tuple[str, Dict[str, List[str]]]:
        split = urllib.parse.urlsplit(self.path)
        p = split.path.rstrip("/") or "/"
        # Claude Code / Anthropic SDK base_url ".../v1" alias -> /v1/v1/messages
        if p.startswith("/v1/v1/"):
            p = p[3:]
        return p, urllib.parse.parse_qs(split.query)

    # -- HTTP verbs -----------------------------------------------------
    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_HEAD(self) -> None:
        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:
        path, query = self._clean_path()
        eng = self.server.engine
        if path in ("/", "/health"):
            h = eng.health()
            alive = h.get("scheduler", {}).get("worker_alive", True)
            self._send_json(200 if alive else 503, h)
            return
        if path in ("/v1/models", "/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": eng.model_id,
                            "object": "model",
                            "created": eng.created_at,
                            "owned_by": "flash-next-tinygrad",
                            "meta": {
                                "n_ctx": eng.cfg.kv.max_context,
                                "n_ctx_train": eng.cfg.model.train_context,
                                "modalities": ["text", "image"] if eng.cfg.vision_enabled else ["text"],
                            },
                        }
                    ],
                },
            )
            return
        if path == "/metrics":
            fmt = (query.get("format") or [""])[0].lower()
            accept = self.headers.get("Accept", "")
            if fmt == "prometheus" or ("text/plain" in accept and "application/json" not in accept):
                self._send_text(200, eng.metrics_prometheus(), "text/plain; version=0.0.4; charset=utf-8")
            else:
                self._send_json(200, eng.metrics_dict())
            return
        self._send_json(404, {"error": {"message": f"Unknown path {path}", "type": "not_found"}})

    def do_POST(self) -> None:
        path, _ = self._clean_path()
        req = self._read_json_body()
        if req is None:
            return
        try:
            if path == "/v1/chat/completions":
                self._handle_openai_chat(req)
                return
            if path == "/v1/messages":
                self._handle_anthropic_messages(req)
                return
            self._send_json(404, {"error": {"message": f"Unknown endpoint {path}", "type": "not_found"}})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            print(f"[flash-next-http] ERROR handling POST {path}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            try:
                self._send_json(500, {"error": {"message": f"{type(exc).__name__}: {exc}", "type": "server_error"}})
            except Exception:
                pass

    # -- OpenAI /v1/chat/completions -----------------------------------
    def _sampling_from_req(self, req: Dict[str, Any], default_max_tokens: int = 4096) -> SamplingParams:
        stop_raw = req.get("stop") or req.get("stop_sequences") or ()
        if isinstance(stop_raw, str):
            stops: Tuple[str, ...] = (stop_raw,)
        elif isinstance(stop_raw, list):
            stops = tuple(str(s) for s in stop_raw)
        else:
            stops = ()
        def _f(key: str, default: float) -> float:
            v = req.get(key)
            return float(default if v is None else v)

        def _i(key: str, default: int) -> int:
            v = req.get(key)
            return int(default if v is None else v)

        raw_max = req.get("max_completion_tokens")
        if raw_max is None:
            raw_max = req.get("max_tokens")
        max_toks = default_max_tokens if raw_max is None else int(raw_max)
        forced_temp = os.environ.get("FLASH_NEXT_FORCE_TEMPERATURE")
        if forced_temp is not None and forced_temp.strip() != "":
            return SamplingParams(
                temperature=float(forced_temp),
                top_p=0.95,
                top_k=20,
                min_p=0.0,
                presence_penalty=0.0,
                repetition_penalty=1.0,
                max_tokens=max(1, max_toks),
                stop=stops,
                seed=int(req["seed"]) if req.get("seed") is not None else None,
            )
        return SamplingParams(
            temperature=_f("temperature", 0.6),
            top_p=_f("top_p", 0.95),
            top_k=_i("top_k", 20),
            min_p=_f("min_p", 0.0),
            presence_penalty=_f("presence_penalty", 0.0),
            repetition_penalty=_f("repetition_penalty", 1.0),
            max_tokens=max(1, max_toks),
            stop=stops,
            seed=int(req["seed"]) if req.get("seed") is not None else None,
        )

    def _handle_openai_chat(self, req: Dict[str, Any]) -> None:
        eng = self.server.engine
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}})
            return

        model = str(req.get("model") or eng.model_id)
        tools = req.get("tools") if isinstance(req.get("tools"), list) else None
        stream = bool(req.get("stream", False))
        enable_thinking, effort = resolve_thinking_flags(req)
        sampling = self._sampling_from_req(req)
        channel_id = str(req.get("channel_id") or req.get("user") or "default")
        is_tool_res = bool(messages and messages[-1].get("role") == "tool")

        client_ip = str(self.client_address[0]) if getattr(self, "client_address", None) else "unknown"
        max_per_ip = int(os.environ.get("FLASH_NEXT_MAX_CONCURRENT_PER_IP", "8"))
        ip_lock = getattr(self.server, "_ip_inflight_lock", None)
        if ip_lock is None:
            ip_lock = threading.Lock()
            self.server._ip_inflight_lock = ip_lock
            self.server._ip_inflight = {}
        with ip_lock:
            cur_ip = int(self.server._ip_inflight.get(client_ip, 0))
            if max_per_ip > 0 and cur_ip >= max_per_ip:
                self._send_json(429, {"error": {"message": f"Too many concurrent requests from {client_ip} (limit={max_per_ip})", "type": "rate_limit_error"}})
                return
            self.server._ip_inflight[client_ip] = cur_ip + 1
        try:
            self._handle_openai_chat_inner(req, eng, model, messages, tools, stream, enable_thinking, effort, sampling, channel_id, is_tool_res)
        finally:
            with ip_lock:
                rem = int(self.server._ip_inflight.get(client_ip, 1)) - 1
                if rem <= 0:
                    self.server._ip_inflight.pop(client_ip, None)
                else:
                    self.server._ip_inflight[client_ip] = rem

    def _handle_openai_chat_inner(
        self, req, eng, model, messages, tools, stream, enable_thinking, effort, sampling, channel_id, is_tool_res
    ) -> None:
        prompt_tokens, mm_embeds, mrope_pos = eng.prepare_prompt(
            messages,
            tools=tools,
            enable_thinking=enable_thinking,
            reasoning_effort=effort,
        )
        max_ctx = int(getattr(getattr(eng, "scheduler", None), "kv_pool", None).kv_cfg.max_context) if hasattr(getattr(eng, "scheduler", None), "kv_pool") else 524288
        if len(prompt_tokens) >= max_ctx:
            self._send_json(400, {"error": {"message": f"Prompt length ({len(prompt_tokens)}) exceeds max context ({max_ctx})", "type": "invalid_request_error"}})
            return
        if len(prompt_tokens) + sampling.max_tokens > max_ctx:
            orig_mt = sampling.max_tokens
            sampling = SamplingParams(
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                top_k=sampling.top_k,
                min_p=sampling.min_p,
                presence_penalty=sampling.presence_penalty,
                repetition_penalty=sampling.repetition_penalty,
                max_tokens=max(1, max_ctx - len(prompt_tokens)),
                stop=sampling.stop,
                seed=sampling.seed,
            )
            print(f"[req] clamped max_tokens {orig_mt} -> {sampling.max_tokens} for prompt={len(prompt_tokens)}t (max_ctx={max_ctx})", file=sys.stderr, flush=True)

        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        req_t0 = time.perf_counter()
        first_tok_t: Optional[float] = None
        print(
            f"[req] START id={cid} path=/v1/chat/completions stream={stream} "
            f"prompt={len(prompt_tokens)}t msgs={len(messages)} tools={len(tools) if tools else 0} "
            f"imgs={len(mm_embeds) if mm_embeds else 0} max_toks={sampling.max_tokens} temp={sampling.temperature}",
            file=sys.stderr, flush=True,
        )
        parser = ReasoningAndToolStreamParser(
            thinking_enabled=enable_thinking,
            prompt_opened_think=enable_thinking,
            tool_id_prefix="call_",
        )

        if not stream:
            reasoning_parts: List[str] = []
            content_parts: List[str] = []
            tool_calls: List[ParsedToolCall] = []
            done_ev: Optional[TokenEvent] = None

            tdec = _TokenStreamDecoder(eng.tokenizer)
            for ev in eng.run_generation(
                prompt_tokens,
                sampling,
                channel_id=channel_id,
                multimodal_embeds=mm_embeds,
                mrope_positions=mrope_pos,
                is_tool_result=is_tool_res,
            ):
                if ev.kind == "token" and ev.token_id is not None:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    piece = tdec.push(ev.token_id)
                    if piece:
                        for pe in parser.feed(piece):
                            if pe.kind == "reasoning":
                                reasoning_parts.append(pe.text)
                            elif pe.kind == "content":
                                content_parts.append(pe.text)
                            elif pe.kind == "tool_call" and pe.tool_call is not None:
                                tool_calls.append(pe.tool_call)
                elif ev.kind in ("done", "error"):
                    done_ev = ev
                    break

            tail_piece = tdec.flush()
            if tail_piece:
                for pe in parser.feed(tail_piece):
                    if pe.kind == "reasoning":
                        reasoning_parts.append(pe.text)
                    elif pe.kind == "content":
                        content_parts.append(pe.text)
                    elif pe.kind == "tool_call" and pe.tool_call is not None:
                        tool_calls.append(pe.tool_call)
            for pe in parser.flush():
                if pe.kind == "reasoning":
                    reasoning_parts.append(pe.text)
                elif pe.kind == "content":
                    content_parts.append(pe.text)
                elif pe.kind == "tool_call" and pe.tool_call is not None:
                    tool_calls.append(pe.tool_call)

            if done_ev is not None and done_ev.kind == "error":
                dt_ms = (time.perf_counter() - req_t0) * 1000.0
                print(f"[req] ERROR id={cid} dt={dt_ms:.0f}ms err={done_ev.error}", file=sys.stderr, flush=True)
                self._send_json(500, {"error": {"message": done_ev.error or "Backend inference error", "type": "server_error"}})
                return
            done_ev = done_ev or TokenEvent(kind="done", finish_reason="stop", prompt_tokens=len(prompt_tokens))
            raw_finish = done_ev.finish_reason or "stop"
            finish_reason = "tool_calls" if (tool_calls and raw_finish == "stop") else (
                "stop" if raw_finish == "cancel" else raw_finish
            )
            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": "".join(content_parts) if (content_parts or not tool_calls) else None,
            }
            if reasoning_parts:
                msg["reasoning_content"] = "".join(reasoning_parts)
            if tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in tool_calls
                ]
            resp = {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": done_ev.prompt_tokens,
                    "completion_tokens": done_ev.completion_tokens,
                    "total_tokens": done_ev.prompt_tokens + done_ev.completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": done_ev.cached_tokens},
                },
                "timings": build_timings(done_ev),
            }
            dt_ms = (time.perf_counter() - req_t0) * 1000.0
            ttft_ms = ((first_tok_t - req_t0) * 1000.0) if first_tok_t is not None else dt_ms
            print(
                f"[req] DONE id={cid} stream=False prompt={done_ev.prompt_tokens}t cached={done_ev.cached_tokens}t "
                f"out={done_ev.completion_tokens}t ttft={ttft_ms:.0f}ms total={dt_ms:.0f}ms finish={finish_reason}",
                file=sys.stderr, flush=True,
            )
            self._send_json(200, resp)
            return

        # Streaming SSE OpenAI response (start SSE lazily so prefill errors return HTTP 500 JSON)
        sse_started = False
        opened = False
        tool_idx = 0

        def _chunk(delta: Dict[str, Any], finish: Optional[str] = None) -> Dict[str, Any]:
            return {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        def _ensure_opened() -> None:
            nonlocal opened, sse_started
            if not sse_started:
                self._start_sse()
                sse_started = True
            if not opened:
                opened = True
                self._write_sse_openai(_chunk({"role": "assistant", "content": ""}))

        def _emit_parsed(pe: StreamEvent) -> None:
            nonlocal tool_idx
            if pe.kind == "reasoning" and pe.text:
                _ensure_opened()
                self._write_sse_openai(_chunk({"reasoning_content": pe.text}))
            elif pe.kind == "content" and pe.text:
                _ensure_opened()
                self._write_sse_openai(_chunk({"content": pe.text}))
            elif pe.kind == "tool_call" and pe.tool_call is not None:
                _ensure_opened()
                tc = pe.tool_call
                self._write_sse_openai(
                    _chunk({
                        "tool_calls": [{
                            "index": tool_idx,
                            "id": tc.call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }]
                    })
                )
                tool_idx += 1

        done_ev: Optional[TokenEvent] = None
        tdec = _TokenStreamDecoder(eng.tokenizer)
        for ev in eng.run_generation(
            prompt_tokens,
            sampling,
            channel_id=channel_id,
            multimodal_embeds=mm_embeds,
            mrope_positions=mrope_pos,
            is_tool_result=is_tool_res,
        ):
            if ev.kind == "token" and ev.token_id is not None:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                piece = tdec.push(ev.token_id)
                if piece:
                    for pe in parser.feed(piece):
                        _emit_parsed(pe)
            elif ev.kind in ("done", "error"):
                done_ev = ev
                break

        tail_piece = tdec.flush()
        if tail_piece:
            for pe in parser.feed(tail_piece):
                _emit_parsed(pe)
        for pe in parser.flush():
            _emit_parsed(pe)

        if done_ev is not None and done_ev.kind == "error":
            dt_ms = (time.perf_counter() - req_t0) * 1000.0
            print(f"[req] ERROR id={cid} stream=True dt={dt_ms:.0f}ms err={done_ev.error}", file=sys.stderr, flush=True)
            if not sse_started:
                self._send_json(500, {"error": {"message": done_ev.error or "Backend inference error", "type": "server_error"}})
                return
            self._write_sse_openai({"error": {"message": done_ev.error or "Backend inference error", "type": "server_error"}})
            self._write_sse_openai("[DONE]")
            return
        _ensure_opened()
        done_ev = done_ev or TokenEvent(kind="done", finish_reason="stop", prompt_tokens=len(prompt_tokens))
        raw_finish = done_ev.finish_reason or "stop"
        finish_reason = "tool_calls" if (tool_idx > 0 and raw_finish == "stop") else (
            "stop" if raw_finish == "cancel" else raw_finish
        )
        final_chunk = _chunk({}, finish=finish_reason)
        final_chunk["usage"] = {
            "prompt_tokens": done_ev.prompt_tokens,
            "completion_tokens": done_ev.completion_tokens,
            "total_tokens": done_ev.prompt_tokens + done_ev.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": done_ev.cached_tokens},
        }
        final_chunk["timings"] = build_timings(done_ev)
        self._write_sse_openai(final_chunk)
        self._write_sse_openai("[DONE]")
        dt_ms = (time.perf_counter() - req_t0) * 1000.0
        ttft_ms = ((first_tok_t - req_t0) * 1000.0) if first_tok_t is not None else dt_ms
        print(
            f"[req] DONE id={cid} stream=True prompt={done_ev.prompt_tokens}t cached={done_ev.cached_tokens}t "
            f"out={done_ev.completion_tokens}t ttft={ttft_ms:.0f}ms total={dt_ms:.0f}ms finish={finish_reason}",
            file=sys.stderr, flush=True,
        )

    # -- Anthropic /v1/messages -----------------------------------------
    def _handle_anthropic_messages(self, req: Dict[str, Any]) -> None:
        eng = self.server.engine
        if not isinstance(req.get("messages"), list) or not req["messages"]:
            self._send_json(
                400,
                {"type": "error", "error": {"type": "invalid_request_error", "message": "`messages` must be a non-empty list"}},
            )
            return

        model = str(req.get("model") or eng.model_id)
        messages, tools = anthropic_to_openai_messages(req)
        stream = bool(req.get("stream", False))
        enable_thinking, effort = resolve_thinking_flags(req)
        sampling = self._sampling_from_req(req, default_max_tokens=4096)
        channel_id = str(req.get("metadata", {}).get("user_id") if isinstance(req.get("metadata"), dict) else "default")
        is_tool_res = bool(messages and messages[-1].get("role") == "tool")

        prompt_tokens, mm_embeds, mrope_pos = eng.prepare_prompt(
            messages,
            tools=tools or None,
            enable_thinking=enable_thinking,
            reasoning_effort=effort,
        )

        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        parser = ReasoningAndToolStreamParser(
            thinking_enabled=enable_thinking,
            prompt_opened_think=enable_thinking,
            tool_id_prefix="toolu_",
        )

        def _anthropic_usage(done: TokenEvent) -> Dict[str, int]:
            whole = max(len(prompt_tokens), int(done.prompt_tokens))
            reused = max(0, min(int(done.cached_tokens), max(0, whole - 1)))
            read_now = max(0, whole - reused)
            # Match Strata #1013 convention: input_tokens >= 1 when non-empty so Claude Code counts accurately
            input_toks = 1 if whole > 0 else 0
            cache_create = max(0, read_now - input_toks)
            return {
                "input_tokens": input_toks,
                "cache_creation_input_tokens": cache_create,
                "cache_read_input_tokens": reused,
                "output_tokens": int(done.completion_tokens),
            }

        def _anthropic_stop(raw_finish: str, used_tool: bool) -> str:
            if used_tool and raw_finish == "stop":
                return "tool_use"
            return {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}.get(raw_finish, "end_turn")

        if not stream:
            reasoning_parts: List[str] = []
            content_parts: List[str] = []
            tool_calls: List[ParsedToolCall] = []
            done_ev: Optional[TokenEvent] = None

            tdec = _TokenStreamDecoder(eng.tokenizer)
            for ev in eng.run_generation(
                prompt_tokens,
                sampling,
                channel_id=channel_id,
                multimodal_embeds=mm_embeds,
                mrope_positions=mrope_pos,
                is_tool_result=is_tool_res,
            ):
                if ev.kind == "token" and ev.token_id is not None:
                    piece = tdec.push(ev.token_id)
                    if piece:
                        for pe in parser.feed(piece):
                            if pe.kind == "reasoning":
                                reasoning_parts.append(pe.text)
                            elif pe.kind == "content":
                                content_parts.append(pe.text)
                            elif pe.kind == "tool_call" and pe.tool_call is not None:
                                tool_calls.append(pe.tool_call)
                elif ev.kind in ("done", "error"):
                    done_ev = ev
                    break

            tail_piece = tdec.flush()
            if tail_piece:
                for pe in parser.feed(tail_piece):
                    if pe.kind == "reasoning":
                        reasoning_parts.append(pe.text)
                    elif pe.kind == "content":
                        content_parts.append(pe.text)
                    elif pe.kind == "tool_call" and pe.tool_call is not None:
                        tool_calls.append(pe.tool_call)
            for pe in parser.flush():
                if pe.kind == "reasoning":
                    reasoning_parts.append(pe.text)
                elif pe.kind == "content":
                    content_parts.append(pe.text)
                elif pe.kind == "tool_call" and pe.tool_call is not None:
                    tool_calls.append(pe.tool_call)

            done_ev = done_ev or TokenEvent(kind="done", finish_reason="stop", prompt_tokens=len(prompt_tokens))
            blocks: List[Dict[str, Any]] = []
            if reasoning_parts:
                blocks.append({"type": "thinking", "thinking": "".join(reasoning_parts), "signature": ""})
            if content_parts or (not reasoning_parts and not tool_calls):
                blocks.append({"type": "text", "text": "".join(content_parts)})
            for tc in tool_calls:
                blocks.append({"type": "tool_use", "id": tc.call_id, "name": tc.name, "input": tc.arguments})

            resp = {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": blocks,
                "stop_reason": _anthropic_stop(done_ev.finish_reason or "stop", bool(tool_calls)),
                "stop_sequence": None,
                "usage": _anthropic_usage(done_ev),
            }
            self._send_json(200, resp)
            return

        # Streaming SSE Anthropic response
        self._start_sse()
        self._write_sse_anthropic(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": len(prompt_tokens),
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 0,
                    },
                },
            },
        )

        block_index = -1
        open_kind: Optional[str] = None
        used_tool = False

        def _close_open() -> None:
            nonlocal open_kind
            if open_kind is not None:
                self._write_sse_anthropic("content_block_stop", {"type": "content_block_stop", "index": block_index})
                open_kind = None

        def _emit_anth(pe: StreamEvent) -> None:
            nonlocal block_index, open_kind, used_tool
            if pe.kind == "reasoning" and pe.text:
                if open_kind != "thinking":
                    _close_open()
                    block_index += 1
                    open_kind = "thinking"
                    self._write_sse_anthropic(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                        },
                    )
                self._write_sse_anthropic(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "thinking_delta", "thinking": pe.text},
                    },
                )
            elif pe.kind == "content" and pe.text:
                if open_kind != "text":
                    _close_open()
                    block_index += 1
                    open_kind = "text"
                    self._write_sse_anthropic(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_index,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                self._write_sse_anthropic(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "text_delta", "text": pe.text},
                    },
                )
            elif pe.kind == "tool_call" and pe.tool_call is not None:
                _close_open()
                used_tool = True
                block_index += 1
                open_kind = "tool_use"
                tc = pe.tool_call
                self._write_sse_anthropic(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_index,
                        "content_block": {"type": "tool_use", "id": tc.call_id, "name": tc.name, "input": {}},
                    },
                )
                self._write_sse_anthropic(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    },
                )
                _close_open()

        done_ev: Optional[TokenEvent] = None
        tdec = _TokenStreamDecoder(eng.tokenizer)
        for ev in eng.run_generation(
            prompt_tokens,
            sampling,
            channel_id=channel_id,
            multimodal_embeds=mm_embeds,
            mrope_positions=mrope_pos,
            is_tool_result=is_tool_res,
        ):
            if ev.kind == "token" and ev.token_id is not None:
                piece = tdec.push(ev.token_id)
                if piece:
                    for pe in parser.feed(piece):
                        _emit_anth(pe)
            elif ev.kind in ("done", "error"):
                done_ev = ev
                break

        tail_piece = tdec.flush()
        if tail_piece:
            for pe in parser.feed(tail_piece):
                _emit_anth(pe)
        for pe in parser.flush():
            _emit_anth(pe)
        _close_open()

        done_ev = done_ev or TokenEvent(kind="done", finish_reason="stop", prompt_tokens=len(prompt_tokens))
        stop_reason = _anthropic_stop(done_ev.finish_reason or "stop", used_tool)
        self._write_sse_anthropic(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": _anthropic_usage(done_ev),
            },
        )
        self._write_sse_anthropic("message_stop", {"type": "message_stop"})


class FlashNextHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: Tuple[str, int],
        engine: ServingEngine,
        *,
        verbose: bool = False,
    ) -> None:
        self.engine = engine
        self.verbose = verbose
        super().__init__(address, _FlashNextHandler)


# ----------------------------------------------------------------------
# Local API Router (`~/local-api-router/models.toml`) Snippet Generator
# ----------------------------------------------------------------------
def generate_router_toml_entry(
    model_id: str = "qwen3.8-flash-next-tinygrad",
    *,
    python_bin: str = "/home/mamajjou/turboqwen/tinygrad/.venv/bin/python",
    repo_dir: str = "/home/mamajjou/flash-next-tinygrad",
    tinygrad_dir: str = "/home/mamajjou/turboqwen/tinygrad",
    kv_codec: str = "k8v4",
    drafter: str = "hybrid_dflash2",
    serving_context: int = 524288,
    train_context: int = 262144,
) -> str:
    """Generate a drop-in `[models.<id>]` TOML snippet for `~/local-api-router/models.toml`."""
    return f'''[models."{model_id}"]
command = ["{python_bin}", "-u", "-m", "flash_next.cli", "serve"]
description = "Huihui Qwen3.8-Flash-Next-abliterated-v2 Gyro-M v2 TQ2_0 (Pure TinyGrad dual gfx1100 TP+EP, Unified 2-Tier {kv_codec} Paged KV + Radix GDN/PLE Checkpoints, {drafter} drafter, Elastic Vision)"
context_window = {train_context}
serving_context = {serving_context}
train_context = {train_context}
modalities = ["text", "image"]
append_llama_args = false
health_path = "/health"
thinking_off = "reasoning_effort"
startup_timeout = 600
stop_timeout = 60
args = [
  "--model-id", "{model_id}",
  "--kv-codec", "{kv_codec}",
  "--drafter", "{drafter}",
  "--host", "{{host}}",
  "--port", "{{port}}",
]

[models."{model_id}".env]
PYTHONPATH = "{repo_dir}:{tinygrad_dir}"
PYTHONUNBUFFERED = "1"
DEV = "KFD+AMD:LLVM"
HCQ2 = "1"
AMD_AQL = "1"
'''


def create_mock_server(
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    model_id: str = "qwen3.8-flash-next",
    response_text_fn: Optional[Any] = None,
    vision: Optional[ElasticVisionManager] = None,
    drafter: Optional[Any] = None,
) -> Tuple[FlashNextHTTPServer, ServingEngine, threading.Thread]:
    """Spin up a live localhost CPU-only FlashNextHTTPServer backed by MockBackendRunner."""
    tok = SimpleTextTokenizer()
    cfg = EngineConfig()
    kv_pool = PagedKVPool(cfg.model, cfg.kv, tp_size=2, vram_pages_override=256, ram_pages_override=512)
    radix = RadixPrefixCache(kv_pool, kv_cfg=cfg.kv, model_cfg=cfg.model)

    def _resp(seq_id: int, hist: List[int]) -> List[int]:
        if response_text_fn is not None:
            text = response_text_fn(seq_id, tok.decode(hist))
        else:
            text = "Thinking step.\n</think>\n\nHello from flash-next-tinygrad!"
        return tok.encode(text) + [SPECIAL_TOKENS["<|im_end|>"]]

    runner = MockBackendRunner(cfg.model, eos_token_id=SPECIAL_TOKENS["<|im_end|>"], response_fn=_resp)
    sched = ContinuousBatchScheduler(runner, kv_pool, radix, engine_cfg=cfg, drafter=drafter)
    sched.start()
    engine = ServingEngine(sched, tokenizer=tok, vision=vision, model_id=model_id, engine_cfg=cfg)
    httpd = FlashNextHTTPServer((host, port), engine)
    t = threading.Thread(target=httpd.serve_forever, name="flash-next-http", daemon=True)
    t.start()
    return httpd, engine, t


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="flash-next-tinygrad OpenAI + Anthropic HTTP/SSE Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7101)
    parser.add_argument("--model-id", default="qwen3.8-flash-next")
    parser.add_argument("--kv-codec", default="k8v4", choices=("k8v4", "t3tcq"))
    parser.add_argument("--drafter", default="hybrid_dflash2")
    parser.add_argument("--mock", action="store_true", help="Run CPU-only MockBackendRunner")
    parser.add_argument("--print-router-toml", action="store_true")
    args = parser.parse_args(argv)

    if args.print_router_toml:
        print(generate_router_toml_entry(args.model_id, kv_codec=args.kv_codec, drafter=args.drafter))
        return 0

    if not args.mock:
        raise RuntimeError(
            "Live GPU BackendRunner attaches in Wave 2; pass --mock for CPU-only serving tests."
        )
    httpd, engine, _ = create_mock_server(args.host, args.port, model_id=args.model_id)
    bound_host, bound_port = httpd.server_address
    print(f"ready: http://{bound_host}:{bound_port}/v1 (OpenAI + Anthropic + /health + /metrics)", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        engine.scheduler.stop()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
