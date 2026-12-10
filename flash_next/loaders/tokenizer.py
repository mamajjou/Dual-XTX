"""Zero-torch Qwen3.8-Flash-Next tokenizer, Jinja2 chat template renderer, streaming detokenizer, and think/tool parser.

Loads `/srv/storage/Strata-Gyro/packs/gyro-m-v2/tokenizer` (`vocab.json`, `merges.txt`, `tokenizer.json`,
`token_type.json`, `chat_template.jinja`) in pure Python + Jinja2 (no `torch` or Rust `tokenizers` required,
with optional HF `tokenizers` interop if a single-file HF tokenizer.json is passed and `tokenizers` is installed).
"""
from __future__ import annotations

import codecs
import json
import pathlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# GPT-2 Byte-Level BPE Tables
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_ENCODER: Dict[int, str] = _bytes_to_unicode()
_BYTE_DECODER: Dict[str, int] = {v: k for k, v in _BYTE_ENCODER.items()}


# ---------------------------------------------------------------------------
# Exact LLAMA_VOCAB_PRE_TYPE_QWEN35 Unicode Pre-Tokenizer (Pure Python)
# Pattern:
#   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
#   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
#   | \p{N}
#   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
#   | \s*[\r\n]+
#   | \s+(?!\S)
#   | \s+
# ---------------------------------------------------------------------------
_CONTRACTIONS_2 = {"'s", "'t", "'m", "'d"}
_CONTRACTIONS_3 = {"'re", "'ve", "'ll"}


def _char_class(ch: str) -> int:
    """Bitmask: 1=L, 2=M, 4=N, 8=ws, 16=rn."""
    if ch == "\r" or ch == "\n":
        return 24  # ws | rn
    o = ord(ch)
    if o < 128:
        if (65 <= o <= 90) or (97 <= o <= 122):
            return 1  # L
        if 48 <= o <= 57:
            return 4  # N
        if ch in (" ", "\t", "\v", "\f"):
            return 8  # ws
        return 0
    cat0 = unicodedata.category(ch)[0]
    if cat0 == "L":
        return 1
    if cat0 == "M":
        return 2
    if cat0 == "N":
        return 4
    if ch.isspace():
        return 8
    return 0


def pretokenize_qwen35(text: str) -> List[str]:
    """Exact pure-Python implementation of `LLAMA_VOCAB_PRE_TYPE_QWEN35` pre-tokenization."""
    n = len(text)
    if n == 0:
        return []
    cls = [_char_class(ch) for ch in text]
    out: List[str] = []
    i = 0
    while i < n:
        ch = text[i]
        c = cls[i]

        # 1. English contractions: '(s|t|re|ve|m|ll|d) case-insensitive
        if ch == "'":
            if i + 3 <= n and text[i:i + 3].lower() in _CONTRACTIONS_3:
                out.append(text[i:i + 3])
                i += 3
                continue
            if i + 2 <= n and text[i:i + 2].lower() in _CONTRACTIONS_2:
                out.append(text[i:i + 2])
                i += 2
                continue

        # 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if c & 3:  # L or M
            j = i + 1
            while j < n and (cls[j] & 3):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if (c & 21) == 0 and (i + 1 < n) and (cls[i + 1] & 3):
            # not \r, \n, L, N (note M is already handled above), followed by L/M
            j = i + 2
            while j < n and (cls[j] & 3):
                j += 1
            out.append(text[i:j])
            i = j
            continue

        # 3. \p{N} (single digit/number)
        if c & 4:
            out.append(ch)
            i += 1
            continue

        # 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (c & 15) == 0 or (ch == " " and i + 1 < n and (cls[i + 1] & 15) == 0):
            j = i + (1 if ch == " " else 0)
            while j < n and (cls[j] & 15) == 0:
                j += 1
            while j < n and (cls[j] & 16):
                j += 1
            out.append(text[i:j])
            i = j
            continue

        # 5/6/7. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c & 8:
            j = i
            last_rn = -1
            while j < n and (cls[j] & 8):
                if cls[j] & 16:
                    last_rn = j
                j += 1
            if last_rn >= i:
                # \s*[\r\n]+ consumes up through the last \r or \n in the whitespace run
                out.append(text[i:last_rn + 1])
                i = last_rn + 1
            elif j < n and (j - i) > 1:
                # \s+(?!\S): whitespace followed by non-whitespace leaves the last space for next token
                out.append(text[i:j - 1])
                i = j - 1
            else:
                out.append(text[i:j])
                i = j
            continue

        # Fallback single char (unreachable under full partition)
        out.append(ch)
        i += 1

    return out


# ---------------------------------------------------------------------------
# Tool-Call & Thinking Parsers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolCall:
    """Structured tool call parsed from Qwen3.8 XML or JSON `<tool_call>` block."""
    name: str
    arguments: Dict[str, Any]
    raw: str = ""


@dataclass
class ParsedAssistantOutput:
    """Parsed assistant turn separating `<think>` reasoning, visible content, and `<tool_call>`s."""
    thinking: str = ""
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class StreamEvent:
    """Incremental event emitted by `StreamingResponseParser`."""
    kind: Literal["thinking", "content", "tool_call"]
    text: str = ""
    tool_call: Optional[ToolCall] = None


_XML_FUNC_RE = re.compile(r"<function=([^\s>]+)>\s*(.*?)\s*</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^\s>]+)>(.*?)</parameter>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _strip_single_edge_newlines(val: str) -> str:
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    return val


def _coerce_param_value(raw_val: str, schema_type: Optional[str] = None) -> Any:
    val = _strip_single_edge_newlines(raw_val)
    if schema_type == "string":
        return val
    stripped = val.strip()
    if schema_type in ("integer", "number", "boolean", "array", "object") or (
        schema_type is None and stripped in ("true", "false", "null")
    ):
        try:
            return json.loads(stripped)
        except Exception:
            return val
    if schema_type is None and stripped:
        # Try JSON decoding for numbers, arrays, objects; keep plain strings intact
        if stripped[0] in ("{", "[", "-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (int, float, dict, list, bool)):
                    return parsed
            except Exception:
                pass
    return val


def parse_tool_call_block(
    body: str,
    tool_schemas: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Optional[ToolCall]:
    """Parse the inside of a single `<tool_call>...</tool_call>` block (XML or JSON)."""
    inner = body.strip()
    if not inner:
        return None

    # 1. Qwen3.8 XML format: <function=name><parameter=k>v</parameter>...</function>
    m_fn = _XML_FUNC_RE.search(inner)
    if m_fn:
        fn_name = m_fn.group(1).strip()
        if tool_schemas and fn_name not in tool_schemas:
            return None
        fn_body = m_fn.group(2)
        props: Mapping[str, Any] = {}
        if tool_schemas and fn_name in tool_schemas:
            schema = tool_schemas[fn_name]
            params_obj = schema.get("parameters", schema)
            if isinstance(params_obj, Mapping):
                props = params_obj.get("properties", {}) or {}
        args: Dict[str, Any] = {}
        for m_p in _XML_PARAM_RE.finditer(fn_body):
            pname = m_p.group(1).strip()
            pval_raw = m_p.group(2)
            ptype = None
            if pname in props and isinstance(props[pname], Mapping):
                ptype = props[pname].get("type")
            args[pname] = _coerce_param_value(pval_raw, ptype)
        return ToolCall(name=fn_name, arguments=args, raw=inner)

    # 2. JSON fallback: optional markdown fence + {"name": "...", "arguments"|"parameters": {...}}
    json_str = inner
    if json_str.startswith("```") and json_str.endswith("```"):
        lines = json_str.splitlines()
        if len(lines) >= 2:
            json_str = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(json_str)
        if isinstance(obj, dict) and "name" in obj:
            fn_name = str(obj["name"])
            if tool_schemas and fn_name not in tool_schemas:
                return None
            if "arguments" in obj:
                args_val = obj["arguments"]
            elif "parameters" in obj:
                args_val = obj["parameters"]
            else:
                args_val = {}
            if isinstance(args_val, str):
                try:
                    args_val = json.loads(args_val)
                except Exception:
                    args_val = {"raw": args_val}
            if not isinstance(args_val, dict):
                args_val = {"value": args_val}
            return ToolCall(name=fn_name, arguments=args_val, raw=inner)
    except Exception:
        pass
    return None


def _normalize_tool_schemas(tools: Optional[Sequence[Mapping[str, Any]]]) -> Dict[str, Mapping[str, Any]]:
    out: Dict[str, Mapping[str, Any]] = {}
    if not tools:
        return out
    for t in tools:
        if not isinstance(t, Mapping):
            continue
        fn = t.get("function", t)
        if isinstance(fn, Mapping) and "name" in fn:
            out[str(fn["name"])] = fn
    return out


def parse_assistant_output(
    text: str,
    in_thinking: bool = False,
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
) -> ParsedAssistantOutput:
    """Parse a complete assistant generation into `(thinking, content, tool_calls)`.

    Supports:
    - `in_thinking=True` (when the chat template's generation prompt already emitted `<think>\\n`)
    - Explicit `<think>...</think>` blocks inside `text`
    - Multiple Qwen3.8 XML or JSON `<tool_call>...</tool_call>` blocks
    """
    schemas = _normalize_tool_schemas(tools)
    thinking_parts: List[str] = []
    rest = text

    if in_thinking:
        end_idx = rest.find("</think>")
        if end_idx != -1:
            thinking_parts.append(rest[:end_idx])
            rest = rest[end_idx + len("</think>"):]
        else:
            return ParsedAssistantOutput(thinking=rest.strip(), content="", tool_calls=[])
    else:
        while True:
            s_idx = rest.find("<think>")
            if s_idx == -1:
                break
            e_idx = rest.find("</think>", s_idx + len("<think>"))
            if e_idx == -1:
                thinking_parts.append(rest[s_idx + len("<think>"):])
                rest = rest[:s_idx]
                break
            thinking_parts.append(rest[s_idx + len("<think>"):e_idx])
            rest = rest[:s_idx] + rest[e_idx + len("</think>"):]

    # Extract <tool_call>...</tool_call> blocks
    tool_calls: List[ToolCall] = []
    content_pieces: List[str] = []
    last = 0
    for m in _TOOL_CALL_RE.finditer(rest):
        content_pieces.append(rest[last:m.start()])
        tc = parse_tool_call_block(m.group(1), tool_schemas=schemas)
        if tc is not None:
            tool_calls.append(tc)
        else:
            content_pieces.append(m.group(0))
        last = m.end()
    content_pieces.append(rest[last:])

    thinking = "\n".join(p.strip() for p in thinking_parts if p.strip())
    content = "".join(content_pieces).strip()
    return ParsedAssistantOutput(thinking=thinking, content=content, tool_calls=tool_calls)


class StreamingResponseParser:
    """Incremental `<think>` + `<tool_call>` streaming parser emitting `StreamEvent`s as chunks arrive."""

    _TAG_END_THINK = "</think>"
    _TAG_START_THINK = "<think>"
    _TAG_START_TOOL = "<tool_call>"
    _TAG_END_TOOL = "</tool_call>"

    def __init__(
        self,
        in_thinking: bool = False,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
    ):
        self._state: Literal["thinking", "content", "tool_call"] = "thinking" if in_thinking else "content"
        self._schemas = _normalize_tool_schemas(tools)
        self._buf = ""
        self._tool_buf = ""
        self._strip_leading_ws = False

    def feed(self, chunk: str) -> List[StreamEvent]:
        if not chunk:
            return []
        self._buf += chunk
        events: List[StreamEvent] = []

        while self._buf:
            if self._state == "thinking":
                idx = self._buf.find(self._TAG_END_THINK)
                if idx != -1:
                    emit = self._buf[:idx]
                    if emit:
                        events.append(StreamEvent("thinking", text=emit))
                    self._buf = self._buf[idx + len(self._TAG_END_THINK):]
                    self._state = "content"
                    self._strip_leading_ws = True
                    continue
                keep = self._partial_suffix_len(self._buf, (self._TAG_END_THINK,))
                emit = self._buf[:len(self._buf) - keep]
                if emit:
                    events.append(StreamEvent("thinking", text=emit))
                    self._buf = self._buf[len(emit):]
                break

            elif self._state == "content":
                if self._strip_leading_ws:
                    stripped = self._buf.lstrip("\r\n")
                    if not stripped:
                        self._buf = ""
                        break
                    self._buf = stripped
                    self._strip_leading_ws = False

                i_think = self._buf.find(self._TAG_START_THINK)
                i_tool = self._buf.find(self._TAG_START_TOOL)
                candidates = [(i, tag) for i, tag in ((i_think, "think"), (i_tool, "tool")) if i != -1]
                if candidates:
                    pos, which = min(candidates, key=lambda x: x[0])
                    emit = self._buf[:pos]
                    if emit:
                        events.append(StreamEvent("content", text=emit))
                    if which == "think":
                        self._buf = self._buf[pos + len(self._TAG_START_THINK):]
                        self._state = "thinking"
                    else:
                        self._buf = self._buf[pos + len(self._TAG_START_TOOL):]
                        self._tool_buf = ""
                        self._state = "tool_call"
                    continue

                keep = self._partial_suffix_len(self._buf, (self._TAG_START_THINK, self._TAG_START_TOOL))
                emit = self._buf[:len(self._buf) - keep]
                if emit:
                    events.append(StreamEvent("content", text=emit))
                    self._buf = self._buf[len(emit):]
                break

            else:  # tool_call
                idx = self._buf.find(self._TAG_END_TOOL)
                if idx != -1:
                    self._tool_buf += self._buf[:idx]
                    self._buf = self._buf[idx + len(self._TAG_END_TOOL):]
                    tc = parse_tool_call_block(self._tool_buf, tool_schemas=self._schemas)
                    if tc is not None:
                        events.append(StreamEvent("tool_call", tool_call=tc))
                    else:
                        events.append(StreamEvent("content", text=f"<tool_call>{self._tool_buf}</tool_call>"))
                    self._tool_buf = ""
                    self._state = "content"
                    self._strip_leading_ws = True
                    continue
                keep = self._partial_suffix_len(self._buf, (self._TAG_END_TOOL,))
                self._tool_buf += self._buf[:len(self._buf) - keep]
                self._buf = self._buf[len(self._buf) - keep:]
                break

        return events

    def finish(self) -> List[StreamEvent]:
        events: List[StreamEvent] = []
        if self._state == "tool_call":
            rem = self._tool_buf + self._buf
            if rem:
                events.append(StreamEvent("content", text=f"<tool_call>{rem}"))
            self._tool_buf = ""
            self._buf = ""
        elif self._buf:
            events.append(StreamEvent(self._state, text=self._buf))
            self._buf = ""
        return events

    @staticmethod
    def _partial_suffix_len(s: str, tags: Tuple[str, ...]) -> int:
        best = 0
        for tag in tags:
            max_k = min(len(s), len(tag) - 1)
            for k in range(max_k, best, -1):
                if s.endswith(tag[:k]):
                    best = k
                    break
        return best


# ---------------------------------------------------------------------------
# Streaming Detokenizer (Safe Multi-Byte UTF-8 Incremental Decoding)
# ---------------------------------------------------------------------------
class StreamingDetokenizer:
    """Token-by-token streaming detokenizer that never splits multi-byte UTF-8 characters."""

    def __init__(self, tokenizer: "QwenTokenizer", skip_special_tokens: bool = False):
        self._tok = tokenizer
        self._skip_special = skip_special_tokens
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id: int) -> str:
        raw = self._tok.token_to_bytes(token_id, skip_special_tokens=self._skip_special)
        if not raw:
            return ""
        return self._decoder.decode(raw, final=False)

    def push_many(self, token_ids: Sequence[int]) -> str:
        buf = bytearray()
        for tid in token_ids:
            buf.extend(self._tok.token_to_bytes(int(tid), skip_special_tokens=self._skip_special))
        if not buf:
            return ""
        return self._decoder.decode(bytes(buf), final=False)

    def flush(self) -> str:
        return self._decoder.decode(b"", final=True)

    def reset(self) -> None:
        self._decoder.reset()


# ---------------------------------------------------------------------------
# QwenTokenizer (Pure-Python GPT-2 Byte-Level BPE + Jinja2 Chat Template)
# ---------------------------------------------------------------------------
class QwenTokenizer:
    """Qwen3.8-Flash-Next tokenizer (zero-torch, pure Python BPE + Jinja2 chat template)."""

    def __init__(self, tokenizer_dir: Union[str, pathlib.Path]):
        self.dir = pathlib.Path(tokenizer_dir)
        meta_path = self.dir / "tokenizer.json"
        vocab_path = self.dir / "vocab.json"
        merges_path = self.dir / "merges.txt"
        ttype_path = self.dir / "token_type.json"
        template_path = self.dir / "chat_template.jinja"
        config_path = self.dir / "tokenizer_config.json"

        self.meta: Dict[str, Any] = {}
        if meta_path.exists():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.config: Dict[str, Any] = {}
        if config_path.exists():
            self.config = json.loads(config_path.read_text(encoding="utf-8"))

        # Support both Strata pack format (`vocab.json` + `merges.txt`) and HF `tokenizer.json`
        if vocab_path.exists():
            self.encoder: Dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        elif isinstance(self.meta.get("model"), dict) and "vocab" in self.meta["model"]:
            self.encoder = {k: int(v) for k, v in self.meta["model"]["vocab"].items()}
        else:
            raise FileNotFoundError(f"No vocab.json or HF model.vocab found in {self.dir}")

        self.vocab_size: int = int(self.meta.get("vocab_size", len(self.encoder)))
        self.decoder: Dict[int, str] = {int(v): k for k, v in self.encoder.items()}

        # Load BPE merges
        merges_list: List[Tuple[str, str]] = []
        if merges_path.exists():
            with open(merges_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line or line.startswith("#version:"):
                        continue
                    parts = line.split(" ")
                    if len(parts) == 2:
                        merges_list.append((parts[0], parts[1]))
        elif isinstance(self.meta.get("model"), dict) and "merges" in self.meta["model"]:
            for m in self.meta["model"]["merges"]:
                if isinstance(m, str):
                    parts = m.split(" ")
                    if len(parts) == 2:
                        merges_list.append((parts[0], parts[1]))
                elif isinstance(m, (list, tuple)) and len(m) == 2:
                    merges_list.append((str(m[0]), str(m[1])))

        self.bpe_ranks: Dict[Tuple[str, str], int] = {pair: idx for idx, pair in enumerate(merges_list)}
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        # Load special / control token types
        self.special_tokens: Dict[str, int] = {}
        self.special_ids: Dict[int, str] = {}
        if ttype_path.exists():
            token_types: List[int] = json.loads(ttype_path.read_text(encoding="utf-8"))
            for tid, tt in enumerate(token_types):
                if tt in (3, 4) and tid in self.decoder:
                    tok_str = self.decoder[tid]
                    self.special_tokens[tok_str] = tid
                    self.special_ids[tid] = tok_str
        elif "added_tokens" in self.meta:
            for item in self.meta["added_tokens"]:
                if item.get("special", False) or item.get("content", "").startswith("<"):
                    tid = int(item["id"])
                    tok_str = str(item["content"])
                    self.encoder[tok_str] = tid
                    self.decoder[tid] = tok_str
                    self.special_tokens[tok_str] = tid
                    self.special_ids[tid] = tok_str

        # Longest-match regex for special tokens
        if self.special_tokens:
            ordered = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re: Optional[re.Pattern] = re.compile("|".join(re.escape(s) for s in ordered))
        else:
            self._special_re = None

        # Canonical special token IDs
        sp_meta = self.meta.get("special_ids", {})
        self.eos_token_id: int = int(
            sp_meta.get("tokenizer.ggml.eos_token_id", self.encoder.get("<|im_end|>", 248046))
        )
        self.bos_token_id: int = int(
            sp_meta.get("tokenizer.ggml.bos_token_id", self.encoder.get("<|endoftext|>", 248044))
        )
        self.pad_token_id: int = int(
            sp_meta.get("tokenizer.ggml.padding_token_id", self.encoder.get("<|endoftext|>", 248044))
        )
        self.im_start_id: int = int(self.encoder.get("<|im_start|>", 248045))
        self.im_end_id: int = int(self.encoder.get("<|im_end|>", 248046))
        self.endoftext_id: int = int(self.encoder.get("<|endoftext|>", 248044))
        self.eos_token_ids: set[int] = {self.eos_token_id, self.im_end_id, self.endoftext_id}
        self.think_start_id: int = int(self.encoder.get("<think>", 248068))
        self.think_end_id: int = int(self.encoder.get("</think>", 248069))
        self.tool_call_start_id: int = int(self.encoder.get("<tool_call>", 248058))
        self.tool_call_end_id: int = int(self.encoder.get("</tool_call>", 248059))
        self.vision_start_id: int = int(self.encoder.get("<|vision_start|>", 248053))
        self.vision_end_id: int = int(self.encoder.get("<|vision_end|>", 248054))
        self.image_pad_id: int = int(self.encoder.get("<|image_pad|>", 248056))
        self.video_pad_id: int = int(self.encoder.get("<|video_pad|>", 248057))

        # Chat template
        self.chat_template_src: Optional[str] = None
        if template_path.exists():
            self.chat_template_src = template_path.read_text(encoding="utf-8")
        elif "chat_template" in self.config and isinstance(self.config["chat_template"], str):
            self.chat_template_src = self.config["chat_template"]
        self._jinja_template = None

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            res = tuple(word)
            self._bpe_cache[token] = res
            return res

        ranks = self.bpe_ranks
        while len(word) > 1:
            best_rank = None
            best_pair = None
            for idx in range(len(word) - 1):
                pair = (word[idx], word[idx + 1])
                r = ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        res = tuple(word)
        if len(self._bpe_cache) < 200_000:
            self._bpe_cache[token] = res
        return res

    def _encode_ordinary(self, text: str) -> List[int]:
        ids: List[int] = []
        enc = self.encoder
        benc = _BYTE_ENCODER
        for piece in pretokenize_qwen35(text):
            mapped = "".join(benc[b] for b in piece.encode("utf-8"))
            for bpe_tok in self._bpe(mapped):
                tid = enc.get(bpe_tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    # Byte-level fallback (guarantees every byte is representable)
                    for ch in bpe_tok:
                        ids.append(enc[ch])
        return ids

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Encode string to Qwen3.8 token IDs, recognizing control/special tokens when `add_special_tokens=True`."""
        if not text:
            return []
        if not add_special_tokens or self._special_re is None:
            return self._encode_ordinary(text)

        ids: List[int] = []
        last = 0
        for m in self._special_re.finditer(text):
            if m.start() > last:
                ids.extend(self._encode_ordinary(text[last:m.start()]))
            ids.append(self.special_tokens[m.group(0)])
            last = m.end()
        if last < len(text):
            ids.extend(self._encode_ordinary(text[last:]))
        return ids

    def token_to_bytes(self, token_id: int, skip_special_tokens: bool = False) -> bytes:
        """Convert one token ID to its raw UTF-8 byte sequence."""
        tid = int(token_id)
        if tid in self.special_ids:
            if skip_special_tokens:
                return b""
            return self.special_ids[tid].encode("utf-8")
        tok_str = self.decoder.get(tid)
        if tok_str is None:
            return b""
        # PAD / synthetic tokens like [PAD248077]
        if tok_str.startswith("[PAD") and tok_str.endswith("]"):
            return b"" if skip_special_tokens else tok_str.encode("utf-8")
        try:
            return bytes(_BYTE_DECODER[ch] for ch in tok_str)
        except KeyError:
            return tok_str.encode("utf-8")

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Decode a sequence of token IDs back into a UTF-8 string."""
        buf = bytearray()
        for tid in token_ids:
            buf.extend(self.token_to_bytes(int(tid), skip_special_tokens=skip_special_tokens))
        return buf.decode("utf-8", errors="replace")

    def decode_token(self, token_id: int, skip_special_tokens: bool = False) -> str:
        """Decode a single token ID into a UTF-8 string (TokenizerProtocol compatibility)."""
        return self.token_to_bytes(int(token_id), skip_special_tokens=skip_special_tokens).decode("utf-8", errors="replace")

    def streaming_detokenizer(self, skip_special_tokens: bool = False) -> StreamingDetokenizer:
        return StreamingDetokenizer(self, skip_special_tokens=skip_special_tokens)

    def _get_jinja_template(self):
        if self._jinja_template is not None:
            return self._jinja_template
        if not self.chat_template_src:
            return None
        import jinja2

        env = jinja2.Environment(
            autoescape=False,
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )

        def _raise_exception(msg: str):
            raise ValueError(msg)

        def _tojson(val: Any, **kwargs: Any) -> str:
            kwargs.setdefault("ensure_ascii", False)
            return json.dumps(val, **kwargs)

        env.globals["raise_exception"] = _raise_exception
        env.filters["tojson"] = _tojson
        self._jinja_template = env.from_string(self.chat_template_src)
        return self._jinja_template

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        reasoning_effort: Literal["xhigh", "high", "medium", "low"] = "xhigh",
        add_vision_id: bool = False,
        preserve_thinking: bool = True,
        tokenize: bool = False,
    ) -> Union[str, List[int]]:
        """Render Qwen3.8 chat template (using `chat_template.jinja` via Jinja2 when available)."""
        tmpl = self._get_jinja_template()
        if tmpl is not None:
            rendered = tmpl.render(
                messages=list(messages),
                tools=list(tools) if tools is not None else None,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                add_vision_id=add_vision_id,
                preserve_thinking=preserve_thinking,
            )
        else:
            rendered = self._apply_chat_template_fallback(
                messages=messages,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        return self.encode(rendered, add_special_tokens=True) if tokenize else rendered

    @staticmethod
    def _apply_chat_template_fallback(
        messages: Sequence[Mapping[str, Any]],
        tools: Optional[Sequence[Mapping[str, Any]]],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str:
        parts: List[str] = []
        if tools:
            tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            parts.append(f"<|im_start|>system\n# Tools\n\n<tools>\n{tool_lines}\n</tools><|im_end|>\n")
        for msg in messages:
            role = msg["role"]
            content = msg.get("content", "")
            if isinstance(content, list):
                segs = []
                for item in content:
                    if isinstance(item, Mapping):
                        if "image" in item or "image_url" in item or item.get("type") == "image":
                            segs.append("<|vision_start|><|image_pad|><|vision_end|>")
                        elif "video" in item or item.get("type") == "video":
                            segs.append("<|vision_start|><|video_pad|><|vision_end|>")
                        elif "text" in item:
                            segs.append(str(item["text"]))
                content = "".join(segs)
            if role == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def parse_output(
        self,
        text: str,
        in_thinking: bool = False,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> ParsedAssistantOutput:
        return parse_assistant_output(text, in_thinking=in_thinking, tools=tools)

    def streaming_parser(
        self,
        in_thinking: bool = False,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> StreamingResponseParser:
        return StreamingResponseParser(in_thinking=in_thinking, tools=tools)
