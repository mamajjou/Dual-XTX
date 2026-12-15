"""Pure TinyGrad Elastic Vision Encoder (Qwen3-VL / Qwen3.8-Flash-Next mmproj).

Supports:
  - Full zero-dependency GGUF v2/v3 parsing & validation of all 334 tensors in
    `mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf` (27 ViT blocks, embed=1152, ffn=4304,
    heads=16, patch=16, spatial_merge=2, projection_dim=2560, GELU-tanh, BF16/F32).
  - Pure TinyGrad `Tensor` ViT + 2D RoPE + align-corners bilinear pos_emb +
    `qwen3vl_merger` 2x2 spatial merger forward pass (runs on DEV=CPU or AMD:0).
  - Pure-Python/NumPy image preprocessing: PNG/PPM (+ optional PIL) decoding, data URI
    support, Qwen3-VL `smart_resize` to multiples of `patch_size * spatial_merge_size = 32`,
    Catmull-Rom bicubic resampling, and GGUF `image_mean`/`image_std` normalization.
  - 3D M-RoPE position ID builder `(t, h, w)` for multimodal text+image sequences.
  - Elastic Vision lifecycle manager borrowing ~0.9 GiB from `PagedKVPool` on demand
    (`shrink_vram_by_bytes`) and returning it cleanly on idle (`restore_vram`).
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import io
import math
from pathlib import Path
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import zlib
import numpy as np

from flash_next.config import DEFAULT_HIPPO_PATHS


# Verified Qwen3.8-Flash-Next special token IDs from tokenizer/vocab.json
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
IMAGE_PAD_TOKEN_ID = 248056
VIDEO_PAD_TOKEN_ID = 248057

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

_GGML_TYPE_INFO = {
    GGML_TYPE_F32: ("F32", 4),
    GGML_TYPE_F16: ("F16", 2),
    GGML_TYPE_BF16: ("BF16", 2),
}


@dataclass(frozen=True)
class VisionConfig:
    """Geometry for Qwen3-VL / Qwen3.8-Flash-Next vision tower & qwen3vl_merger."""
    image_size: int = 768
    patch_size: int = 16
    embedding_length: int = 1152
    feed_forward_length: int = 4304
    block_count: int = 27
    head_count: int = 16
    spatial_merge_size: int = 2
    projection_dim: int = 2560
    layer_norm_epsilon: float = 1e-6
    rope_theta: float = 10000.0
    use_gelu: bool = True
    projector_type: str = "qwen3vl_merger"
    image_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    is_deepstack_layers: Tuple[bool, ...] = ()
    has_temporal_patch_tap: bool = True
    min_tokens: int = 8
    max_tokens: int = 4096

    @property
    def head_dim(self) -> int:
        return self.embedding_length // self.head_count

    @property
    def align(self) -> int:
        return self.patch_size * self.spatial_merge_size

    @property
    def pos_grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def merger_hidden_dim(self) -> int:
        return self.embedding_length * (self.spatial_merge_size ** 2)


@dataclass(frozen=True)
class GGUFTensorDesc:
    """Descriptor for one tensor inside a GGUF file."""
    name: str
    gguf_dims: Tuple[int, ...]     # GGUF ne[0], ne[1], ... (fastest-varying first)
    ggml_type: int
    offset: int                    # byte offset relative to file's data_offset

    @property
    def numpy_shape(self) -> Tuple[int, ...]:
        """Row-major C/NumPy shape (reverse of GGUF ne[] ordering)."""
        return tuple(reversed(self.gguf_dims))

    @property
    def numel(self) -> int:
        n = 1
        for d in self.gguf_dims:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        info = _GGML_TYPE_INFO.get(self.ggml_type)
        if info is None:
            raise ValueError(f"Unsupported ggml_type={self.ggml_type} for tensor {self.name}")
        return self.numel * info[1]

    @property
    def dtype_name(self) -> str:
        info = _GGML_TYPE_INFO.get(self.ggml_type)
        return info[0] if info is not None else f"GGML_{self.ggml_type}"


@dataclass
class VisionGGUFManifest:
    """Parsed metadata + validated tensor directory of an mmproj GGUF file."""
    path: str
    version: int
    metadata: Dict[str, Any]
    config: VisionConfig
    tensors: Dict[str, GGUFTensorDesc]
    data_offset: int
    total_tensor_bytes: int
    missing_tensors: List[str] = field(default_factory=list)
    unexpected_tensors: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.missing_tensors and not self.unexpected_tensors


def expected_mmproj_tensor_names(cfg: VisionConfig) -> List[str]:
    """Return the exact canonical list of tensor names expected in a Qwen3-VL mmproj GGUF."""
    names: List[str] = [
        "v.patch_embd.weight",
        "v.patch_embd.bias",
        "v.position_embd.weight",
        "v.post_ln.weight",
        "v.post_ln.bias",
        "mm.0.weight",
        "mm.0.bias",
        "mm.2.weight",
        "mm.2.bias",
    ]
    if cfg.has_temporal_patch_tap:
        names.append("v.patch_embd.weight.1")
    for i in range(cfg.block_count):
        p = f"v.blk.{i}."
        names.extend([
            p + "ln1.weight",
            p + "ln1.bias",
            p + "attn_qkv.weight",
            p + "attn_qkv.bias",
            p + "attn_out.weight",
            p + "attn_out.bias",
            p + "ln2.weight",
            p + "ln2.bias",
            p + "ffn_up.weight",
            p + "ffn_up.bias",
            p + "ffn_down.weight",
            p + "ffn_down.bias",
        ])
    for i, is_ds in enumerate(cfg.is_deepstack_layers):
        if is_ds:
            for suf in ("norm.weight", "norm.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"):
                names.append(f"v.deepstack.{i}.{suf}")
    return names


# ----------------------------------------------------------------------
# Zero-Dependency GGUF Reader (F32 / F16 / BF16)
# ----------------------------------------------------------------------
def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_val(f, vtype: int) -> Any:
    if vtype == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        atype, alen = struct.unpack("<IQ", f.read(12))
        return [_read_gguf_val(f, atype) for _ in range(alen)]
    if vtype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unknown GGUF metadata value type {vtype}")


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Decode raw little-endian BF16 bytes into float32 NumPy array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def inspect_mmproj(path: Union[str, Path]) -> VisionGGUFManifest:
    """Parse GGUF metadata + all tensor headers in <1ms and validate exact tensor mapping."""
    p = str(path)
    with open(p, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file ({magic!r}): {p}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        meta: Dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_gguf_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            meta[k] = _read_gguf_val(f, vt)

        tensors: Dict[str, GGUFTensorDesc] = {}
        total_bytes = 0
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            desc = GGUFTensorDesc(name=name, gguf_dims=dims, ggml_type=ggml_type, offset=offset)
            tensors[name] = desc
            total_bytes += desc.nbytes

        alignment = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment

    mean = tuple(float(x) for x in meta.get("clip.vision.image_mean", [0.5, 0.5, 0.5]))
    std = tuple(float(x) for x in meta.get("clip.vision.image_std", [0.5, 0.5, 0.5]))
    deepstack = tuple(bool(x) for x in meta.get("clip.vision.is_deepstack_layers", []))
    cfg = VisionConfig(
        image_size=int(meta.get("clip.vision.image_size", 768)),
        patch_size=int(meta.get("clip.vision.patch_size", 16)),
        embedding_length=int(meta.get("clip.vision.embedding_length", 1152)),
        feed_forward_length=int(meta.get("clip.vision.feed_forward_length", 4304)),
        block_count=int(meta.get("clip.vision.block_count", 27)),
        head_count=int(meta.get("clip.vision.attention.head_count", 16)),
        spatial_merge_size=int(meta.get("clip.vision.spatial_merge_size", 2)),
        projection_dim=int(meta.get("clip.vision.projection_dim", 2560)),
        layer_norm_epsilon=float(meta.get("clip.vision.attention.layer_norm_epsilon", 1e-6)),
        rope_theta=float(meta.get("clip.vision.rope.freq_base", 10000.0)),
        use_gelu=bool(meta.get("clip.use_gelu", True)),
        projector_type=str(meta.get("clip.projector_type", "qwen3vl_merger")),
        image_mean=(mean[0], mean[1], mean[2]),
        image_std=(std[0], std[1], std[2]),
        is_deepstack_layers=deepstack,
        has_temporal_patch_tap="v.patch_embd.weight.1" in tensors,
    )

    expected = set(expected_mmproj_tensor_names(cfg))
    actual = set(tensors.keys())
    return VisionGGUFManifest(
        path=p,
        version=version,
        metadata=meta,
        config=cfg,
        tensors=tensors,
        data_offset=data_offset,
        total_tensor_bytes=total_bytes,
        missing_tensors=sorted(expected - actual),
        unexpected_tensors=sorted(actual - expected),
    )


def read_gguf_tensor_f32(manifest: VisionGGUFManifest, name: str, file_handle=None) -> np.ndarray:
    """Read and decode a single tensor (F32, F16, or BF16) as float32 NumPy array."""
    desc = manifest.tensors[name]
    close_after = False
    f = file_handle
    if f is None:
        f = open(manifest.path, "rb")
        close_after = True
    try:
        f.seek(manifest.data_offset + desc.offset)
        raw = f.read(desc.nbytes)
    finally:
        if close_after:
            f.close()

    shape = desc.numpy_shape
    if desc.ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if desc.ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    if desc.ggml_type == GGML_TYPE_BF16:
        return bf16_bytes_to_f32(raw, shape)
    raise ValueError(f"Unsupported ggml_type={desc.ggml_type} for {name}")


# ----------------------------------------------------------------------
# Zero-Dependency Image Decoding, Smart Resize, Bicubic & Normalization
# ----------------------------------------------------------------------
def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png(data: bytes) -> np.ndarray:
    """Pure-Python stdlib PNG decoder (8-bit Gray, RGB, Palette, Gray+A, RGBA) -> RGB uint8 [H,W,3]."""
    if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    pos = 8
    width = height = bit_depth = color_type = 0
    palette: Optional[bytes] = None
    idat_parts: List[bytes] = []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8 or interlace != 0:
                raise ValueError(f"Unsupported PNG bit_depth={bit_depth} interlace={interlace}")
        elif ctype == b"PLTE":
            palette = chunk
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break

    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in bpp_map:
        raise ValueError(f"Unsupported PNG color_type={color_type}")
    bpp = bpp_map[color_type]
    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * bpp
    recon = bytearray(height * stride)

    in_idx = 0
    for y in range(height):
        flt = raw[in_idx]
        in_idx += 1
        row_start = y * stride
        prev_start = (y - 1) * stride
        for x in range(stride):
            v = raw[in_idx]
            in_idx += 1
            a = recon[row_start + x - bpp] if x >= bpp else 0
            b = recon[prev_start + x] if y > 0 else 0
            c = recon[prev_start + x - bpp] if (x >= bpp and y > 0) else 0
            if flt == 0:
                recon[row_start + x] = v
            elif flt == 1:
                recon[row_start + x] = (v + a) & 0xFF
            elif flt == 2:
                recon[row_start + x] = (v + b) & 0xFF
            elif flt == 3:
                recon[row_start + x] = (v + ((a + b) >> 1)) & 0xFF
            elif flt == 4:
                recon[row_start + x] = (v + _paeth(a, b, c)) & 0xFF
            else:
                raise ValueError(f"Invalid PNG filter type {flt}")

    arr = np.frombuffer(recon, dtype=np.uint8).reshape(height, width, bpp)
    if color_type == 2:
        return arr.copy()
    if color_type == 6:
        return arr[:, :, :3].copy()
    if color_type == 0:
        return np.repeat(arr, 3, axis=2)
    if color_type == 4:
        return np.repeat(arr[:, :, :1], 3, axis=2)
    if color_type == 3:
        if palette is None:
            raise ValueError("Indexed PNG missing PLTE chunk")
        pal = np.frombuffer(palette, dtype=np.uint8).reshape(-1, 3)
        return pal[arr[:, :, 0]].copy()
    raise ValueError(f"Unhandled PNG color_type={color_type}")


def encode_png_rgb(rgb: np.ndarray) -> bytes:
    """Zero-dependency PNG encoder for uint8 [H, W, 3] RGB arrays (handy for tests & data URIs)."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = arr.shape
    assert c == 3
    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(b"IEND", b"")


def _decode_ppm(data: bytes) -> np.ndarray:
    """Decode binary PPM (P6) bytes -> RGB uint8 [H, W, 3]."""
    idx = 0
    tokens: List[bytes] = []
    n = len(data)
    while len(tokens) < 4 and idx < n:
        while idx < n and data[idx] in b" \t\r\n":
            idx += 1
        if idx < n and data[idx] == ord("#"):
            while idx < n and data[idx] != ord("\n"):
                idx += 1
            continue
        start = idx
        while idx < n and data[idx] not in b" \t\r\n":
            idx += 1
        tokens.append(data[start:idx])
    if len(tokens) < 4 or tokens[0] != b"P6":
        raise ValueError("Invalid P6 PPM image")
    w, h, maxv = int(tokens[1]), int(tokens[2]), int(tokens[3])
    idx += 1  # single whitespace separator
    pixels = np.frombuffer(data[idx : idx + w * h * 3], dtype=np.uint8)
    if maxv != 255:
        pixels = np.clip(pixels.astype(np.float32) * (255.0 / maxv), 0, 255).astype(np.uint8)
    return pixels.reshape(h, w, 3).copy()


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode PNG, PPM, or (if Pillow installed) JPEG/WebP bytes into uint8 RGB [H, W, 3]."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return _decode_png(data)
    if data.startswith(b"P6"):
        return _decode_ppm(data)
    try:
        from PIL import Image  # type: ignore
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    except ImportError as exc:
        raise ValueError(
            "Unsupported image format without Pillow installed (pure-Python supports PNG & PPM)"
        ) from exc


def decode_data_uri(uri: str) -> bytes:
    """Decode `data:image/...;base64,...` URI (or raw base64 string) into bytes."""
    if uri.startswith("data:"):
        comma = uri.find(",")
        if comma < 0:
            raise ValueError("Malformed data URI: missing comma")
        header = uri[:comma].lower()
        payload = uri[comma + 1 :]
        if ";base64" in header:
            return base64.b64decode(payload)
        return payload.encode("utf-8")
    return base64.b64decode(uri)


def smart_resize(
    width: int,
    height: int,
    align: int = 32,
    min_pixels: int = 0,
    max_pixels: int = 0,
) -> Tuple[int, int]:
    """Qwen3-VL aspect-preserving resize to multiples of `align = patch_size * spatial_merge_size`."""
    if width <= 0 or height <= 0 or align <= 0:
        raise ValueError(f"Invalid smart_resize args: {width}x{height}, align={align}")

    def round_f(x: float) -> int:
        return int(round(x / align)) * align

    def ceil_f(x: float) -> int:
        return int(math.ceil(x / align)) * align

    def floor_f(x: float) -> int:
        return int(math.floor(x / align)) * align

    w_bar = max(align, round_f(float(width)))
    h_bar = max(align, round_f(float(height)))
    if max_pixels > 0 and h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(align, floor_f(height / beta))
        w_bar = max(align, floor_f(width / beta))
    elif min_pixels > 0 and h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / (height * width))
        h_bar = ceil_f(height * beta)
        w_bar = ceil_f(width * beta)
    return w_bar, h_bar


def _bicubic_kernel(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    a = -0.5
    out = np.zeros_like(ax)
    m1 = ax < 1.0
    m2 = (ax >= 1.0) & (ax < 2.0)
    x1 = ax[m1]
    x2 = ax[m2]
    out[m1] = ((a + 2.0) * x1 - (a + 3.0)) * x1 * x1 + 1.0
    out[m2] = (((x2 - 5.0) * x2 + 8.0) * x2 - 4.0) * a
    return out


def _resample_1d(arr: np.ndarray, out_len: int, axis: int) -> np.ndarray:
    in_len = arr.shape[axis]
    if in_len == out_len:
        return arr
    scale = in_len / float(out_len)
    filter_scale = max(1.0, scale)
    support = 2.0 * filter_scale
    centers = (np.arange(out_len, dtype=np.float64) + 0.5) * scale
    xmin = np.maximum(0, np.floor(centers - support + 0.5).astype(np.int64))
    xmax = np.minimum(in_len, np.floor(centers + support + 0.5).astype(np.int64))
    max_k = int(np.max(xmax - xmin))

    # Build [out_len, max_k] indices and normalized weights
    offs = np.arange(max_k, dtype=np.int64)[None, :]
    idx = xmin[:, None] + offs
    valid = idx < xmax[:, None]
    idx_clipped = np.clip(idx, 0, in_len - 1)
    dist = (idx_clipped - centers[:, None] + 0.5) / filter_scale
    w = np.where(valid, _bicubic_kernel(dist), 0.0)
    w_sum = np.sum(w, axis=1, keepdims=True)
    w = np.where(w_sum > 0, w / np.where(w_sum > 0, w_sum, 1.0), 0.0)

    # Gather along `axis` and contract
    src = np.moveaxis(arr, axis, 0).astype(np.float64)  # [in_len, ...]
    gathered = src[idx_clipped]                          # [out_len, max_k, ...]
    weight_view = w.reshape((out_len, max_k) + (1,) * (src.ndim - 1))
    out = np.sum(gathered * weight_view, axis=1)
    return np.moveaxis(out, 0, axis)


def resize_rgb_bicubic(rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Separable Catmull-Rom bicubic resize of [H, W, 3] RGB image -> uint8 [target_h, target_w, 3]."""
    h, w, _ = rgb.shape
    if h == target_h and w == target_w:
        return rgb.astype(np.uint8, copy=True)
    tmp = _resample_1d(rgb, target_w, axis=1)
    out = _resample_1d(tmp, target_h, axis=0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def preprocess_image(
    image: Union[np.ndarray, bytes, str],
    cfg: VisionConfig,
    *,
    min_tokens: Optional[int] = None,
    max_tokens: Optional[int] = None,
) -> Tuple[np.ndarray, int, int]:
    """Decode, smart-resize to multiple of `patch*merge`, and normalize to CHW float32.

    Returns `(chw_float32 [3, H, W], nx_merged, ny_merged)`.
    """
    if isinstance(image, str):
        raw = decode_data_uri(image)
        rgb = decode_image_bytes(raw)
    elif isinstance(image, (bytes, bytearray)):
        rgb = decode_image_bytes(bytes(image))
    elif isinstance(image, np.ndarray):
        rgb = image
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected [H, W, 3] RGB image, got shape {rgb.shape}")
        if rgb.dtype != np.uint8:
            scale = 255.0 if rgb.max() <= 1.0 else 1.0
            rgb = np.clip(np.rint(rgb * scale), 0, 255).astype(np.uint8)
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    h, w, _ = rgb.shape
    patch_area = (cfg.patch_size * cfg.spatial_merge_size) ** 2
    min_px = (min_tokens if min_tokens is not None else cfg.min_tokens) * patch_area
    max_px = (max_tokens if max_tokens is not None else cfg.max_tokens) * patch_area
    tw, th = smart_resize(w, h, align=cfg.align, min_pixels=min_px, max_pixels=max_px)
    resized = resize_rgb_bicubic(rgb, tw, th).astype(np.float32) / 255.0
    mean = np.asarray(cfg.image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg.image_std, dtype=np.float32).reshape(1, 1, 3)
    norm = (resized - mean) / std
    chw = np.ascontiguousarray(norm.transpose(2, 0, 1), dtype=np.float32)
    nx = tw // cfg.align
    ny = th // cfg.align
    return chw, nx, ny


# ----------------------------------------------------------------------
# M-RoPE 3D Position ID Builder
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ImageGrid:
    """Merged spatial-temporal grid dimensions of one encoded image/video."""
    nx: int
    ny: int
    nt: int = 1

    @property
    def n_tokens(self) -> int:
        return self.nt * self.ny * self.nx


@dataclass
class MRoPEPositions:
    """3D M-RoPE position IDs `[seq_len, 3]` (t, h, w) plus next text decode position."""
    pos_ids: np.ndarray                      # int32 [seq_len, 3]
    next_text_pos: int
    image_spans: List[Tuple[int, int, ImageGrid]] = field(default_factory=list)


def build_mrope_position_ids(
    token_ids: Sequence[int],
    image_grids: Sequence[ImageGrid],
    *,
    image_pad_id: int = IMAGE_PAD_TOKEN_ID,
    video_pad_id: int = VIDEO_PAD_TOKEN_ID,
) -> MRoPEPositions:
    """Build exact Qwen3-VL / Qwen3.8-Flash-Next 3D M-RoPE (t, h, w) coordinates.

    Rules:
      - Text tokens (including `<|vision_start|>` and `<|vision_end|>`): `(pos, pos, pos)`, `pos += 1`.
      - Image/video pad block of grid `(nt, ny, nx)` (length `nt * ny * nx`):
        token `(t, y, x)` gets `(pos + t, pos + y, pos + x)`, then `pos += max(nt, ny, nx)`.
    """
    n = len(token_ids)
    pos_ids = np.zeros((n, 3), dtype=np.int32)
    spans: List[Tuple[int, int, ImageGrid]] = []
    grid_idx = 0
    pos = 0
    i = 0
    while i < n:
        tok = int(token_ids[i])
        if tok == image_pad_id or tok == video_pad_id:
            if grid_idx >= len(image_grids):
                raise ValueError(
                    f"Encountered vision pad run at token {i} with only {len(image_grids)} image_grids provided"
                )
            grid = image_grids[grid_idx]
            grid_idx += 1
            run_len = grid.n_tokens
            if i + run_len > n or any(int(token_ids[i + k]) != tok for k in range(run_len)):
                raise ValueError(
                    f"Expected {run_len} contiguous vision pad tokens at offset {i} for grid {grid}"
                )
            k = 0
            for t in range(grid.nt):
                for y in range(grid.ny):
                    for x in range(grid.nx):
                        pos_ids[i + k, 0] = pos + t
                        pos_ids[i + k, 1] = pos + y
                        pos_ids[i + k, 2] = pos + x
                        k += 1
            spans.append((i, i + run_len, grid))
            pos += max(grid.nt, grid.ny, grid.nx)
            i += run_len
        else:
            pos_ids[i, 0] = pos
            pos_ids[i, 1] = pos
            pos_ids[i, 2] = pos
            pos += 1
            i += 1
    if grid_idx != len(image_grids):
        raise ValueError(f"Unused image_grids: consumed {grid_idx} of {len(image_grids)}")
    return MRoPEPositions(pos_ids=pos_ids, next_text_pos=pos, image_spans=spans)


# ----------------------------------------------------------------------
# Pure TinyGrad Qwen3-VL Vision Encoder (ViT + 2D RoPE + qwen3vl_merger)
# ----------------------------------------------------------------------
def _merge_order_coords(pw: int, ph: int, merge: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute patch coordinates (ty, tx) in 2x2 spatial-merge block order (matching vit_ref.cpp)."""
    nbx = pw // merge
    m2 = merge * merge
    N = pw * ph
    idx = np.arange(N, dtype=np.int64)
    b = idx // m2
    r = idx % m2
    ty = merge * (b // nbx) + (r // merge)
    tx = merge * (b % nbx) + (r % merge)
    return ty, tx


def _im2col_merge_order(chw: np.ndarray, patch: int, merge: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract [N, 3*P*P] patches in spatial-merge order plus (ty, tx) patch coordinates."""
    c, h, w = chw.shape
    pw, ph = w // patch, h // patch
    ty, tx = _merge_order_coords(pw, ph, merge)
    # Reshape [3, ph, P, pw, P] -> [ph, pw, 3, P, P] then gather by (ty, tx)
    grid = chw.reshape(c, ph, patch, pw, patch).transpose(1, 3, 0, 2, 4)
    patches = np.ascontiguousarray(grid[ty, tx].reshape(pw * ph, c * patch * patch), dtype=np.float32)
    return patches, ty, tx


def _build_2d_rope_tables(
    ty: np.ndarray,
    tx: np.ndarray,
    head_dim: int,
    rope_theta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 2D Vision RoPE cos/sin tables [N, head_dim//2] (first quarter: ty, second quarter: tx)."""
    half = head_dim // 2
    quarter = head_dim // 4
    inv_freq = np.power(rope_theta, -2.0 * np.arange(quarter, dtype=np.float64) / float(half))
    ang_y = ty[:, None].astype(np.float64) * inv_freq[None, :]
    ang_x = tx[:, None].astype(np.float64) * inv_freq[None, :]
    ang = np.concatenate([ang_y, ang_x], axis=1).astype(np.float32)
    return np.cos(ang), np.sin(ang)


def _bilinear_pos_embed_numpy(
    pos_table: np.ndarray,  # [G*G, D]
    G: int,
    pw: int,
    ph: int,
    ty: np.ndarray,
    tx: np.ndarray,
) -> np.ndarray:
    """Align-corners bilinear interpolation of learned 2D position embeddings (exact vit_ref.cpp math)."""
    sfx = (pw - 1.0) / (G - 1.0) if (pw > 1 and G > 1) else (pw / float(G))
    sfy = (ph - 1.0) / (G - 1.0) if (ph > 1 and G > 1) else (ph / float(G))
    fy = ty.astype(np.float32) / np.float32(sfy)
    fx = tx.astype(np.float32) / np.float32(sfx)
    y0 = np.clip(np.floor(fy).astype(np.int64), 0, G - 1)
    x0 = np.clip(np.floor(fx).astype(np.int64), 0, G - 1)
    y1 = np.clip(y0 + 1, 0, G - 1)
    x1 = np.clip(x0 + 1, 0, G - 1)
    dy = np.clip(fy - y0.astype(np.float32), 0.0, 1.0)[:, None]
    dx = np.clip(fx - x0.astype(np.float32), 0.0, 1.0)[:, None]

    a = pos_table[y0 * G + x0]
    b = pos_table[y0 * G + x1]
    c = pos_table[y1 * G + x0]
    d = pos_table[y1 * G + x1]
    return (
        a * (1.0 - dx) * (1.0 - dy)
        + b * dx * (1.0 - dy)
        + c * (1.0 - dx) * dy
        + d * dx * dy
    ).astype(np.float32)


@dataclass
class _ViTBlockWeights:
    ln1_w: Any
    ln1_b: Any
    qkv_w: Any
    qkv_b: Any
    out_w: Any
    out_b: Any
    ln2_w: Any
    ln2_b: Any
    ffn_up_w: Any
    ffn_up_b: Any
    ffn_down_w: Any
    ffn_down_b: Any


class Qwen3VLVisionEncoder:
    """Pure TinyGrad Qwen3-VL / Qwen3.8-Flash-Next Vision Encoder + qwen3vl_merger."""

    def __init__(
        self,
        cfg: VisionConfig,
        weights: Dict[str, np.ndarray],
        *,
        device: Optional[str] = None,
        dtype: str = "float32",
    ) -> None:
        from tinygrad import Tensor, dtypes  # Lazy import respects DEV=CPU cleanly

        self.cfg = cfg
        self.device = device
        self._tg_dtype = dtypes.float16 if dtype in ("fp16", "float16") else dtypes.float32
        self._dtype_str = dtype

        def _t(arr: np.ndarray, cast_half: bool = True) -> Tensor:
            dt = self._tg_dtype if cast_half else dtypes.float32
            return Tensor(np.ascontiguousarray(arr, dtype=np.float32), device=device, dtype=dt).realize()

        # Sum temporal patch taps (w0 + w1) for still images
        pw0 = weights["v.patch_embd.weight"].reshape(cfg.embedding_length, -1)
        if "v.patch_embd.weight.1" in weights:
            pw0 = pw0 + weights["v.patch_embd.weight.1"].reshape(cfg.embedding_length, -1)
        self.patch_w = _t(pw0)
        self.patch_b = _t(weights["v.patch_embd.bias"])
        # Keep pos_embd table on host float32 for fast exact align-corners bilinear indexing
        self.pos_embd_np = np.ascontiguousarray(weights["v.position_embd.weight"], dtype=np.float32)
        self.pos_grid = int(math.isqrt(self.pos_embd_np.shape[0]))

        self.blocks: List[_ViTBlockWeights] = []
        for i in range(cfg.block_count):
            p = f"v.blk.{i}."
            self.blocks.append(
                _ViTBlockWeights(
                    ln1_w=_t(weights[p + "ln1.weight"], cast_half=False),
                    ln1_b=_t(weights[p + "ln1.bias"], cast_half=False),
                    qkv_w=_t(weights[p + "attn_qkv.weight"]),
                    qkv_b=_t(weights[p + "attn_qkv.bias"]),
                    out_w=_t(weights[p + "attn_out.weight"]),
                    out_b=_t(weights[p + "attn_out.bias"]),
                    ln2_w=_t(weights[p + "ln2.weight"], cast_half=False),
                    ln2_b=_t(weights[p + "ln2.bias"], cast_half=False),
                    ffn_up_w=_t(weights[p + "ffn_up.weight"]),
                    ffn_up_b=_t(weights[p + "ffn_up.bias"]),
                    ffn_down_w=_t(weights[p + "ffn_down.weight"]),
                    ffn_down_b=_t(weights[p + "ffn_down.bias"]),
                )
            )

        self.post_ln_w = _t(weights["v.post_ln.weight"], cast_half=False)
        self.post_ln_b = _t(weights["v.post_ln.bias"], cast_half=False)
        self.mm0_w = _t(weights["mm.0.weight"])
        self.mm0_b = _t(weights["mm.0.bias"])
        self.mm2_w = _t(weights["mm.2.weight"])
        self.mm2_b = _t(weights["mm.2.bias"])

    @classmethod
    def from_gguf(
        cls,
        path: Union[str, Path] = DEFAULT_HIPPO_PATHS["mmproj_gguf"],
        *,
        device: Optional[str] = None,
        dtype: str = "float16",
    ) -> "Qwen3VLVisionEncoder":
        manifest = inspect_mmproj(path)
        if manifest.missing_tensors:
            raise ValueError(f"mmproj GGUF missing required tensors: {manifest.missing_tensors[:5]}")
        weights: Dict[str, np.ndarray] = {}
        with open(manifest.path, "rb") as f:
            for name in manifest.tensors:
                weights[name] = read_gguf_tensor_f32(manifest, name, file_handle=f)
        return cls(manifest.config, weights, device=device, dtype=dtype)

    @classmethod
    def from_random(
        cls,
        cfg: VisionConfig,
        *,
        seed: int = 42,
        device: Optional[str] = None,
        dtype: str = "float32",
    ) -> "Qwen3VLVisionEncoder":
        """Build a deterministic synthetic VisionEncoder (used for fast scaled DEV=CPU tests)."""
        rng = np.random.default_rng(seed)
        D = cfg.embedding_length
        F = cfg.feed_forward_length
        P = cfg.patch_size
        M = cfg.merger_hidden_dim
        O = cfg.projection_dim
        G = cfg.pos_grid

        def _w(shape, scale=0.02):
            return (rng.standard_normal(shape) * scale).astype(np.float32)

        weights: Dict[str, np.ndarray] = {
            "v.patch_embd.weight": _w((D, 3, P, P)),
            "v.patch_embd.bias": _w((D,), 0.01),
            "v.position_embd.weight": _w((G * G, D)),
            "v.post_ln.weight": np.ones((D,), dtype=np.float32),
            "v.post_ln.bias": np.zeros((D,), dtype=np.float32),
            "mm.0.weight": _w((M, M)),
            "mm.0.bias": _w((M,), 0.01),
            "mm.2.weight": _w((O, M)),
            "mm.2.bias": _w((O,), 0.01),
        }
        if cfg.has_temporal_patch_tap:
            weights["v.patch_embd.weight.1"] = _w((D, 3, P, P))
        for i in range(cfg.block_count):
            p = f"v.blk.{i}."
            weights[p + "ln1.weight"] = np.ones((D,), dtype=np.float32)
            weights[p + "ln1.bias"] = np.zeros((D,), dtype=np.float32)
            weights[p + "attn_qkv.weight"] = _w((3 * D, D))
            weights[p + "attn_qkv.bias"] = _w((3 * D,), 0.01)
            weights[p + "attn_out.weight"] = _w((D, D))
            weights[p + "attn_out.bias"] = _w((D,), 0.01)
            weights[p + "ln2.weight"] = np.ones((D,), dtype=np.float32)
            weights[p + "ln2.bias"] = np.zeros((D,), dtype=np.float32)
            weights[p + "ffn_up.weight"] = _w((F, D))
            weights[p + "ffn_up.bias"] = _w((F,), 0.01)
            weights[p + "ffn_down.weight"] = _w((D, F))
            weights[p + "ffn_down.bias"] = _w((D,), 0.01)
        return cls(cfg, weights, device=device, dtype=dtype)

    @staticmethod
    def _layer_norm(x, w, b, eps: float):
        from tinygrad import dtypes
        xf = x.cast(dtypes.float32)
        mean = xf.mean(axis=-1, keepdim=True)
        diff = xf - mean
        var = (diff * diff).mean(axis=-1, keepdim=True)
        out = diff * (var + eps).rsqrt() * w + b
        return out.cast(x.dtype)

    @staticmethod
    def _gelu_tanh(x):
        # Exact tanh-approximation GELU matching Qwen3-VL & vit_ref.cpp
        c = 0.7978845608028654  # sqrt(2 / pi)
        return 0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())

    @staticmethod
    def _apply_2d_rope(t, cos_t, sin_t, half: int):
        # t: [N, H, HD], cos_t/sin_t: [N, 1, half]
        a = t[:, :, :half]
        b = t[:, :, half:]
        r1 = a * cos_t - b * sin_t
        r2 = a * sin_t + b * cos_t
        return r1.cat(r2, dim=-1)

    def forward_chw(self, chw: np.ndarray) -> Tuple[np.ndarray, ImageGrid]:
        """Run full pure-TinyGrad ViT + 2D RoPE + 2x2 merger on preprocessed [3, H, W] float32 array."""
        from tinygrad import Tensor

        cfg = self.cfg
        _, h, w = chw.shape
        if h % cfg.align != 0 or w % cfg.align != 0:
            raise ValueError(f"Image {w}x{h} must be divisible by align={cfg.align}")
        pw, ph = w // cfg.patch_size, h // cfg.patch_size
        nx, ny = pw // cfg.spatial_merge_size, ph // cfg.spatial_merge_size
        N = pw * ph
        D = cfg.embedding_length
        H = cfg.head_count
        HD = cfg.head_dim
        half = HD // 2
        scale = 1.0 / math.sqrt(float(HD))

        patches_np, ty, tx = _im2col_merge_order(chw, cfg.patch_size, cfg.spatial_merge_size)
        pos_np = _bilinear_pos_embed_numpy(self.pos_embd_np, self.pos_grid, pw, ph, ty, tx)
        cos_np, sin_np = _build_2d_rope_tables(ty, tx, HD, cfg.rope_theta)

        x = Tensor(patches_np, device=self.device, dtype=self._tg_dtype) @ self.patch_w.T + self.patch_b
        x = x + Tensor(pos_np, device=self.device, dtype=self._tg_dtype)
        cos_t = Tensor(cos_np[:, None, :], device=self.device, dtype=self._tg_dtype)
        sin_t = Tensor(sin_np[:, None, :], device=self.device, dtype=self._tg_dtype)

        for blk in self.blocks:
            h1 = self._layer_norm(x, blk.ln1_w, blk.ln1_b, cfg.layer_norm_epsilon)
            qkv = (h1 @ blk.qkv_w.T + blk.qkv_b).reshape(N, 3, H, HD)
            q = self._apply_2d_rope(qkv[:, 0], cos_t, sin_t, half).transpose(0, 1)  # [H, N, HD]
            k = self._apply_2d_rope(qkv[:, 1], cos_t, sin_t, half).transpose(0, 1)  # [H, N, HD]
            v = qkv[:, 2].transpose(0, 1)                                           # [H, N, HD]
            scores = (q @ k.transpose(-2, -1)) * scale
            attn = scores.softmax(axis=-1)
            ctx = (attn @ v).transpose(0, 1).reshape(N, D)
            x = x + (ctx @ blk.out_w.T + blk.out_b)

            h2 = self._layer_norm(x, blk.ln2_w, blk.ln2_b, cfg.layer_norm_epsilon)
            up = self._gelu_tanh(h2 @ blk.ffn_up_w.T + blk.ffn_up_b)
            x = x + (up @ blk.ffn_down_w.T + blk.ffn_down_b)

        # Post-LN + 2x2 Spatial Merger -> [nx*ny, projection_dim]
        x = self._layer_norm(x, self.post_ln_w, self.post_ln_b, cfg.layer_norm_epsilon)
        m2 = cfg.spatial_merge_size * cfg.spatial_merge_size
        x = x.reshape(N // m2, m2 * D)
        x = self._gelu_tanh(x @ self.mm0_w.T + self.mm0_b)
        out = x @ self.mm2_w.T + self.mm2_b
        return out.numpy().astype(np.float32), ImageGrid(nx=nx, ny=ny, nt=1)

    def encode_image(
        self,
        image: Union[np.ndarray, bytes, str],
        *,
        min_tokens: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[np.ndarray, ImageGrid]:
        """End-to-end preprocess + TinyGrad ViT forward pass for an image."""
        chw, _, _ = preprocess_image(image, self.cfg, min_tokens=min_tokens, max_tokens=max_tokens)
        return self.forward_chw(chw)


# ----------------------------------------------------------------------
# Elastic Vision Lifecycle Manager (borrows ~0.9 GiB from PagedKVPool)
# ----------------------------------------------------------------------
class ElasticVisionManager:
    """Manages on-demand loading & idle unloading of Qwen3VLVisionEncoder using PagedKVPool VRAM."""

    DEFAULT_VRAM_BUDGET_BYTES = int(0.90 * (1024 ** 3))  # ~0.90 GiB (mmproj BF16 ~897 MiB + workspace)

    def __init__(
        self,
        kv_pool: Optional[Any] = None,
        mmproj_path: Union[str, Path] = DEFAULT_HIPPO_PATHS["mmproj_gguf"],
        *,
        idle_timeout_s: float = 120.0,
        vram_budget_bytes: Optional[int] = None,
        encoder_factory: Optional[Callable[[], Qwen3VLVisionEncoder]] = None,
        device: Optional[str] = None,
        dtype: str = "float16",
        max_cache_entries: int = 16,
    ) -> None:
        self.kv_pool = kv_pool
        self.mmproj_path = str(mmproj_path)
        self.idle_timeout_s = float(idle_timeout_s)
        self.vram_budget_bytes = int(
            vram_budget_bytes if vram_budget_bytes is not None else self.DEFAULT_VRAM_BUDGET_BYTES
        )
        self._encoder_factory = encoder_factory
        self._device = device
        self._dtype = dtype
        self._max_cache_entries = max(1, max_cache_entries)

        self._lock = threading.RLock()
        self._encoder: Optional[Qwen3VLVisionEncoder] = None
        self._borrowed_vram_bytes: int = 0
        self._last_used_at: float = 0.0
        self._load_count: int = 0
        self._unload_count: int = 0
        self._encoded_images: int = 0
        self._cache_hits: int = 0
        self._cache: "OrderedDict[str, Tuple[np.ndarray, ImageGrid]]" = OrderedDict()

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._encoder is not None

    @property
    def borrowed_vram_bytes(self) -> int:
        with self._lock:
            return self._borrowed_vram_bytes

    def ensure_loaded(self, now: Optional[float] = None) -> Qwen3VLVisionEncoder:
        """Shrink cold KV VRAM pages to borrow ~0.9 GiB and materialize the vision encoder."""
        with self._lock:
            ts = time.monotonic() if now is None else float(now)
            if self._encoder is not None:
                self._last_used_at = ts
                return self._encoder

            if self.kv_pool is not None:
                self._borrowed_vram_bytes = self.kv_pool.shrink_vram_by_bytes(self.vram_budget_bytes)

            try:
                if self._encoder_factory is not None:
                    self._encoder = self._encoder_factory()
                else:
                    self._encoder = Qwen3VLVisionEncoder.from_gguf(
                        self.mmproj_path,
                        device=self._device,
                        dtype=self._dtype,
                    )
            except Exception:
                if self.kv_pool is not None and self._borrowed_vram_bytes > 0:
                    self.kv_pool.restore_vram(self._borrowed_vram_bytes)
                    self._borrowed_vram_bytes = 0
                raise

            self._last_used_at = ts
            self._load_count += 1
            return self._encoder

    def unload(self) -> int:
        """Unload vision weights and return borrowed VRAM slots back to PagedKVPool."""
        with self._lock:
            if self._encoder is None and self._borrowed_vram_bytes == 0:
                return 0
            self._encoder = None
            restored = 0
            if self.kv_pool is not None and self._borrowed_vram_bytes > 0:
                restored = self.kv_pool.restore_vram(self._borrowed_vram_bytes)
            self._borrowed_vram_bytes = 0
            self._unload_count += 1
            try:
                import gc as _gc
                _gc.collect()
                if self._device and not str(self._device).upper().startswith("CPU"):
                    from tinygrad import Device as _TGDevice
                    alloc = getattr(_TGDevice[self._device], "allocator", None)
                    if alloc is not None and hasattr(alloc, "free_cache"):
                        alloc.free_cache()
            except Exception:
                pass
            return restored

    def check_idle(self, now: Optional[float] = None) -> bool:
        """Unload vision weights if idle longer than `idle_timeout_s`. Returns True if unloaded."""
        with self._lock:
            if self._encoder is None:
                return False
            ts = time.monotonic() if now is None else float(now)
            if (ts - self._last_used_at) >= self.idle_timeout_s:
                self.unload()
                return True
            return False

    def encode_image(
        self,
        image: Union[np.ndarray, bytes, str],
        *,
        min_tokens: Optional[int] = None,
        max_tokens: Optional[int] = None,
        now: Optional[float] = None,
    ) -> Tuple[np.ndarray, ImageGrid]:
        """Encode an image with SHA-256 embedding caching and automatic elastic VRAM borrowing."""
        key = self._cache_key(image, min_tokens, max_tokens)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self._cache_hits += 1
                self._last_used_at = time.monotonic() if now is None else float(now)
                return cached
            was_loaded = self._encoder is not None
            enc = self.ensure_loaded(now=now)
            try:
                embeds, grid = enc.encode_image(image, min_tokens=min_tokens, max_tokens=max_tokens)
            except Exception:
                if not was_loaded:
                    self.unload()
                raise
            self._encoded_images += 1
            self._last_used_at = time.monotonic() if now is None else float(now)
            self._cache[key] = (embeds, grid)
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)
            return embeds, grid

    @staticmethod
    def _cache_key(
        image: Union[np.ndarray, bytes, str],
        min_tokens: Optional[int],
        max_tokens: Optional[int],
    ) -> str:
        h = hashlib.sha256()
        if isinstance(image, str):
            h.update(image.encode("utf-8"))
        elif isinstance(image, (bytes, bytearray)):
            h.update(image)
        else:
            h.update(str(image.shape).encode())
            h.update(np.ascontiguousarray(image).tobytes())
        h.update(f":{min_tokens}:{max_tokens}".encode())
        return h.hexdigest()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "loaded": self._encoder is not None,
                "borrowed_vram_bytes": self._borrowed_vram_bytes,
                "vram_budget_bytes": self.vram_budget_bytes,
                "idle_timeout_s": self.idle_timeout_s,
                "load_count": self._load_count,
                "unload_count": self._unload_count,
                "encoded_images": self._encoded_images,
                "cache_hits": self._cache_hits,
                "cache_entries": len(self._cache),
            }
