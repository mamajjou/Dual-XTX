"""Offline RDNA3 (gfx1100) HIP-C++ -> LLVM IR compiler, ISA/ELF verifier, and TinyGrad Ops.PROGRAM helpers.

All compilation and verification runs 100% offline on CPU using ROCm clang and TinyGrad's AMDLLVMCompiler
without touching /dev/kfd, /dev/dri, or any GPU device.
"""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
import functools
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Optional, Sequence, Tuple, Union

from tinygrad import Tensor, dtypes
from tinygrad.device import Buffer, BufferSpec, BufferStorage
from tinygrad.dtype import DType
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import KernelInfo, Ops, UOp


DEFAULT_ARCH = "gfx1100"
SUPPORTED_AMD_RELOCS = frozenset({5, 10, 11})
MAX_LDS_BYTES = 65536
IR_CACHE_DIR = pathlib.Path(os.environ.get("FLASH_NEXT_IR_CACHE", str(pathlib.Path.home() / ".cache" / "flash_next_ir")))

_ARCH_CACHE: dict[str, str] = {}


def resolve_clang(clang: Optional[str] = None) -> str:
  """Locate ROCm clang for offline gfx1100 HIP compilation."""
  candidates = [
    clang,
    os.environ.get("FLASH_NEXT_CLANG"),
    os.environ.get("AMD_GEMV_CLANG"),
    "/opt/rocm/llvm/bin/clang",
    shutil.which("clang"),
  ]
  for c in candidates:
    if c and pathlib.Path(c).exists():
      return c
  raise FileNotFoundError("Could not locate clang (checked /opt/rocm/llvm/bin/clang and PATH)")


def get_device_arch(device: str) -> str:
  """Return GPU target arch string (e.g. 'gfx1100') without probing GPUs when on CPU."""
  if (a := _ARCH_CACHE.get(device)) is not None:
    return a
  if "AMD" in device and os.environ.get("DEV", "") != "CPU":
    try:
      from tinygrad.device import Device
      a = Device[device].renderer.target.arch.split(":")[0]
    except Exception:
      a = DEFAULT_ARCH
  else:
    a = DEFAULT_ARCH
  _ARCH_CACHE[device] = a
  return a


def strip_hip_ir_globals(ir: str) -> str:
  """Strip @__hip_cuid_* and @llvm.compiler.used so TinyGrad's AMD ELF loader sees clean sections."""
  ir = re.sub(r"^@__hip_cuid_\w+ = .*$\n", "", ir, flags=re.M)
  ir = re.sub(r"^@llvm\.compiler\.used = .*$\n", "", ir, flags=re.M)
  return ir


@functools.lru_cache(maxsize=None)
def hip_to_llvm_ir(src: str, arch: str = DEFAULT_ARCH, clang: Optional[str] = None) -> str:
  """Compile HIP-C++ device code to stripped LLVM IR text with content-hash disk caching."""
  clang_bin = resolve_clang(clang)
  IR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
  h = hashlib.sha256(f"{arch}\n{clang_bin}\n{src}".encode("utf-8")).hexdigest()[:24]
  ll_path = IR_CACHE_DIR / f"{h}.ll"
  if not ll_path.exists() or ll_path.stat().st_size == 0:
    hip_path = IR_CACHE_DIR / f"{h}.hip"
    tmp_ll = IR_CACHE_DIR / f"{h}.{os.getpid()}.tmp.ll"
    hip_path.write_text(src, encoding="utf-8")
    r = subprocess.run(
      [
        clang_bin, "-x", "hip", "--offload-device-only", f"--offload-arch={arch}",
        "-nogpulib", "-nogpuinc", "-O3", "-S", "-emit-llvm",
        "-o", str(tmp_ll), str(hip_path),
      ],
      capture_output=True, text=True,
    )
    if r.returncode != 0:
      if tmp_ll.exists():
        tmp_ll.unlink(missing_ok=True)
      numbered = "\n".join(f"{i + 1:4d} {line}" for i, line in enumerate(src.splitlines()))
      raise RuntimeError(f"clang HIP->LLVM-IR failed ({arch}):\n{r.stderr}\n--- source ---\n{numbered}")
    tmp_ll.replace(ll_path)
  return strip_hip_ir_globals(ll_path.read_text(encoding="utf-8"))


def _normalize_dims(dims: Union[int, Tuple[int, ...]]) -> Tuple[int, ...]:
  if isinstance(dims, int):
    return (dims,)
  t = tuple(int(x) for x in dims)
  if not (1 <= len(t) <= 3):
    raise ValueError(f"Expected 1..3 grid/block dimensions, got {dims}")
  return t


def make_program_fxn(
  name: str,
  src: str,
  grid: Union[int, Tuple[int, ...]],
  block: Union[int, Tuple[int, ...]],
  est: Optional[Estimates] = None,
  arch: str = DEFAULT_ARCH,
) -> Callable[..., UOp]:
  """Build a TinyGrad Tensor.custom_kernel callback returning a UOp(Ops.PROGRAM, ...).

  Supports 1D, 2D, and 3D grid/block dimensions (gidx0..2, lidx0..2) and @TinyJit capture.
  """
  ir = hip_to_llvm_ir(src, arch=arch)
  gdims = _normalize_dims(grid)
  bdims = _normalize_dims(block)
  estimates = est if est is not None else Estimates()

  def fxn(*params: UOp) -> UOp:
    specials = [UOp.special(g, f"gidx{i}") for i, g in enumerate(gdims)]
    specials += [UOp.special(b, f"lidx{i}") for i, b in enumerate(bdims)]
    sink = UOp.sink(*specials, *params, arg=KernelInfo(name=name, estimates=estimates))
    return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=()), UOp(Ops.SOURCE, arg=ir)))

  return fxn


def make_gtt_alias_uop(
  va: int,
  nbytes: int,
  device: str,
  dtype: DType = dtypes.uint8,
) -> Buffer:
  """Create an isolated per-device alias Buffer bound via opaque=BufferStorage(buf=va).

  Note: AMDAllocator._alloc ignores BufferSpec(external_ptr=...) when allocating, so passing
  opaque=BufferStorage(buf=va) binds the exact existing GPU-mapped GTT VA without calling
  _alloc, and external_ptr=va prevents _free from freeing the shared mapping on GC.
  For @TinyJit + HCQ2 multi-GPU kernels, prefer make_gtt_va_table(vas, device) which passes
  raw u64 VAs in a per-card uint64 VRAM Tensor (proven zero-deadlock on dual-GPU AMD).
  """
  if nbytes <= 0 or (nbytes % dtype.itemsize) != 0:
    raise ValueError(f"nbytes={nbytes} must be a positive multiple of dtype.itemsize={dtype.itemsize}")
  numel = nbytes // dtype.itemsize
  return Buffer(
    device,
    numel,
    dtype,
    opaque=BufferStorage(buf=int(va)),
    options=BufferSpec(uncached=True, cpu_access=True, host=True, nolru=True, external_ptr=int(va)),
  )


def make_gtt_va_table(vas: Sequence[int], device: str) -> Tensor:
  """Create a per-card uint64[len(vas)] descriptor Tensor storing raw GTT mailbox VAs.

  Using an independent per-card VA table guarantees zero shared Buffer identities in HCQ2
  DepsTracker and stays 100% compatible with @TinyJit capture.
  """
  return Tensor([int(v) for v in vas], dtype=dtypes.uint64, device=device)


@dataclass(frozen=True)
class KernelInspection:
  """Offline AMDGPU ISA and ELF inspection results for a compiled gfx1100 kernel."""
  name: str
  arch: str
  vgprs: int
  sgprs: int
  lds_bytes: int
  scratch_bytes: int
  uses_flat_scratch: bool
  reloc_types: Tuple[int, ...]
  rodata_kd_at_zero: bool
  kernarg_size: int
  elf_bytes: int
  tinygrad_llvm_ok: bool
  isa_lines: int


def _parse_isa_metadata(asm_text: str, kernel_name: str) -> dict[str, Any]:
  """Extract VGPR, SGPR, LDS, scratch, and kernarg metadata for kernel_name from AMDGPU .s text."""
  # Prefer structured AMDHSA YAML metadata block if present for this kernel
  meta: dict[str, Any] = {}
  in_kernel_yaml = False
  for line in asm_text.splitlines():
    s = line.strip()
    if s.startswith("- .args:") or s.startswith(".name:"):
      if f".name:           {kernel_name}" in s or s.endswith(f" {kernel_name}"):
        in_kernel_yaml = True
    if in_kernel_yaml:
      if s.startswith("- .args:") and meta.get("yaml_seen"):
        break
      if s.startswith(".name:") and kernel_name in s:
        meta["yaml_seen"] = True
      for key in (
        ".vgpr_count", ".sgpr_count", ".group_segment_fixed_size",
        ".private_segment_fixed_size", ".kernarg_segment_size",
      ):
        if s.startswith(f"{key}:"):
          meta[key] = int(s.split(":", 1)[1].strip())

  # Also parse .amdhsa_kernel <name> directives as authoritative fallback / cross-check
  in_kd = False
  for line in asm_text.splitlines():
    s = line.strip()
    if s == f".amdhsa_kernel {kernel_name}":
      in_kd = True
      continue
    if in_kd:
      if s == ".end_amdhsa_kernel":
        break
      if s.startswith(".amdhsa_next_free_vgpr"):
        meta.setdefault(".vgpr_count", int(s.split()[-1]))
      elif s.startswith(".amdhsa_next_free_sgpr"):
        meta.setdefault(".sgpr_count", int(s.split()[-1]))
      elif s.startswith(".amdhsa_group_segment_fixed_size"):
        meta.setdefault(".group_segment_fixed_size", int(s.split()[-1]))
      elif s.startswith(".amdhsa_private_segment_fixed_size"):
        meta.setdefault(".private_segment_fixed_size", int(s.split()[-1]))
      elif s.startswith(".amdhsa_kernarg_size"):
        meta.setdefault(".kernarg_segment_size", int(s.split()[-1]))
    if s.startswith(f".set {kernel_name}.uses_flat_scratch,"):
      meta["uses_flat_scratch"] = bool(int(s.split(",", 1)[1].strip()))

  if ".vgpr_count" not in meta:
    raise RuntimeError(f"Could not find AMDGPU kernel '{kernel_name}' metadata in compiled ISA")
  return meta


def _inspect_elf_blob(elf_bytes: bytes, kernel_name: str) -> Tuple[Tuple[int, ...], bool, int, int]:
  """Verify ELF relocations and .rodata kernel descriptor using TinyGrad's own elf_loader."""
  from tinygrad.runtime.support.elf import elf_loader
  from tinygrad.runtime.autogen import amdgpu_kd, libc

  image, sections, relocs = elf_loader(elf_bytes)
  reloc_types = tuple(sorted({int(typ) for _, _, typ, _ in relocs}))

  rodata_sec = next((sh for sh in sections if sh.name == ".rodata"), None)
  if rodata_sec is None:
    raise RuntimeError(f"ELF for '{kernel_name}' missing .rodata section")

  # Verify <kernel_name>.kd symbol sits at offset 0 of .rodata (required by ops_amd.py:_amd_program_image!)
  rodata_idx = next(i for i, sh in enumerate(sections) if sh.name == ".rodata")
  symtab_sec = next((sh for sh in sections if sh.header.sh_type == libc.SHT_SYMTAB), None)
  strtab_sec = next((sh for sh in sections if sh.name == ".strtab"), None)
  kd_at_zero = False
  if symtab_sec is not None and strtab_sec is not None:
    nsym = symtab_sec.header.sh_size // symtab_sec.header.sh_entsize
    syms = (libc.Elf64_Sym * nsym).from_buffer_copy(symtab_sec.content)
    strtab = strtab_sec.content
    target_sym = f"{kernel_name}.kd".encode("utf-8")
    for sym in syms:
      end = strtab.find(b"\x00", sym.st_name)
      sname = strtab[sym.st_name:end]
      if sname == target_sym and sym.st_shndx == rodata_idx and sym.st_value == 0:
        kd_at_zero = True
        break

  kd_sz = ctypes.sizeof(amdgpu_kd.llvm_amdhsa_kernel_descriptor_t)
  desc = amdgpu_kd.llvm_amdhsa_kernel_descriptor_t.from_buffer_copy(
    bytes(image[rodata_sec.header.sh_addr:rodata_sec.header.sh_addr + kd_sz])
  )
  return reloc_types, kd_at_zero, int(desc.kernarg_size), int(desc.group_segment_fixed_size)


def compile_and_inspect_gfx1100(
  src: str,
  kernel_name: str,
  arch: str = DEFAULT_ARCH,
  clang: Optional[str] = None,
  verify_tinygrad_llvm: bool = True,
) -> KernelInspection:
  """Compile HIP-C++ source 100% offline on CPU to gfx1100 ISA + ELF and inspect resource usage.

  Checks:
    1. clang -x hip --offload-device-only --offload-arch=gfx1100 -nogpulib -nogpuinc -O3 -S
       -> VGPR count, SGPR count, LDS bytes, scratch_size (spills), uses_flat_scratch
    2. clang -target amdgcn-amd-amdhsa -mcpu=gfx1100 -c (ELF object from ISA)
       -> ELF section layout, relocation types, and <kernel_name>.kd at offset 0 of .rodata
    3. hip_to_llvm_ir -> TinyGrad AMDLLVMCompiler(arch).compile(ir) -> elf_loader
       -> Exact end-to-end verification of the runtime ops_amd.py ELF pipeline on CPU!
  """
  clang_bin = resolve_clang(clang)
  with tempfile.TemporaryDirectory(prefix="flash_next_inspect_") as td:
    td_path = pathlib.Path(td)
    hip_path = td_path / f"{kernel_name}.hip"
    s_path = td_path / f"{kernel_name}.s"
    o_path = td_path / f"{kernel_name}.o"
    hip_path.write_text(src, encoding="utf-8")

    # 1. HIP -> AMDGPU ISA (.s)
    r_s = subprocess.run(
      [
        clang_bin, "-x", "hip", "--offload-device-only", f"--offload-arch={arch}",
        "-nogpulib", "-nogpuinc", "-O3", "-S", "-o", str(s_path), str(hip_path),
      ],
      capture_output=True, text=True,
    )
    if r_s.returncode != 0:
      numbered = "\n".join(f"{i + 1:4d} {line}" for i, line in enumerate(src.splitlines()))
      raise RuntimeError(f"clang -S failed for {kernel_name}:\n{r_s.stderr}\n--- source ---\n{numbered}")

    asm_text = s_path.read_text(encoding="utf-8")
    meta = _parse_isa_metadata(asm_text, kernel_name)

    # 2. AMDGPU ISA (.s) -> ELF object (.o)
    r_o = subprocess.run(
      [clang_bin, "-target", "amdgcn-amd-amdhsa", f"-mcpu={arch}", "-c", "-o", str(o_path), str(s_path)],
      capture_output=True, text=True,
    )
    if r_o.returncode != 0:
      raise RuntimeError(f"clang -c (ISA->ELF) failed for {kernel_name}:\n{r_o.stderr}")
    clang_obj = o_path.read_bytes()
    reloc_clang, kd0_clang, kernarg_clang, lds_elf = _inspect_elf_blob(clang_obj, kernel_name)

    # 3. HIP -> LLVM IR -> TinyGrad AMDLLVMCompiler(arch) -> ELF object
    tinygrad_ok = False
    all_relocs = set(reloc_clang)
    kd0 = kd0_clang
    elf_size = len(clang_obj)
    if verify_tinygrad_llvm:
      ir = hip_to_llvm_ir(src, arch=arch, clang=clang_bin)
      from tinygrad.runtime.support.compiler_llvm import AMDLLVMCompiler
      tg_obj = AMDLLVMCompiler(arch).compile(ir)
      reloc_tg, kd0_tg, _, _ = _inspect_elf_blob(tg_obj, kernel_name)
      all_relocs.update(reloc_tg)
      kd0 = kd0 and kd0_tg
      elf_size = len(tg_obj)
      tinygrad_ok = True

    return KernelInspection(
      name=kernel_name,
      arch=arch,
      vgprs=int(meta[".vgpr_count"]),
      sgprs=int(meta[".sgpr_count"]),
      lds_bytes=max(int(meta.get(".group_segment_fixed_size", 0)), lds_elf),
      scratch_bytes=int(meta.get(".private_segment_fixed_size", 0)),
      uses_flat_scratch=bool(meta.get("uses_flat_scratch", False)),
      reloc_types=tuple(sorted(all_relocs)),
      rodata_kd_at_zero=kd0,
      kernarg_size=int(meta.get(".kernarg_segment_size", kernarg_clang)),
      elf_bytes=elf_size,
      tinygrad_llvm_ok=tinygrad_ok,
      isa_lines=len(asm_text.splitlines()),
    )


# -----------------------------------------------------------------------------
# Shared RDNA3 (gfx1100) Wave32 Device Prelude (-nogpulib -nogpuinc safe)
# -----------------------------------------------------------------------------

RDNA3_PRELUDE = r"""
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef short i16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long u64;
typedef long i64;
typedef _Float16 f16;

typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef i32 i32x2 __attribute__((ext_vector_type(2)));
typedef i32 i32x4 __attribute__((ext_vector_type(4)));
typedef i32 i32x8 __attribute__((ext_vector_type(8)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x2 __attribute__((ext_vector_type(2)));
typedef f16 f16x16 __attribute__((ext_vector_type(16)));
typedef short bf16x16 __attribute__((ext_vector_type(16)));

#define DEV static inline __attribute__((device, always_inline))
#define KERNEL(name, wg) \
  extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(wg, wg))) name
#define KERNEL_WPE(name, wg, min_wpe, max_wpe) \
  extern "C" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(wg, wg), amdgpu_waves_per_eu(min_wpe, max_wpe))) name

#define BAR() do { \
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); \
  __builtin_amdgcn_s_barrier(); \
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); \
} while (0)

// Thread / workgroup indexing (Wave32)
DEV u32 lane_id() { return __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)); }
DEV u32 wg_id()   { return __builtin_amdgcn_workgroup_id_x(); }
DEV u32 wg_id_y() { return __builtin_amdgcn_workgroup_id_y(); }
DEV u32 wg_id_z() { return __builtin_amdgcn_workgroup_id_z(); }
DEV u32 tid()     { return __builtin_amdgcn_workitem_id_x(); }

// INT8 dot4 intrinsics (v_dot4_i32_iu8)
DEV i32 dot4_ss(u32 a, u32 b, i32 c) { return __builtin_amdgcn_sudot4(true, (i32)a, true, (i32)b, c, false); }
DEV i32 dot4_us(u32 a, u32 b, i32 c) { return __builtin_amdgcn_sudot4(false, (i32)a, true, (i32)b, c, false); }
DEV i32 dot8_ss(u32x2 a, u32x2 b, i32 c) { return dot4_ss(a.y, b.y, dot4_ss(a.x, b.x, c)); }
DEV i32 dot16_ss(u32x4 q, u32x4 x) {
  i32 a = dot4_ss(q.x, x.x, 0);
  a = dot4_ss(q.y, x.y, a);
  a = dot4_ss(q.z, x.z, a);
  return dot4_ss(q.w, x.w, a);
}
DEV i32 dot16_us(u32x4 q, u32x4 x) {
  i32 a = dot4_us(q.x, x.x, 0);
  a = dot4_us(q.y, x.y, a);
  a = dot4_us(q.z, x.z, a);
  return dot4_us(q.w, x.w, a);
}

// Safe aligned dword load for u16 avoiding gfx1100 d16 partial-VGPR corruption hazard
DEV u32 ld_u16(const u8* p) {
  const u64 a = (u64)p;
  u32 v;
  __builtin_memcpy(&v, (const u8*)(a & ~3ull), 4);
  return (v >> ((a & 2ull) * 8u)) & 0xffffu;
}
DEV u32 ld_u8_safe(const u8* p) {
  const u64 a = (u64)p;
  u32 v;
  __builtin_memcpy(&v, (const u8*)(a & ~3ull), 4);
  return (v >> ((a & 3ull) * 8u)) & 0xffu;
}
DEV u32   ld_u32(const u8* p)   { u32 v;   __builtin_memcpy(&v, p, 4);  return v; }
DEV u32x2 ld_u32x2(const u8* p) { u32x2 v; __builtin_memcpy(&v, p, 8);  return v; }
DEV u32x4 ld_u32x4(const u8* p) { u32x4 v; __builtin_memcpy(&v, p, 16); return v; }
DEV f32x4 ld_f32x4(const float* p) { f32x4 v; __builtin_memcpy(&v, p, 16); return v; }
DEV void  st_f32x4(float* p, f32x4 v) { __builtin_memcpy(p, &v, 16); }

// Byte permute and Wave32 shuffles / reductions
DEV u32   v_perm_b32(u32 a, u32 b, u32 sel) { return __builtin_amdgcn_perm(a, b, sel); }
template <u32 M>
DEV u32   shfl_xor_c_u32(u32 v) { return (u32)__builtin_amdgcn_ds_swizzle((i32)v, (i32)(0x1fu | (M << 10))); }
template <u32 M>
DEV float shfl_xor_c_f32(float v) { return __builtin_bit_cast(float, shfl_xor_c_u32<M>(__builtin_bit_cast(u32, v))); }
template <u32 M>
DEV i32   shfl_xor_c_i32(i32 v) { return (i32)shfl_xor_c_u32<M>((u32)v); }
DEV u32   shfl_idx_u32(u32 v, u32 src_lane) { return (u32)__builtin_amdgcn_ds_bpermute((i32)(src_lane << 2), (i32)v); }
DEV float shfl_idx_f32(float v, u32 src_lane) { return __builtin_bit_cast(float, shfl_idx_u32(__builtin_bit_cast(u32, v), src_lane)); }
DEV u32   shfl_xor_u32(u32 v, u32 mask) { return shfl_idx_u32(v, lane_id() ^ mask); }
DEV float shfl_xor_f32(float v, u32 mask) { return shfl_idx_f32(v, lane_id() ^ mask); }
DEV i32   shfl_xor_i32(i32 v, u32 mask) { return (i32)shfl_idx_u32((u32)v, lane_id() ^ mask); }
DEV float read_lane_f32(float v, u32 l) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(i32, v), l)); }
DEV i32   read_lane_i32(i32 v, u32 l)   { return __builtin_amdgcn_readlane(v, l); }
DEV u32   read_lane_u32(u32 v, u32 l)   { return (u32)__builtin_amdgcn_readlane((i32)v, l); }

DEV float sub8_sum(float v) {
  v += shfl_xor_c_f32<4u>(v);
  v += shfl_xor_c_f32<2u>(v);
  v += shfl_xor_c_f32<1u>(v);
  return v;
}
DEV float sub16_sum(float v) {
  v += shfl_xor_c_f32<8u>(v);
  v += shfl_xor_c_f32<4u>(v);
  v += shfl_xor_c_f32<2u>(v);
  v += shfl_xor_c_f32<1u>(v);
  return v;
}
DEV float wave_sum(float v) {
  v += shfl_xor_c_f32<16u>(v);
  v += shfl_xor_c_f32<8u>(v);
  v += shfl_xor_c_f32<4u>(v);
  v += shfl_xor_c_f32<2u>(v);
  v += shfl_xor_c_f32<1u>(v);
  return v;
}
DEV float wave_max(float v) {
  v = __builtin_fmaxf(v, shfl_xor_c_f32<16u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<8u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<4u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<2u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<1u>(v));
  return v;
}

// FP16 / BF16 conversions
DEV float f16_to_f32(u32 h) { return (float)__builtin_bit_cast(f16, (u16)(h & 0xffffu)); }
DEV u16   f32_to_f16_bits(float v) { return __builtin_bit_cast(u16, (f16)v); }
DEV f16   f32_to_f16_clamped(float v) {
  if (!(v == v)) v = 0.0f;
  v = __builtin_fminf(__builtin_fmaxf(v, -65504.0f), 65504.0f);
  return (f16)v;
}
DEV u32 pack_f16x2(float a, float b) {
  f16x2 v = {(f16)a, (f16)b};
  return __builtin_bit_cast(u32, v);
}
DEV float bf16_to_f32(u32 h) { return __builtin_bit_cast(float, (h & 0xffffu) << 16); }
DEV u16 f32_to_bf16_bits(float x) {
  u32 bits = __builtin_bit_cast(u32, x);
  if ((bits & 0x7f800000u) == 0x7f800000u) return (u16)((bits >> 16) | ((bits & 0x007fffffu) ? 0x0040u : 0u));
  u32 lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return (u16)(bits >> 16);
}
DEV u32 pack_bf16x2(float a, float b) {
  return (u32)f32_to_bf16_bits(a) | ((u32)f32_to_bf16_bits(b) << 16);
}

// Fast math helpers
DEV float fast_expf(float x)    { return __builtin_expf(x); }
DEV float fast_sigmoid(float x) { return 1.0f / (1.0f + fast_expf(-x)); }
DEV float fast_silu(float x)    { return x * fast_sigmoid(x); }
DEV float fast_rsqrtf(float x)  { return 1.0f / __builtin_sqrtf(x); }
DEV float fast_rintf(float x)   { return __builtin_rintf(x); }
DEV bool  is_finite_f32(float x) { return (__builtin_bit_cast(u32, x) & 0x7f800000u) != 0x7f800000u; }

// RDNA3 Wave32 WMMA intrinsics (16x16x16)
DEV f32x8 wmma_f16_f32(f16x16 a, f16x16 b, f32x8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
DEV f32x8 wmma_bf16_f32(bf16x16 a, bf16x16 b, f32x8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
DEV i32x8 wmma_i8_i32(i32x4 a, i32x4 b, i32x8 c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
DEV float permlanex16_f32(float v) {
  i32 iv = __builtin_bit_cast(i32, v);
  return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xfedcba98u, false, false));
}

// 0-LDS Wave32 in-register normalized Walsh-Hadamard transform of length 128 (exact tq2_rdna3.cuh math)
DEV void fwht128_warp(float (&v)[4], u32 lane) {
#pragma clang fp contract(off)
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    float x = v[k];
    { const float a = shfl_xor_c_f32<1u>(x);  x = (lane & 1u)  ? (a - x) : (x + a); }
    { const float a = shfl_xor_c_f32<2u>(x);  x = (lane & 2u)  ? (a - x) : (x + a); }
    { const float a = shfl_xor_c_f32<4u>(x);  x = (lane & 4u)  ? (a - x) : (x + a); }
    { const float a = shfl_xor_c_f32<8u>(x);  x = (lane & 8u)  ? (a - x) : (x + a); }
    { const float a = shfl_xor_c_f32<16u>(x); x = (lane & 16u) ? (a - x) : (x + a); }
    v[k] = x;
  }
  {
    const float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
    v[0] = a0 + b0; v[1] = a0 - b0;
    v[2] = a1 + b1; v[3] = a1 - b1;
  }
  {
    const float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
    v[0] = a0 + b0; v[2] = a0 - b0;
    v[1] = a1 + b1; v[3] = a1 - b1;
  }
  const float kInvSqrt128 = 0.08838834764831844f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) v[k] *= kInvSqrt128;
}

// GGUF block_q8_1 (36 bytes: f16 d @ +0, f16 s @ +2, i8 qs[32] @ +4) store for one Wave32
DEV void q8_1_store_lane(float xi, u8* blk_ptr, u32 lane) {
  const float amax = wave_max(__builtin_fabsf(xi));
  const float sum  = wave_sum(xi);
  const float d    = amax / 127.0f;
  const i8 qv = (amax == 0.0f) ? (i8)0 : (i8)(i32)fast_rintf(xi / d);
  ((i8*)(blk_ptr + 4u))[lane] = qv;
  if (lane == 0u) {
    const u32 ds = pack_f16x2(d, sum);
    __builtin_memcpy(blk_ptr, &ds, 4);
  }
}

// Coherent uncached GTT host-memory primitives (lock-free, ZERO 64-bit PCIe atomics for X570 x4!)
DEV u64  realtime_clock64() { return __builtin_readsteadycounter(); }
DEV void sys_fence_release() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, ""); }
DEV void sys_fence_acquire() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); }
DEV void dev_fence_release() { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); }
DEV void dev_fence_acquire() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }

DEV u32  ld_u32_volatile(const u32* p) { return *(const volatile u32*)p; }
DEV void st_u32_volatile(u32* p, u32 v) { *(volatile u32*)p = v; }
DEV u64   ld_u64_volatile(const u64* p) { return *(const volatile u64*)p; }
DEV void  st_u64_volatile(u64* p, u64 v) { *(volatile u64*)p = v; }
DEV u32x4 ld_u32x4_volatile(const u32x4* p) { return *(const volatile u32x4*)p; }
DEV void  st_u32x4_volatile(u32x4* p, u32x4 v) { *(volatile u32x4*)p = v; }

// Device-local 32-bit atomic add (safe in GDDR6 VRAM; NEVER call on PCIe GTT host memory!)
DEV u32 dev_atomic_add_u32(u32* p, u32 v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }
DEV u32 dev_atomic_or_u32(u32* p, u32 v)  { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
"""
