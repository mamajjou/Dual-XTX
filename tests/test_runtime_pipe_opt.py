"""CPU-only unit tests for runtime_pipe optimizations:

1. Ping-pong double-buffered prefill JIT (`flash_next/prefill_jit.py`)
2. Multi-stream `BatchedDecodeExecutor` alongside `hybrid_dflash2` for `B >= 2`
   and `B=1 <-> B>=2` state transitions (`flash_next/engine.py`, `flash_next/scheduler.py`)
3. Batched Radix restore (`_scatter_full_gdn_state`, `restore_from_checkpoint`)
4. Startup warmup (`want_taps=False`, Radix-collision-free) & tightened GPU watchdog (`flash_next/cli.py`)
5. Package-wide syntax & import verification (`flash_next/**/*.py`)
"""
from __future__ import annotations

import ast
import importlib
import os
import pathlib
import sys
import types
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np

os.environ.setdefault("DEV", "CPU")
os.environ.setdefault("PARALLEL", "0")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
try:
    import tinygrad  # noqa: F401
except ImportError:
    _TG_DIR = "/home/mamajjou/turboqwen/tinygrad"
    if os.path.isdir(_TG_DIR) and _TG_DIR not in sys.path:
        sys.path.insert(0, _TG_DIR)

from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.device import Buffer
from tinygrad.engine.realize import Estimates
from tinygrad.uop.ops import KernelInfo, Ops, UOp

import flash_next.cli as flash_cli
from flash_next.config import DrafterConfig, EngineConfig, ModelConfig, ShardingSpec
from flash_next.drafters import build_drafter
from flash_next.drafters.base import DraftProposal, VerifyOutcome
from flash_next.drafters.dflash2 import DFlash2Drafter, DFlash2ModelWeights
from flash_next.drafters.suffix import HybridDrafter, SuffixDrafter
from flash_next.engine import (
    AMDTwoTierKVBacking,
    FlashNextEngine,
    GTTMailboxCluster,
    SequenceSlotState,
)
from flash_next.kv.paged_pool import KVCodecSpec, PagedKVPool
from flash_next.kv.radix_cache import RadixPrefixCache, RecurrentCheckpoint
from flash_next.loaders.gguf import (
    GGML_BF16,
    GGML_F32,
    GGML_Q8_0,
    GGML_TQ2_0,
    DeviceWeightShard,
    HadamardSpec,
    TensorShardPlan,
    prod,
)
from flash_next.prefill_jit import PrefillJitExecutor, _as_flat_realized, _bump_tag_inplace
from flash_next.reference import ReferenceFlashNextModel, scaled_test_config
from flash_next.scheduler import ContinuousBatchScheduler, SamplingParams, StepControl


def _build_dummy_gfx1100_shard(mcfg: ModelConfig, rank: int, tp_size: int) -> DeviceWeightShard:
    """Construct a gfx1100-geometry DeviceWeightShard backed by CPU sub-buffers."""
    spec = ShardingSpec.for_rank(mcfg, rank, tp_size=tp_size)
    v_l = spec.vocab_hi - spec.vocab_lo
    h_k_l = len(spec.gdn_k_heads)
    h_v_l = len(spec.gdn_v_heads)
    c_l = (2 * h_k_l + h_v_l) * mcfg.ssm_state_size
    v_dim_l = h_v_l * mcfg.ssm_state_size
    q_h_l = len(spec.qsa_q_heads)
    kv_h_l = len(spec.qsa_kv_heads)
    sh_l = spec.shexp_hi - spec.shexp_lo
    exp_l = spec.expert_hi - spec.expert_lo

    def q8_nb(rows: int, k: int) -> int:
        return rows * (k // 32) * 34

    def f32_nb(shape: Tuple[int, ...]) -> int:
        return prod(shape) * 4

    def bf16_nb(shape: Tuple[int, ...]) -> int:
        return prod(shape) * 2

    specs_list: List[Tuple[str, Tuple[int, ...], int, int, bool]] = []

    def add(name: str, shape: Tuple[int, ...], gt: int, nb: int, is_pk: bool = False) -> None:
        specs_list.append((name, shape, gt, nb, is_pk))

    add("token_embd.weight", (v_l, mcfg.n_embd), GGML_Q8_0, q8_nb(v_l, mcfg.n_embd), True)
    add("output_hc_norm.weight", (mcfg.hc_dim,), GGML_F32, f32_nb((mcfg.hc_dim,)))
    add("output_hc_down.weight", (mcfg.hc_lr, mcfg.hc_dim), GGML_Q8_0, q8_nb(mcfg.hc_lr, mcfg.hc_dim), True)
    add("output_hc_up.weight", (mcfg.hc_dim, mcfg.hc_lr), GGML_Q8_0, q8_nb(mcfg.hc_dim, mcfg.hc_lr), True)
    add("output.weight", (v_l, mcfg.n_embd), GGML_Q8_0, q8_nb(v_l, mcfg.n_embd), True)
    ple_p = f"blk.{mcfg.ple_layer}"
    add(f"{ple_p}.ple_key.weight", (mcfg.hc_dim, mcfg.n_embd), GGML_Q8_0, q8_nb(mcfg.hc_dim, mcfg.n_embd), True)
    add(f"{ple_p}.ple_value.weight", (mcfg.n_embd, mcfg.n_embd), GGML_Q8_0, q8_nb(mcfg.n_embd, mcfg.n_embd), True)
    add(f"{ple_p}.ple_norm_key.weight", (mcfg.n_embd,), GGML_F32, f32_nb((mcfg.n_embd,)))
    add(f"{ple_p}.ple_norm_query.weight", (mcfg.n_embd,), GGML_F32, f32_nb((mcfg.n_embd,)))
    add(f"{ple_p}.ple_norm_conv.weight", (mcfg.n_embd,), GGML_F32, f32_nb((mcfg.n_embd,)))
    add(f"{ple_p}.ple_conv1d.weight", (mcfg.hc_dim, 4), GGML_F32, f32_nb((mcfg.hc_dim, 4)))

    for l in range(mcfg.n_layers):
        p = f"blk.{l}"
        add(f"{p}.hc_attn_norm.weight", (mcfg.hc_dim,), GGML_F32, f32_nb((mcfg.hc_dim,)))
        add(f"{p}.hc_attn_down.weight", (mcfg.hc_lr, mcfg.hc_dim), GGML_Q8_0, q8_nb(mcfg.hc_lr, mcfg.hc_dim), True)
        add(f"{p}.hc_attn_up.weight", (mcfg.hc_dim, mcfg.hc_lr), GGML_Q8_0, q8_nb(mcfg.hc_dim, mcfg.hc_lr), True)
        add(f"{p}.hc_attn_inject.weight", (mcfg.hc, mcfg.hc_lr), GGML_Q8_0, q8_nb(mcfg.hc, mcfg.hc_lr), True)
        if mcfg.is_qsa(l):
            add(f"{p}.attn_q.weight", (q_h_l * 2 * mcfg.head_dim, mcfg.n_embd), GGML_Q8_0, q8_nb(q_h_l * 2 * mcfg.head_dim, mcfg.n_embd), True)
            add(f"{p}.attn_k.weight", (kv_h_l * mcfg.head_dim, mcfg.n_embd), GGML_Q8_0, q8_nb(kv_h_l * mcfg.head_dim, mcfg.n_embd), True)
            add(f"{p}.attn_v.weight", (kv_h_l * mcfg.head_dim, mcfg.n_embd), GGML_Q8_0, q8_nb(kv_h_l * mcfg.head_dim, mcfg.n_embd), True)
            add(f"{p}.attn_output.weight", (mcfg.n_embd, q_h_l * mcfg.head_dim), GGML_Q8_0, q8_nb(mcfg.n_embd, q_h_l * mcfg.head_dim), True)
            add(f"{p}.attn_q_norm.weight", (mcfg.head_dim,), GGML_F32, f32_nb((mcfg.head_dim,)))
            add(f"{p}.attn_k_norm.weight", (mcfg.head_dim,), GGML_F32, f32_nb((mcfg.head_dim,)))
            add(f"{p}.indexer.k_proj.weight", (mcfg.idx_key_dim, mcfg.n_embd), GGML_BF16, bf16_nb((mcfg.idx_key_dim, mcfg.n_embd)))
            add(f"{p}.indexer.q_proj.weight", (mcfg.idx_q_heads * mcfg.idx_key_dim, mcfg.n_embd), GGML_BF16, bf16_nb((mcfg.idx_q_heads * mcfg.idx_key_dim, mcfg.n_embd)))
            add(f"{p}.indexer.k_norm.weight", (mcfg.idx_key_dim,), GGML_F32, f32_nb((mcfg.idx_key_dim,)))
            add(f"{p}.indexer.q_norm.weight", (mcfg.idx_key_dim,), GGML_F32, f32_nb((mcfg.idx_key_dim,)))
        else:
            add(f"{p}.attn_qkv.weight", (c_l, mcfg.n_embd), GGML_Q8_0, q8_nb(c_l, mcfg.n_embd), True)
            add(f"{p}.attn_gate.weight", (v_dim_l, mcfg.n_embd), GGML_Q8_0, q8_nb(v_dim_l, mcfg.n_embd), True)
            add(f"{p}.ssm_alpha.weight", (h_v_l, mcfg.n_embd), GGML_Q8_0, q8_nb(h_v_l, mcfg.n_embd), True)
            add(f"{p}.ssm_beta.weight", (h_v_l, mcfg.n_embd), GGML_Q8_0, q8_nb(h_v_l, mcfg.n_embd), True)
            add(f"{p}.ssm_conv1d.weight", (c_l, mcfg.ssm_d_conv), GGML_F32, f32_nb((c_l, mcfg.ssm_d_conv)))
            add(f"{p}.ssm_dt.bias", (h_v_l,), GGML_F32, f32_nb((h_v_l,)))
            add(f"{p}.ssm_a", (h_v_l,), GGML_F32, f32_nb((h_v_l,)))
            add(f"{p}.ssm_norm.weight", (mcfg.ssm_state_size,), GGML_F32, f32_nb((mcfg.ssm_state_size,)))
            add(f"{p}.ssm_out.weight", (mcfg.n_embd, v_dim_l), GGML_Q8_0, q8_nb(mcfg.n_embd, v_dim_l), True)
        add(f"{p}.hc_ffn_norm.weight", (mcfg.hc_dim,), GGML_F32, f32_nb((mcfg.hc_dim,)))
        add(f"{p}.hc_ffn_down.weight", (mcfg.hc_lr, mcfg.hc_dim), GGML_Q8_0, q8_nb(mcfg.hc_lr, mcfg.hc_dim), True)
        add(f"{p}.hc_ffn_up.weight", (mcfg.hc_dim, mcfg.hc_lr), GGML_Q8_0, q8_nb(mcfg.hc_dim, mcfg.hc_lr), True)
        add(f"{p}.hc_ffn_inject.weight", (mcfg.hc, mcfg.hc_lr), GGML_Q8_0, q8_nb(mcfg.hc, mcfg.hc_lr), True)
        add(f"{p}.ffn_gate_inp.weight", (mcfg.n_expert, mcfg.n_embd), GGML_F32, f32_nb((mcfg.n_expert, mcfg.n_embd)))
        add(f"{p}.ffn_gate_inp_shexp.weight", (mcfg.n_embd,), GGML_F32, f32_nb((mcfg.n_embd,)))
        add(f"{p}.ffn_gate_shexp.weight", (sh_l, mcfg.n_embd), GGML_Q8_0, q8_nb(sh_l, mcfg.n_embd), True)
        add(f"{p}.ffn_up_shexp.weight", (sh_l, mcfg.n_embd), GGML_Q8_0, q8_nb(sh_l, mcfg.n_embd), True)
        add(f"{p}.ffn_down_shexp.weight", (mcfg.n_embd, sh_l), GGML_Q8_0, q8_nb(mcfg.n_embd, sh_l), True)
        add(f"{p}.experts_tq2_t", (exp_l * mcfg.expert_blob_bytes,), GGML_TQ2_0, exp_l * mcfg.expert_blob_bytes, True)

    max_single = max(x[3] for x in specs_list)
    base_size = max_single + len(specs_list) * 256 + 4096
    base_buf = Buffer("CPU", base_size, dtypes.uint8).allocate()
    plans: Dict[str, TensorShardPlan] = {}
    views: Dict[str, Tuple[Any, int, TensorShardPlan, bool]] = {}
    for idx, (name, shape, gt, nb, is_pk) in enumerate(specs_list):
        plan = TensorShardPlan(
            name=name,
            source="test",
            full_shape=shape,
            shard_shape=shape,
            src_ggml_type=gt,
            dst_ggml_type=gt,
            file_offset=0,
            slice_kind="full",
            nbytes=nb,
        )
        plans[name] = plan
        views[name] = (base_buf, idx * 256, plan, is_pk)
    return DeviceWeightShard(rank, tp_size, "CPU", plans, [base_buf], views, base_size)


class TestPackageSyntaxAndImports(unittest.TestCase):
    def test_all_flash_next_python_files_parse_and_key_modules_import(self) -> None:
        pkg_dir = REPO_ROOT / "flash_next"
        py_files = sorted(pkg_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(path))
            compile(source, str(path), "exec")

        for mod_name in (
            "flash_next",
            "flash_next.config",
            "flash_next.interfaces",
            "flash_next.prefill_jit",
            "flash_next.engine",
            "flash_next.scheduler",
            "flash_next.cli",
            "flash_next.batched_decode",
            "flash_next.server",
            "flash_next.drafters",
        ):
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)


class TestPingPongPrefillJitCPU(unittest.TestCase):
    def test_ping_pong_r_work_isolation_and_exact_48l_cpu_execution(self) -> None:
        """Real DEV=CPU 48-layer @TinyJit ping-pong execution verifying r_in/r_out isolation & parity."""
        n_layers = 48
        qsa_layers = {l for l in range(n_layers) if (l + 1) % 4 == 0}
        gdn_layers = [l for l in range(n_layers) if l not in qsa_layers]
        T, HC, D, V_HALF = 4, 4, 16, 12

        def write_r_fxn(n: int):
            src = f"""
void k_write_r_pp(float * restrict r, const float * restrict bo, const float * restrict inj) {{
  for (int i = 0; i < {n}; i++) r[i] += bo[i % {D}] * inj[i / {D}];
}}
"""
            return lambda *p: UOp(
                Ops.PROGRAM,
                src=(
                    UOp.sink(*p, arg=KernelInfo(name="k_write_r_pp", estimates=Estimates(n, n * 8))),
                    UOp(Ops.LINEAR, src=()),
                    UOp(Ops.SOURCE, arg=src),
                ),
            )

        def kv_append_fxn(n: int):
            src = f"""
void k_kv_app_pp(float * restrict y, float * restrict kv, const float * restrict w) {{
  for (int i = 0; i < {n}; i++) {{
    kv[i] = kv[i] * 0.5f + w[i];
    y[i] = kv[i];
  }}
}}
"""
            return lambda *p: UOp(
                Ops.PROGRAM,
                src=(
                    UOp.sink(*p, arg=KernelInfo(name="k_kv_app_pp", estimates=Estimates(n, n * 8))),
                    UOp(Ops.LINEAR, src=()),
                    UOp(Ops.SOURCE, arg=src),
                ),
            )

        def gdn_state_fxn(n: int):
            src = f"""
void k_gdn_st_pp(float * restrict out, float * restrict st, const float * restrict w) {{
  for (int i = 0; i < {n}; i++) {{
    st[i] = st[i] * 0.75f + w[i];
    out[i] = st[i];
  }}
}}
"""
            return lambda *p: UOp(
                Ops.PROGRAM,
                src=(
                    UOp.sink(*p, arg=KernelInfo(name="k_gdn_st_pp", estimates=Estimates(n, n * 8))),
                    UOp(Ops.LINEAR, src=()),
                    UOp(Ops.SOURCE, arg=src),
                ),
            )

        rng = np.random.default_rng(2026)
        w_np = rng.uniform(-0.25, 0.25, size=(n_layers, D)).astype(np.float32)
        w_arena = Tensor(w_np.reshape(-1), dtype=dtypes.float32, device="CPU").realize()
        w_views = [
            _as_flat_realized(Tensor(UOp.from_buffer(Buffer("CPU", D, dtypes.float32, base=w_arena.uop.base.buffer, offset=l * D * 4))).reshape(D,))[0]
            for l in range(n_layers)
        ]

        kv_arena = Tensor.zeros(len(qsa_layers), D, dtype=dtypes.float32, device="CPU").realize()
        kv_views = [
            _as_flat_realized(Tensor(UOp.from_buffer(Buffer("CPU", D, dtypes.float32, base=kv_arena.uop.base.buffer, offset=qo * D * 4))))[0]
            for qo in range(len(qsa_layers))
        ]

        emb_np = rng.uniform(-0.5, 0.5, size=(V_HALF, D)).astype(np.float32)
        emb_w = Tensor(emb_np, dtype=dtypes.float32, device="CPU").realize().reshape(-1)
        out_np = rng.uniform(-0.5, 0.5, size=(V_HALF, D)).astype(np.float32)
        out_w = Tensor(out_np, dtype=dtypes.float32, device="CPU").realize().reshape(-1)

        r_work_pair = [
            Tensor.zeros(T * HC * D, dtype=dtypes.float32, device="CPU").realize(),
            Tensor.zeros(T * HC * D, dtype=dtypes.float32, device="CPU").realize(),
        ]
        gdn_st = [Tensor.zeros(D, dtype=dtypes.float32, device="CPU").realize() for _ in gdn_layers]
        gdn_cv = [Tensor.zeros(D, dtype=dtypes.float32, device="CPU").realize() for _ in gdn_layers]
        tag_buf = Tensor.zeros(1, dtype=dtypes.uint32, device="CPU").realize()
        toks_d = Tensor.zeros(T, dtype=dtypes.int32, device="CPU").realize()
        lm_v_out = Tensor.zeros(1, dtype=dtypes.float32, device="CPU").realize()
        lm_i_out = Tensor.zeros(1, dtype=dtypes.int32, device="CPU").realize()

        gdn_jits: Dict[int, Any] = {}
        qsa_jits: Dict[int, Any] = {}

        @TinyJit
        def pro_jit(rw0: Tensor, ew: Tensor, tk: Tensor, tb: Tensor) -> None:
            emb = ew.reshape(V_HALF, D)[tk].reshape(T, 1, D).expand(T, HC, D).reshape(-1)
            Tensor.realize(rw0.assign(emb), _bump_tag_inplace(tb))

        def get_gdn_jit(parity: int):
            p_idx = parity & 1
            if p_idx not in gdn_jits:
                @TinyJit
                def _j(rin: Tensor, rout: Tensor, st: Tensor, cv: Tensor, w: Tensor, tb: Tensor) -> None:
                    cv_upd = cv.assign(cv * 0.5 + w)
                    y_st = Tensor.empty(D, dtype=dtypes.float32, device="CPU")
                    outs_st = y_st.custom_kernel(st.reshape(-1), w.reshape(-1), fxn=gdn_state_fxn(D))
                    bo1 = outs_st[0] * 0.25 + cv_upd * 0.25
                    inj = Tensor.ones(T * HC, dtype=dtypes.float32, device="CPU")
                    r_seed = rout.assign(rin)
                    r_mid = r_seed.custom_kernel(bo1.reshape(-1), inj, fxn=write_r_fxn(T * HC * D))[0]
                    bo2 = r_mid.reshape(T, HC, D).mean(axis=1).mean(axis=0) * w
                    r_end = r_mid.custom_kernel(bo2.reshape(-1), inj, fxn=write_r_fxn(T * HC * D))[0]
                    Tensor.realize(r_end, outs_st[1], cv_upd, _bump_tag_inplace(tb))
                gdn_jits[p_idx] = _j
            return gdn_jits[p_idx]

        def get_qsa_jit(parity: int):
            p_idx = parity & 1
            if p_idx not in qsa_jits:
                @TinyJit
                def _q(rin: Tensor, rout: Tensor, kv: Tensor, w: Tensor, tb: Tensor) -> None:
                    y_kv = Tensor.empty(D, dtype=dtypes.float32, device="CPU")
                    outs_kv = y_kv.custom_kernel(kv.reshape(-1), w.reshape(-1), fxn=kv_append_fxn(D))
                    inj = Tensor.ones(T * HC, dtype=dtypes.float32, device="CPU") * 0.5
                    r_seed = rout.assign(rin)
                    r_mid = r_seed.custom_kernel(outs_kv[0].reshape(-1), inj, fxn=write_r_fxn(T * HC * D))[0]
                    bo2 = r_mid.reshape(T, HC, D).mean(axis=(0, 1))
                    r_end = r_mid.custom_kernel(bo2.reshape(-1), inj, fxn=write_r_fxn(T * HC * D))[0]
                    Tensor.realize(r_end, outs_kv[1], _bump_tag_inplace(tb))
                qsa_jits[p_idx] = _q
            return qsa_jits[p_idx]

        @TinyJit
        def epi_jit(rw: Tensor, ow: Tensor, lv: Tensor, li: Tensor, tb: Tensor) -> None:
            last = rw.reshape(T, HC, D)[T - 1].mean(axis=0)
            logits = (ow.reshape(V_HALF, D) @ last.reshape(D, 1)).reshape(V_HALF)
            Tensor.realize(
                lv.assign(logits.max().reshape(1)),
                li.assign(logits.argmax().reshape(1).cast(dtypes.int32)),
                _bump_tag_inplace(tb),
            )

        # Reference NumPy trace
        ref_gdn_st = [np.zeros(D, dtype=np.float32) for _ in gdn_layers]
        ref_gdn_cv = [np.zeros(D, dtype=np.float32) for _ in gdn_layers]
        ref_kv = [np.zeros(D, dtype=np.float32) for _ in qsa_layers]

        def run_ref(tok_ids: List[int]) -> Tuple[np.ndarray, int]:
            rw = np.broadcast_to(emb_np[tok_ids][:, None, :], (T, HC, D)).copy()
            go, qo = 0, 0
            for l in range(n_layers):
                if l in qsa_layers:
                    ref_kv[qo] = ref_kv[qo] * np.float32(0.5) + w_np[l]
                    rw = rw + (ref_kv[qo] * np.float32(0.5))[None, None, :]
                    bo2 = rw.mean(axis=(0, 1))
                    rw = rw + (bo2 * np.float32(0.5))[None, None, :]
                    qo += 1
                else:
                    ref_gdn_cv[go] = ref_gdn_cv[go] * np.float32(0.5) + w_np[l]
                    ref_gdn_st[go] = ref_gdn_st[go] * np.float32(0.75) + w_np[l]
                    bo1 = ref_gdn_st[go] * np.float32(0.25) + ref_gdn_cv[go] * np.float32(0.25)
                    rw = rw + bo1[None, None, :]
                    bo2 = rw.mean(axis=1).mean(axis=0) * w_np[l]
                    rw = rw + bo2[None, None, :]
                    go += 1
            last = rw[-1].mean(axis=0)
            logits = out_np @ last
            return logits.max(keepdims=True), int(np.argmax(logits))

        for ch_idx, toks in enumerate([[1, 5, 3, 7], [2, 9, 0, 4]]):
            toks_d.assign(Tensor(np.asarray(toks, dtype=np.int32), dtype=dtypes.int32, device="CPU")).realize()
            pro_jit(r_work_pair[0], emb_w, toks_d, tag_buf)
            go, qo = 0, 0
            for l in range(n_layers):
                r_in = r_work_pair[l & 1]
                r_out = r_work_pair[(l + 1) & 1]
                r_in_before = r_in.numpy().copy()
                if l in qsa_layers:
                    get_qsa_jit(qo)(r_in, r_out, kv_views[qo], w_views[l], tag_buf)
                    qo += 1
                else:
                    get_gdn_jit(go)(r_in, r_out, gdn_st[go], gdn_cv[go], w_views[l], tag_buf)
                    go += 1
                # Verify r_in stayed strictly read-only while r_out changed
                np.testing.assert_array_equal(r_in.numpy(), r_in_before)
            epi_jit(r_work_pair[n_layers & 1], out_w, lm_v_out, lm_i_out, tag_buf)

            ref_v, ref_i = run_ref(toks)
            np.testing.assert_allclose(lm_v_out.numpy(), ref_v, atol=1e-5, rtol=1e-5)
            self.assertEqual(int(lm_i_out.numpy()[0]), ref_i)
            self.assertEqual(int(tag_buf.numpy()[0]), (ch_idx + 1) * 50)

        self.assertEqual(len(gdn_jits), 2)
        self.assertEqual(len(qsa_jits), 2)
        for p_idx in (0, 1):
            self.assertIsNotNone(gdn_jits[p_idx].captured)
            self.assertEqual(gdn_jits[p_idx].cnt, 18 * 2)
            self.assertIsNotNone(qsa_jits[p_idx].captured)
            self.assertEqual(qsa_jits[p_idx].cnt, 6 * 2)

    def test_prefill_jit_ping_pong_48l_capture_replay_and_disjoint_buffers(self) -> None:
        """Full 48L gfx1100-geometry PrefillJitExecutor ping-pong capture/replay across k8v4/t3tcq, tp=1/2."""
        mcfg = ModelConfig()
        noop_compile = lambda linear, **kw: linear
        noop_link = lambda linear, **kw: linear
        noop_run = lambda *a, **kw: None

        with patch("tinygrad.engine.jit.compile_linear", noop_compile), \
             patch("tinygrad.engine.jit.link_linear", noop_link), \
             patch("tinygrad.engine.jit.run_linear", noop_run), \
             patch("tinygrad.engine.realize.compile_linear", noop_compile), \
             patch("tinygrad.engine.realize.link_linear", noop_link), \
             patch("tinygrad.engine.realize.run_linear", noop_run), \
             patch("tinygrad.tensor.run_linear", noop_run):
            for tp_size, codec, greedy, use_mtp in [
                (2, "k8v4", False, False),
                (2, "t3tcq", True, True),
                (1, "k8v4", False, False),
            ]:
                cfg = EngineConfig()
                cfg.model = mcfg
                cfg.kv.codec = codec
                cfg.kv.max_context = 40960
                kv_spec = KVCodecSpec.from_configs(mcfg, cfg.kv, tp_size=tp_size)
                shards = [_build_dummy_gfx1100_shard(mcfg, r, tp_size) for r in range(tp_size)]
                eng = FlashNextEngine(
                    cfg=cfg,
                    mode="gfx1100",
                    devices=("CPU",) * tp_size,
                    tp_size=tp_size,
                    device_shards=shards,
                    kv_backing=AMDTwoTierKVBacking(
                        kv_spec, vram_slots=8, ram_slots=8, idx_vram_slots=8, idx_ram_slots=8, devices=("CPU",) * tp_size
                    ),
                    gtt_cluster=GTTMailboxCluster(devices=("CPU",) * tp_size, n_embd=mcfg.n_embd, max_prefill_t=1024),
                    drafter=types.SimpleNamespace(name="mtp" if use_mtp else "dflash2"),
                )
                eng._capture_R_final = use_mtp
                if not use_mtp:
                    eng._tap_slots_by_layer = {5: [0], 15: [1], 25: [2], 35: [3], 45: [4]}
                    eng._effective_tap_layers = (5, 15, 25, 35, 45)
                slot = SequenceSlotState(0, 0, mcfg, cfg.kv, devices=eng.devices, mode="gfx1100")

                exe = PrefillJitExecutor(eng, use_pinned_io=False, max_chunk_t=1024)
                # Verify want_taps=False then want_taps=True + 32K bucket transition
                exe.run_prefill_forward(slot, list(range(1024)), 0, greedy_lm=greedy, want_taps=False)
                exe.run_prefill_forward(slot, list(range(1024)), 1024, greedy_lm=greedy, want_taps=True)
                _, _, lh, taps = exe.run_prefill_forward(slot, list(range(1024)), 32768, greedy_lm=greedy, want_taps=True)

                st = exe.stats()
                self.assertTrue(st["ping_pong_enabled"])
                self.assertTrue(st["fused_q8_projections"])
                self.assertEqual(st["n_gdn_jits"], 2)
                self.assertEqual(st["n_qsa_jits"], 2)  # old bucket evicted across both parities
                self.assertEqual(st["n_epilogue_jits"], 1)
                self.assertEqual(st["prefill_jit_calls"], 3)
                for p_idx in (0, 1):
                    g_key = (1024, 1, 1, p_idx)
                    self.assertIn(g_key, exe._gdn_jits)
                    self.assertIsNotNone(exe._gdn_jits[g_key].captured)
                    self.assertEqual(exe._gdn_jits[g_key].cnt, 18 * 3)
                for qj in exe._qsa_jits.values():
                    self.assertIsNotNone(qj.captured)
                    self.assertEqual(qj.cnt, 6)  # 6 layers in 32768 bucket
                self.assertEqual(lh.shape, (1024, mcfg.n_embd))
                if not use_mtp:
                    self.assertIsNotNone(taps)
                    self.assertEqual(taps.shape, (1024, 5, mcfg.n_embd))

                # Verify exactly 2 parity r_work buffers per rank and disjoint buffer identity
                r0_pair, r1_pair = exe._get_r_work(1024, cfg.hw.use_bf16_residual)
                for r in range(tp_size):
                    self.assertIsNot(r0_pair[r].uop.base.buffer, r1_pair[r].uop.base.buffer)
                exe.close()

    def test_prefill_jit_uses_fused2_and_fused3_q8_projections(self) -> None:
        """Verify PrefillJitExecutor traces q8_wmma_prefill_fused2 and fused3 for PLE, GDN, QSA, and shexp."""
        import flash_next.prefill_jit as pf_mod

        mcfg = ModelConfig()
        cfg = EngineConfig()
        cfg.model = mcfg
        cfg.kv.codec = "k8v4"
        cfg.kv.max_context = 40960
        tp_size = 2
        kv_spec = KVCodecSpec.from_configs(mcfg, cfg.kv, tp_size=tp_size)
        shards = [_build_dummy_gfx1100_shard(mcfg, r, tp_size) for r in range(tp_size)]

        noop = lambda linear, **kw: linear
        noop_run = lambda *a, **kw: None
        f2_shapes: List[Tuple[int, int, int, int]] = []
        f3_shapes: List[Tuple[int, int, int, int, int]] = []
        f1_shapes: List[Tuple[int, int, int]] = []

        real_f2 = pf_mod.q8_wmma_prefill_fused2
        real_f3 = pf_mod.q8_wmma_prefill_fused3
        real_f1 = pf_mod.q8_wmma_prefill

        def spy_f2(w0, w1, xq, N0, N1, K, T, **kw):
            f2_shapes.append((N0, N1, K, T))
            return real_f2(w0, w1, xq, N0, N1, K, T, **kw)

        def spy_f3(w0, w1, w2, xq, N0, N1, N2, K, T, **kw):
            f3_shapes.append((N0, N1, N2, K, T))
            return real_f3(w0, w1, w2, xq, N0, N1, N2, K, T, **kw)

        def spy_f1(w, xq, N, K, T, **kw):
            f1_shapes.append((N, K, T))
            return real_f1(w, xq, N, K, T, **kw)

        with patch("tinygrad.engine.jit.compile_linear", noop), \
             patch("tinygrad.engine.jit.link_linear", noop), \
             patch("tinygrad.engine.jit.run_linear", noop_run), \
             patch("tinygrad.engine.realize.compile_linear", noop), \
             patch("tinygrad.engine.realize.link_linear", noop), \
             patch("tinygrad.engine.realize.run_linear", noop_run), \
             patch("tinygrad.tensor.run_linear", noop_run), \
             patch.object(pf_mod, "q8_wmma_prefill_fused2", side_effect=spy_f2), \
             patch.object(pf_mod, "q8_wmma_prefill_fused3", side_effect=spy_f3), \
             patch.object(pf_mod, "q8_wmma_prefill", side_effect=spy_f1):
            eng = FlashNextEngine(
                cfg=cfg,
                mode="gfx1100",
                devices=("CPU",) * tp_size,
                tp_size=tp_size,
                device_shards=shards,
                kv_backing=AMDTwoTierKVBacking(
                    kv_spec, vram_slots=8, ram_slots=8, idx_vram_slots=8, idx_ram_slots=8, devices=("CPU",) * tp_size
                ),
                gtt_cluster=GTTMailboxCluster(devices=("CPU",) * tp_size, n_embd=mcfg.n_embd, max_prefill_t=1024),
                drafter=types.SimpleNamespace(name="dflash2"),
            )
            slot = SequenceSlotState(0, 0, mcfg, cfg.kv, devices=eng.devices, mode="gfx1100")
            exe = PrefillJitExecutor(eng, use_pinned_io=False, max_chunk_t=1024)
            exe.run_prefill_forward(slot, list(range(1024)), 0, greedy_lm=True, want_taps=False)
            self.assertTrue(exe.stats()["fused_q8_projections"])
            exe.close()

        # PLE (10240, 2560), GDN (5120, 3072) + (24, 24), and shared-expert gate+up (320, 320) all use fused2
        self.assertIn((mcfg.hc_dim, mcfg.n_embd, mcfg.n_embd, 1024), f2_shapes)
        self.assertIn((5120, 3072, mcfg.n_embd, 1024), f2_shapes)
        self.assertIn((24, 24, mcfg.n_embd, 1024), f2_shapes)
        self.assertIn((320, 320, mcfg.n_embd, 1024), f2_shapes)
        # QSA QKV uses fused3
        self.assertIn((6144, 256, 256, mcfg.n_embd, 1024), f3_shapes)
        # Single q8_wmma_prefill is only used for down/o_proj projections, NOT fused Q/K/V/gate/up/PLE
        f1_nk = {(N, K) for N, K, _ in f1_shapes}
        self.assertNotIn((mcfg.hc_dim, mcfg.n_embd), f1_nk)
        self.assertNotIn((320, mcfg.n_embd), f1_nk)
        self.assertNotIn((6144, mcfg.n_embd), f1_nk)
        self.assertNotIn((256, mcfg.n_embd), f1_nk)
        self.assertNotIn((5120, mcfg.n_embd), f1_nk)
        self.assertNotIn((3072, mcfg.n_embd), f1_nk)
        self.assertNotIn((24, mcfg.n_embd), f1_nk)


class TestBatchedDecodeWithHybridDFlash2CPU(unittest.TestCase):
    def test_engine_supports_batched_decode_with_all_drafters_and_clears_r_final(self) -> None:
        mcfg = scaled_test_config()
        ref = ReferenceFlashNextModel(mcfg, seed=11, max_seq=128, use_hadamard=True)
        with FlashNextEngine.from_reference_model(
            ref, devices=("CPU", "CPU"), tp_size=2, drafter_kind="hybrid_dflash2", quantize_weights=False, use_jit=True
        ) as eng:
            # Put engine in gfx1100 + use_jit mode to test batched routing gate cleanly on CPU
            eng.mode = "gfx1100"
            eng.use_jit = True
            self.assertFalse(eng.supports_batched_decode_for(1))
            self.assertTrue(eng.supports_batched_decode_for(2))
            self.assertTrue(eng.supports_batched_decode_for(4))
            self.assertFalse(eng.supports_batched_decode_for(5))

            bd = eng._get_or_create_batched_decode()
            self.assertIsNotNone(bd)
            called: List[Tuple[List[int], List[int]]] = []

            def fake_decode_batch(seq_ids, token_ids, **kwargs):
                called.append((list(seq_ids), list(token_ids)))
                return {
                    int(sid): VerifyOutcome(accepted_tokens=[100 + int(sid)], n_drafts_proposed=0, n_drafts_accepted=0)
                    for sid in seq_ids
                }

            bd.decode_batch = fake_decode_batch  # type: ignore[method-assign]
            eng._last_R_final_bf16_by_seq[1] = np.zeros((1, mcfg.hc, mcfg.n_embd), dtype=np.uint16)
            eng._last_R_final_bf16 = np.zeros((1, mcfg.hc, mcfg.n_embd), dtype=np.uint16)

            ctrl = StepControl(seq_ids=[1, 2], positions=[5, 6], n_valid=2, is_prefill=False)
            out = eng.decode_step([1, 2], [[7], [8]], [5, 6], ctrl, 2, {})
            self.assertEqual(called, [([1, 2], [7, 8])])
            self.assertEqual(out[1].accepted_tokens, [101])
            self.assertEqual(out[2].accepted_tokens, [102])
            self.assertNotIn(1, eng._last_R_final_bf16_by_seq)
            self.assertIsNone(eng._last_R_final_bf16)

    def test_scheduler_b1_to_b2_to_b1_transition_with_hybrid_dflash2_lossless_and_synced(self) -> None:
        """Verify B=1 <-> B>=2 routing, zero neural drafting during B>=2, and exact state consistency."""
        mcfg = scaled_test_config()
        ref_base = ReferenceFlashNextModel(mcfg, seed=77, max_seq=128, use_hadamard=True)
        ref_dyn = ReferenceFlashNextModel(mcfg, seed=77, max_seq=128, use_hadamard=True)

        p_a = [3, 4, 5, 6, 7, 8, 9, 10]
        p_b = [11, 12, 13, 14, 15, 16, 17, 18]

        # 1. Ground-truth greedy solo outputs with drafter="none"
        with FlashNextEngine.from_reference_model(
            ref_base, devices=("CPU", "CPU"), tp_size=2, drafter_kind="none", quantize_weights=False, use_jit=False
        ) as eng_ref:
            sched_ref = eng_ref.create_scheduler()
            ha_ref = sched_ref.submit(p_a, SamplingParams(temperature=0.0, max_tokens=10), eos_token_ids=())
            hb_ref = sched_ref.submit(p_b, SamplingParams(temperature=0.0, max_tokens=4), eos_token_ids=())
            sched_ref.run_until_idle(max_steps=100)
            exp_a = list(ha_ref.state.generated_tokens)
            exp_b = list(hb_ref.state.generated_tokens)

        # 2. Dynamic B=1 -> B=2 -> B=1 with hybrid_dflash2 + batched B>=2 runner hook
        with FlashNextEngine.from_reference_model(
            ref_dyn, devices=("CPU", "CPU"), tp_size=2, drafter_kind="hybrid_dflash2", quantize_weights=False, use_jit=False
        ) as eng:
            assert isinstance(eng.drafter, HybridDrafter)
            assert isinstance(eng.drafter.neural, DFlash2Drafter)
            neural = eng.drafter.neural
            propose_calls: List[Tuple[int, int]] = []
            orig_propose = eng.drafter.propose

            def spy_propose(seq_id, anchor_token, pos, context_tokens, **kw):
                propose_calls.append((int(seq_id), int(pos)))
                return orig_propose(seq_id, anchor_token, pos, context_tokens, **kw)

            eng.drafter.propose = spy_propose  # type: ignore[method-assign]

            batched_calls: List[List[int]] = []
            orig_decode = eng.decode_step

            def routed_decode_step(seq_ids, input_tokens, positions, step_ctrl, bucket_size, sampling_params):
                if len(seq_ids) >= 2:
                    # Verify scheduler skipped drafting for B>=2!
                    self.assertTrue(all(len(ts) == 1 for ts in input_tokens), f"Unexpected drafts at B>=2: {input_tokens}")
                    batched_calls.append(list(seq_ids))
                    # Simulate BatchedDecodeExecutor advancing model_pos/history without tap_hiddens
                    res = orig_decode(seq_ids, input_tokens, positions, step_ctrl, bucket_size, sampling_params)
                    for sid, oc in res.items():
                        oc.tap_hiddens = None
                    return res
                return orig_decode(seq_ids, input_tokens, positions, step_ctrl, bucket_size, sampling_params)

            eng.supports_batched_decode_for = lambda b: int(b) >= 2  # type: ignore[method-assign]
            eng.decode_step = routed_decode_step  # type: ignore[method-assign]

            sched = eng.create_scheduler()
            # Submit A first so A runs B=1 solo speculative decode steps
            h_a = sched.submit(p_a, SamplingParams(temperature=0.0, max_tokens=10), eos_token_ids=())
            sched.step()  # prefill A
            sched.step()  # B=1 speculative decode for A
            self.assertGreater(len(propose_calls), 0)
            a_Solo_calls = len(propose_calls)

            # Submit B so B prefills and joins A in B=2 BatchedDecodeExecutor
            h_b = sched.submit(p_b, SamplingParams(temperature=0.0, max_tokens=4), eos_token_ids=())
            sched.step()  # B=1 decode for A + prefill B
            propose_before_b2 = len(propose_calls)

            # Step while both A and B are active (B=2)
            while h_b.state.status != "done":
                rep = sched.step()
                if len(rep.decode_seq_ids) >= 2:
                    # Neither drafter propose should run during B>=2!
                    self.assertEqual(len(propose_calls), propose_before_b2)
                    # DFlash2 next_ctx_pos and SuffixDrafter history MUST match slot.model_pos!
                    for sid in rep.decode_seq_ids:
                        slot = eng._get_or_create_slot(sid)
                        self.assertEqual(neural._seq_next_ctx_pos[sid], slot.model_pos)

            self.assertGreater(len(batched_calls), 0)
            # Now B is done -> A transitions back to B=1 solo speculative decode!
            propose_before_b1_resume = len(propose_calls)
            sched.run_until_idle(max_steps=100)
            self.assertGreater(len(propose_calls), propose_before_b1_resume)
            self.assertGreater(a_Solo_calls, 0)

            # Verify exact lossless token equality across B=1 <-> B=2 transitions
            self.assertEqual(list(h_a.state.generated_tokens), exp_a)
            self.assertEqual(list(h_b.state.generated_tokens), exp_b)

    def test_sync_drafter_after_batched_step_handles_gpu_dflash2_and_mtp_slots(self) -> None:
        df_neural = types.SimpleNamespace(
            _seq_slots={7: types.SimpleNamespace(next_ctx_pos=10)},
            _update_context_gpu=lambda *a, **k: None,
        )
        hybrid_df = types.SimpleNamespace(
            name="hybrid_dflash2",
            suffix=SuffixDrafter(),
            neural=df_neural,
            _last_proposal={7: DraftProposal([1], [0.9], "dflash2")},
            _last_source_kind={7: "neural"},
        )
        oc = VerifyOutcome(accepted_tokens=[42], n_drafts_proposed=0, n_drafts_accepted=0, tap_hiddens=None)
        ContinuousBatchScheduler._sync_drafter_after_batched_step(hybrid_df, 7, oc, start_pos=15, new_ctx_pos=15)
        self.assertEqual(df_neural._seq_slots[7].next_ctx_pos, 15)
        self.assertNotIn(7, hybrid_df._last_proposal)
        self.assertNotIn(7, hybrid_df._last_source_kind)
        self.assertEqual(hybrid_df.suffix._get_seq(7).hist[-1], 42)

        mtp_neural = types.SimpleNamespace(
            _seq_slots={9: types.SimpleNamespace(pending_R_bf16="stale", pending_cell=3, pending_written=False)},
            _kv_only_batch=lambda *a, **k: None,
        )
        hybrid_mtp = types.SimpleNamespace(
            name="hybrid_mtp",
            suffix=SuffixDrafter(),
            neural=mtp_neural,
            _last_proposal={},
            _last_source_kind={},
        )
        ContinuousBatchScheduler._sync_drafter_after_batched_step(hybrid_mtp, 9, oc, start_pos=20, new_ctx_pos=20)
        self.assertIsNone(mtp_neural._seq_slots[9].pending_R_bf16)
        self.assertEqual(mtp_neural._seq_slots[9].pending_cell, 19)
        self.assertTrue(mtp_neural._seq_slots[9].pending_written)


class TestBatchedRadixRestoreCPU(unittest.TestCase):
    def test_scatter_and_restore_from_checkpoint_single_realize_and_exact_parity(self) -> None:
        mcfg = ModelConfig()
        cfg = EngineConfig()
        cfg.model = mcfg
        cfg.kv.max_context = 4096

        slot_src = SequenceSlotState(1, 0, mcfg, cfg.kv, devices=("CPU", "CPU"), mode="gfx1100")
        slot_dst = SequenceSlotState(2, 1, mcfg, cfg.kv, devices=("CPU", "CPU"), mode="gfx1100")

        rng = np.random.default_rng(123)
        full_s = rng.standard_normal((mcfg.n_gdn_layers, mcfg.ssm_v_heads, mcfg.ssm_state_size, mcfg.ssm_state_size)).astype(np.float32)
        full_c = rng.standard_normal((mcfg.n_gdn_layers, mcfg.ssm_conv_channels, mcfg.ssm_d_conv - 1)).astype(np.float32)
        ple_h = rng.standard_normal((mcfg.hc_dim, mcfg.ple_hist_rows)).astype(np.float32)
        tails = rng.standard_normal((mcfg.n_qsa_layers, 3, mcfg.idx_key_dim)).astype(np.float32)
        deads = rng.standard_normal((mcfg.n_qsa_layers, mcfg.idx_key_dim)).astype(np.float32)
        n_blk = 6
        p_full = rng.integers(0, 65535, size=(mcfg.n_qsa_layers, n_blk, mcfg.idx_key_dim), dtype=np.uint16)

        from flash_next.engine import _encode_ckpt_meta
        meta_bytes = _encode_ckpt_meta([11, 22], tails, deads, (np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32), p_full))
        ckpt = RecurrentCheckpoint.create(
            pos=256, model_cfg=mcfg, dtype="fp32", boundary_kind="turn",
            gdn_state=full_s, gdn_conv=full_c, ple_hist=ple_h, dflash2_ring=meta_bytes, state_tag="test",
        )

        # 1. Verify _scatter_full_gdn_state executes in <= 1 Tensor.realize call (instead of 144!)
        realize_calls: List[int] = []
        orig_realize = Tensor.realize

        def spy_realize(*tensors, **kwargs):
            realize_calls.append(len(tensors))
            return orig_realize(*tensors, **kwargs)

        with patch.object(Tensor, "realize", side_effect=spy_realize):
            slot_src._scatter_full_gdn_state(full_s, full_c)
        self.assertEqual(len(realize_calls), 1)
        self.assertEqual(realize_calls[0], 2 * mcfg.n_gdn_layers * 2)  # 144 tensors in 1 realize!

        # Verify assembled state matches original full_s / full_c bit-for-bit
        got_s, got_c = slot_src._assemble_full_gdn_state()
        np.testing.assert_array_equal(got_s, full_s)
        np.testing.assert_array_equal(got_c, full_c)

        # 2. Verify full restore_from_checkpoint executes ALL 218 tensors in 1 single Tensor.realize!
        realize_calls.clear()
        with patch.object(Tensor, "realize", side_effect=spy_realize):
            slot_dst.restore_from_checkpoint(ckpt)
        self.assertEqual(len(realize_calls), 1)
        # 144 GDN/conv + 2 PLE + 2*12*(tail+dead+pooled) = 218
        self.assertEqual(realize_calls[0], 218)

        got_s2, got_c2 = slot_dst._assemble_full_gdn_state()
        np.testing.assert_array_equal(got_s2, full_s)
        np.testing.assert_array_equal(got_c2, full_c)
        for r in range(2):
            np.testing.assert_array_equal(slot_dst.ple_hist[r].numpy(), ple_h)
            for q in range(mcfg.n_qsa_layers):
                np.testing.assert_array_equal(slot_dst.idx_tail[r][q].numpy(), tails[q])
                np.testing.assert_array_equal(slot_dst.idx_dead[r][q].numpy(), deads[q])
                np.testing.assert_array_equal(slot_dst.idx_pooled_bf16[r][q][:n_blk].numpy(), p_full[q])
        self.assertEqual(slot_dst.ple_prev_tokens, [11, 22])
        self.assertEqual(slot_dst.model_pos, 256)


class TestCLIWarmupAndWatchdogCPU(unittest.TestCase):
    def test_warmup_serve_engine_warms_want_taps_false_and_clears_radix_between_stages(self) -> None:
        class _FakeRadix:
            def __init__(self) -> None:
                self.clear_calls = 0
                self.entries = 0

            def clear(self) -> None:
                self.clear_calls += 1
                self.entries = 0

        class _FakeScheduler:
            def __init__(self, pf_exec) -> None:
                self.radix_cache = _FakeRadix()
                self.prefill_chunk = 4096
                self.submitted: List[Tuple[List[int], int]] = []
                self.pf_exec = pf_exec
                self.want_taps_seen: List[Tuple[int, bool]] = []

            def submit(self, tokens, sampling) -> None:
                self.submitted.append((list(tokens), int(sampling.max_tokens)))

            def run_until_idle(self) -> None:
                toks, _ = self.submitted[-1]
                # Emulate PrefillJitExecutor chunk decomposition when T > max_chunk_t
                rem = len(toks)
                mc = self.pf_exec.max_chunk_t
                while rem > 0:
                    sub_t = mc if rem >= mc else rem
                    is_last = (rem - sub_t) == 0
                    sub_want_taps = (rem <= mc) or is_last
                    self.want_taps_seen.append((sub_t, sub_want_taps))
                    rem -= sub_t
                self.radix_cache.entries += 1

        for max_chunk_t in (1024, 2048):
            pf_exec = types.SimpleNamespace(max_chunk_t=max_chunk_t, _gfx1100_ready=False)
            sched = _FakeScheduler(pf_exec)
            eng = types.SimpleNamespace(_get_or_create_prefill_jit=lambda pf=pf_exec: pf)
            serving = types.SimpleNamespace(scheduler=sched)

            plan = flash_cli.warmup_serve_engine(eng, serving)
            self.assertEqual(len(plan), 3)
            self.assertEqual(sched.radix_cache.clear_calls, 3)
            self.assertEqual(sched.radix_cache.entries, 0)
            # Active chunk size MUST have both want_taps=False and want_taps=True warmed!
            self.assertIn((max_chunk_t, False), sched.want_taps_seen)
            self.assertIn((max_chunk_t, True), sched.want_taps_seen)
            # Distinct fill tokens avoid prefix cache reuse across stages
            self.assertEqual(len({t[3] for t, _ in sched.submitted}), 3)

    def test_gpu_watchdog_triggers_on_wedge_over_35s_when_min_busy_is_zero(self) -> None:
        # Under 35s threshold -> never triggers
        self.assertEqual(flash_cli.should_trigger_gpu_watchdog(34.9, [0, 0], 5), (False, 0))
        self.assertEqual(flash_cli.should_trigger_gpu_watchdog(35.0, [100, 0], 5), (False, 0))

        # Over 35s with GPU0=100% and GPU1=0% (KFD MMU fault asymmetric hang): min(busy)==0 triggers!
        trig1, s1 = flash_cli.should_trigger_gpu_watchdog(36.0, [100, 0], 0)
        self.assertFalse(trig1)
        self.assertEqual(s1, 1)
        trig2, s2 = flash_cli.should_trigger_gpu_watchdog(41.0, [100, 0], s1)
        self.assertTrue(trig2)
        self.assertEqual(s2, 2)

        # Active dual-GPU prefill/decode ([98, 95]) resets streak cleanly
        trig3, s3 = flash_cli.should_trigger_gpu_watchdog(42.0, [98, 95], s1)
        self.assertFalse(trig3)
        self.assertEqual(s3, 0)

    def test_warmup_serve_engine_warms_batched_decode_b2_and_b4(self) -> None:
        mcfg = scaled_test_config()
        ref = ReferenceFlashNextModel(mcfg, seed=17, max_seq=256, use_hadamard=True)
        with FlashNextEngine.from_reference_model(
            ref, devices=("CPU", "CPU"), tp_size=2, drafter_kind="none", quantize_weights=False, use_jit=False
        ) as eng:
            sched = eng.create_scheduler()
            decode_batches_seen: List[int] = []
            eos_sets_seen: List[set] = []

            orig_decode = eng.decode_step
            orig_submit = sched.submit
            eng.supports_batched_decode_for = lambda b: int(b) in (2, 4)  # type: ignore[method-assign]
            eng._get_or_create_prefill_jit = lambda: types.SimpleNamespace(max_chunk_t=1024, _gfx1100_ready=False)  # type: ignore[method-assign]

            # Keep prefill warmup stages fast in CPU unit test by bypassing huge chunk lengths
            def spy_decode(seq_ids, input_tokens, positions, step_ctrl, bucket_size, sampling_params):
                decode_batches_seen.append(len(seq_ids))
                return orig_decode(seq_ids, input_tokens, positions, step_ctrl, bucket_size, sampling_params)

            def spy_submit(prompt_tokens, sampling=None, **kw):
                if len(prompt_tokens) > 32:
                    prompt_tokens = list(prompt_tokens[:12])
                if "eos_token_ids" in kw and kw["eos_token_ids"] is not None:
                    eos_sets_seen.append(set(kw["eos_token_ids"]))
                return orig_submit(prompt_tokens, sampling, **kw)

            eng.decode_step = spy_decode  # type: ignore[method-assign]
            sched.submit = spy_submit  # type: ignore[assignment]
            serving = types.SimpleNamespace(scheduler=sched)

            flash_cli.warmup_serve_engine(eng, serving)
            self.assertGreaterEqual(decode_batches_seen.count(2), 4)
            self.assertGreaterEqual(decode_batches_seen.count(4), 4)
            self.assertEqual(len(eos_sets_seen), 6)  # 2 for B=2 + 4 for B=4
            self.assertTrue(all(s == set() for s in eos_sets_seen))
            self.assertEqual(sched.radix_cache.stats()["nodes"], 1)

if __name__ == "__main__":
    unittest.main()
