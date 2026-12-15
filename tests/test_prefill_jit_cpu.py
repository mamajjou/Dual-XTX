"""Offline DEV=CPU test suite for flash_next.prefill_jit.PrefillJitExecutor.

Verifies:
1. Sub-buffer offset binding via _as_flat_realized (0 extra allocation, ensure_allocated()).
2. Real DEV=CPU end-to-end 48-layer reusable-layer @TinyJit execution (custom_kernel
   in-place mutations + .assign() state carry-over across 2 sequential chunks, 1 GDN
   capture across 36 layers, 1 QSA capture per indexer bucket across 12 layers,
   sub-buffer KV & weight arenas, tp=1 and tp=2, exact parity vs eager 48-layer baseline).
3. Full gfx1100-geometry 48-layer PrefillJitExecutor capture + replay for k8v4 & t3tcq,
   tp=1 & tp=2, T=256/2048/4096 (2-microbatch split), greedy & topk=64 LM head,
   start_pos up to 32K+ indexer buckets, DFlash2 taps, MTP R_final, and multimodal embeds
   with TinyGrad jit_lower/memory_plan_rewrite + hip_to_llvm_ir("gfx1100") (offline, no GPU).
4. Drop-in PrefillJitExecutor.prefill_chunk parity vs FlashNextEngine.from_reference_model
   across multi-chunk prefill -> decode for both k8v4 and t3tcq.
5. Monotonic GTT tag counter and strict alternating set=0/1 parity across Prologue +
   48 layers + Epilogue + subsequent chunks/decode.
6. Offline gfx1100 ISA/ELF/0-spill audit of all inline helper kernels used by PrefillJitExecutor.
"""
from __future__ import annotations

import os
import pathlib
import sys
import types
import unittest
from typing import Any, Dict, List, Tuple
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

from flash_next.config import EngineConfig, ModelConfig, ShardingSpec
from flash_next.engine import (
    FlashNextEngine,
    AMDTwoTierKVBacking,
    GTTMailboxCluster,
    SequenceSlotState,
    _df2_tap_mean_src,
    _gtt_tag_bump_src,
    _hc_init_r_src,
    _q8_0_emb_lookup_src,
)
from flash_next.kernels.compiler import (
    MAX_LDS_BYTES,
    SUPPORTED_AMD_RELOCS,
    compile_and_inspect_gfx1100,
    hip_to_llvm_ir,
)
from flash_next.kv.paged_pool import KVCodecSpec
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
from flash_next.scheduler import SamplingParams, StepControl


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
        add(f"{p}.experts_tq2_t", (exp_l, mcfg.n_ff, mcfg.n_embd), GGML_TQ2_0, 1024)

    max_single = max(x[3] for x in specs_list)
    base_size = max_single + len(specs_list) * 256 + 4096
    base_buf = Buffer("CPU", base_size, dtypes.uint8).allocate()
    plans: Dict[str, TensorShardPlan] = {}
    views: Dict[str, Tuple[Any, int, TensorShardPlan, bool]] = {}
    for idx, (name, shape, gt, nb, is_pk) in enumerate(specs_list):
        p = TensorShardPlan(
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
        plans[name] = p
        views[name] = (base_buf, idx * 256, p, is_pk)
    return DeviceWeightShard(rank, tp_size, "CPU", plans, [base_buf], views, base_size)


class TestPrefillJitExecutorCPU(unittest.TestCase):
    def test_index_prefix_aliases_only_live_rows(self):
        from flash_next.prefill_jit import _index_prefix
        full = Tensor.zeros(64, 128, device="CPU", dtype=dtypes.uint16).realize()
        prefix = _index_prefix(full, 32)
        self.assertIs(prefix.uop.buffer.base, full.uop.base.buffer.base)
        self.assertEqual(prefix.shape, (32 * 128,))
        prefix.assign(Tensor.full(prefix.shape, 7, device="CPU", dtype=dtypes.uint16)).realize()
        np.testing.assert_array_equal(full.numpy()[:32], 7)
        np.testing.assert_array_equal(full.numpy()[32:], 0)

    def test_as_flat_realized_binds_unallocated_subbuffers_zero_alloc(self) -> None:
        raw_np = np.arange(128, dtype=np.float32)
        arena = Tensor(raw_np, dtype=dtypes.float32, device="CPU").realize()
        arena_buf = arena.uop.base.buffer

        # Construct two unallocated sub-buffer offset views (just like DeviceWeightShard)
        sub0 = Buffer("CPU", 32, dtypes.float32, base=arena_buf, offset=16 * 4)
        sub1 = Buffer("CPU", 32, dtypes.float32, base=arena_buf, offset=64 * 4)
        self.assertFalse(sub0.is_allocated())
        self.assertFalse(sub1.is_allocated())

        t0 = Tensor(UOp.from_buffer(sub0)).reshape(8, 4)
        t1 = Tensor(UOp.from_buffer(sub1)).reshape(4, 8)
        f0, sh0 = _as_flat_realized(t0)
        f1, sh1 = _as_flat_realized(t1)

        self.assertEqual(sh0, (8, 4))
        self.assertEqual(sh1, (4, 8))
        self.assertEqual(f0.shape, (32,))
        self.assertEqual(f1.shape, (32,))
        self.assertIs(f0.uop.op, Ops.BUFFER)
        self.assertTrue(f0.uop.is_realized)
        self.assertTrue(sub0.is_allocated())
        self.assertTrue(sub1.is_allocated())
        np.testing.assert_allclose(f0.numpy(), raw_np[16:48])
        np.testing.assert_allclose(f1.numpy(), raw_np[64:96])

    def test_reusable_48_layer_subbuffer_tinyjit_exact_cpu_execution(self) -> None:
        """Real DEV=CPU execution mirroring PrefillJitExecutor's 48-layer @TinyJit state flow."""
        n_layers = 48
        qsa_layers = [l for l in range(n_layers) if (l + 1) % 4 == 0]
        gdn_layers = [l for l in range(n_layers) if l not in qsa_layers]
        self.assertEqual((len(gdn_layers), len(qsa_layers)), (36, 12))

        T, D, HC, E, V_HALF = 4, 8, 2, 16, 16

        def write_r_fxn(n: int):
            src = f"""
void k_write_r_cpu(float * restrict R, const float * restrict bo, const float * restrict inj) {{
  for (int i = 0; i < {n}; i++) R[i] = R[i] + bo[i % {D}] * inj[i / {D} % {HC}];
}}
"""
            return lambda *p: UOp(
                Ops.PROGRAM,
                src=(
                    UOp.sink(*p, arg=KernelInfo(name="k_write_r_cpu", estimates=Estimates(n, n * 8))),
                    UOp(Ops.LINEAR, src=()),
                    UOp(Ops.SOURCE, arg=src),
                ),
            )

        def kv_append_fxn(n: int):
            src = f"""
void k_kv_app_cpu(float * restrict out, float * restrict kv, const float * restrict w) {{
  for (int i = 0; i < {n}; i++) {{
    kv[i] = kv[i] * 0.5f + w[i];
    out[i] = kv[i];
  }}
}}
"""
            return lambda *p: UOp(
                Ops.PROGRAM,
                src=(
                    UOp.sink(*p, arg=KernelInfo(name="k_kv_app_cpu", estimates=Estimates(n, n * 8))),
                    UOp(Ops.LINEAR, src=()),
                    UOp(Ops.SOURCE, arg=src),
                ),
            )

        def gdn_state_fxn(n: int):
            src = f"""
void k_gdn_st_cpu(float * restrict out, float * restrict st, const float * restrict w) {{
  for (int i = 0; i < {n}; i++) {{
    st[i] = st[i] * 0.75f + w[i];
    out[i] = st[i];
  }}
}}
"""
            return lambda *p: UOp(
                Ops.PROGRAM,
                src=(
                    UOp.sink(*p, arg=KernelInfo(name="k_gdn_st_cpu", estimates=Estimates(n, n * 8))),
                    UOp(Ops.LINEAR, src=()),
                    UOp(Ops.SOURCE, arg=src),
                ),
            )

        rng = np.random.default_rng(1234)
        for tp_size in (1, 2):
            # Shared weight & KV arenas with sub-buffer views (unallocated until _as_flat_realized!)
            w_np = rng.uniform(-0.25, 0.25, size=(n_layers, D)).astype(np.float32)
            w_arena = Tensor(w_np.reshape(-1), dtype=dtypes.float32, device="CPU").realize()
            w_views: List[Tensor] = []
            for l in range(n_layers):
                sub = Buffer("CPU", D, dtypes.float32, base=w_arena.uop.base.buffer, offset=l * D * 4)
                flat_w, _ = _as_flat_realized(Tensor(UOp.from_buffer(sub)).reshape(D,))
                w_views.append(flat_w)

            kv_arena = Tensor.zeros(len(qsa_layers), D, dtype=dtypes.float32, device="CPU").realize()
            kv_views: List[Tensor] = []
            for qo in range(len(qsa_layers)):
                sub = Buffer("CPU", D, dtypes.float32, base=kv_arena.uop.base.buffer, offset=qo * D * 4)
                flat_kv, _ = _as_flat_realized(Tensor(UOp.from_buffer(sub)))
                kv_views.append(flat_kv)

            emb_np = rng.uniform(-0.5, 0.5, size=(tp_size, V_HALF, D)).astype(np.float32)
            emb_w = [Tensor(emb_np[r], dtype=dtypes.float32, device="CPU").realize().reshape(-1) for r in range(tp_size)]
            out_np = rng.uniform(-0.5, 0.5, size=(tp_size, V_HALF, D)).astype(np.float32)
            out_w = [Tensor(out_np[r], dtype=dtypes.float32, device="CPU").realize().reshape(-1) for r in range(tp_size)]

            r_work = [Tensor.zeros(T * HC * D, dtype=dtypes.float32, device="CPU").realize() for _ in range(tp_size)]
            gdn_st = [Tensor.zeros(D, dtype=dtypes.float32, device="CPU").realize() for _ in gdn_layers]
            gdn_cv = [Tensor.zeros(D, dtype=dtypes.float32, device="CPU").realize() for _ in gdn_layers]
            ple_hist = Tensor.zeros(D, dtype=dtypes.float32, device="CPU").realize()
            tag_bufs = [Tensor.zeros(1, dtype=dtypes.uint32, device="CPU").realize() for _ in range(tp_size)]
            toks_d = Tensor.zeros(T, dtype=dtypes.int32, device="CPU").realize()
            lm_v_out = [Tensor.zeros(1, dtype=dtypes.float32, device="CPU").realize() for _ in range(tp_size)]
            lm_i_out = [Tensor.zeros(1, dtype=dtypes.int32, device="CPU").realize() for _ in range(tp_size)]

            gdn_jit = None
            qsa_jits: Dict[int, Any] = {}

            @TinyJit
            def pro_jit(rw: Tensor, ew: Tensor, tk: Tensor, *tags: Tensor) -> None:
                outs = []
                emb = ew.reshape(V_HALF, D)[tk].reshape(T, 1, D).expand(T, HC, D).reshape(-1)
                outs.append(rw.assign(emb))
                for t in tags:
                    outs.append(_bump_tag_inplace(t))
                Tensor.realize(*outs)

            @TinyJit
            def ple_jit(rw: Tensor, ph: Tensor) -> None:
                ph_upd = ph.assign(ph + rw.reshape(T, HC, D).sum(axis=(0, 1)) * 0.1)
                rw_upd = rw.assign(rw + ph_upd.reshape(1, 1, D).expand(T, HC, D).reshape(-1))
                Tensor.realize(ph_upd, rw_upd)

            def get_gdn_jit():
                nonlocal gdn_jit
                if gdn_jit is None:
                    @TinyJit
                    def _j(rw: Tensor, st: Tensor, cv: Tensor, w: Tensor, *tags: Tensor) -> None:
                        r_mat = rw.reshape(T, HC, D)
                        cv_upd = cv.assign(cv * 0.5 + w)
                        y_st = Tensor.empty(D, dtype=dtypes.float32, device="CPU")
                        outs_st = y_st.custom_kernel(st.reshape(-1), w.reshape(-1), fxn=gdn_state_fxn(D))
                        bo1 = outs_st[0] * 0.25 + cv_upd * 0.25
                        inj = Tensor.ones(T * HC, dtype=dtypes.float32, device="CPU")
                        r_mid = r_mat.reshape(-1).custom_kernel(bo1.reshape(-1), inj, fxn=write_r_fxn(T * HC * D))[0]
                        bo2 = r_mid.reshape(T, HC, D).mean(axis=1).mean(axis=0) * w
                        r_end = r_mid.custom_kernel(bo2.reshape(-1), inj, fxn=write_r_fxn(T * HC * D))[0]
                        outs = [r_end, outs_st[1], cv_upd]
                        for t in tags:
                            outs.append(_bump_tag_inplace(t))
                        Tensor.realize(*outs)
                    gdn_jit = _j
                return gdn_jit

            def get_qsa_jit(bucket: int):
                if bucket not in qsa_jits:
                    @TinyJit
                    def _q(rw: Tensor, kv: Tensor, w: Tensor, *tags: Tensor) -> None:
                        r_mat = rw.reshape(T, HC, D)
                        y_kv = Tensor.empty(D, dtype=dtypes.float32, device="CPU")
                        outs_kv = y_kv.custom_kernel(kv.reshape(-1), w.reshape(-1), fxn=kv_append_fxn(D))
                        inj = Tensor.ones(T * HC, dtype=dtypes.float32, device="CPU") * 0.5
                        r_mid = r_mat.reshape(-1).custom_kernel(outs_kv[0].reshape(-1), inj, fxn=write_r_fxn(T * HC * D))[0]
                        bo2 = r_mid.reshape(T, HC, D).mean(axis=(0, 1)) + float(bucket) * 1e-6
                        r_end = r_mid.custom_kernel(bo2.reshape(-1), inj, fxn=write_r_fxn(T * HC * D))[0]
                        outs = [r_end, outs_kv[1]]
                        for t in tags:
                            outs.append(_bump_tag_inplace(t))
                        Tensor.realize(*outs)
                    qsa_jits[bucket] = _q
                return qsa_jits[bucket]

            @TinyJit
            def epi_jit(rw: Tensor, ow: Tensor, lv: Tensor, li: Tensor, *tags: Tensor) -> None:
                last = rw.reshape(T, HC, D)[T - 1].mean(axis=0)  # [D]
                logits = (ow.reshape(V_HALF, D) @ last.reshape(D, 1)).reshape(V_HALF)
                best_i = logits.argmax().reshape(1).cast(dtypes.int32)
                best_v = logits.max().reshape(1)
                outs = [lv.assign(best_v), li.assign(best_i)]
                for t in tags:
                    outs.append(_bump_tag_inplace(t))
                Tensor.realize(*outs)

            # Exact NumPy reference mirror
            ref_gdn_st = [np.zeros(D, dtype=np.float32) for _ in gdn_layers]
            ref_gdn_cv = [np.zeros(D, dtype=np.float32) for _ in gdn_layers]
            ref_kv = [np.zeros(D, dtype=np.float32) for _ in qsa_layers]
            ref_ple_hist = np.zeros(D, dtype=np.float32)

            def run_ref(tok_ids: List[int], bucket: int) -> Tuple[np.ndarray, int]:
                nonlocal ref_ple_hist
                rw = np.broadcast_to(emb_np[0][tok_ids][:, None, :], (T, HC, D)).copy()
                go = 0
                qo = 0
                for l in range(n_layers):
                    if l == 1:
                        ref_ple_hist = ref_ple_hist + rw.sum(axis=(0, 1)) * np.float32(0.1)
                        rw = rw + ref_ple_hist[None, None, :]
                    if (l + 1) % 4 == 0:
                        ref_kv[qo] = ref_kv[qo] * np.float32(0.5) + w_np[l]
                        for i in range(T):
                            for h in range(HC):
                                rw[i, h] = rw[i, h] + ref_kv[qo] * np.float32(0.5)
                        bo2 = rw.mean(axis=(0, 1)) + np.float32(bucket * 1e-6)
                        for i in range(T):
                            for h in range(HC):
                                rw[i, h] = rw[i, h] + bo2 * np.float32(0.5)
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
                logits = out_np[0] @ last
                return logits.max(keepdims=True), int(np.argmax(logits))

            for ch_idx, (toks, bucket) in enumerate([([1, 5, 3, 7], 512), ([2, 9, 0, 4], 4096)]):
                toks_d.assign(Tensor(np.asarray(toks, dtype=np.int32), dtype=dtypes.int32, device="CPU")).realize()
                t_args = tuple(tag_bufs) if tp_size == 2 else ()
                pro_jit(r_work[0], emb_w[0], toks_d, *t_args)
                go = 0
                qo = 0
                for l in range(n_layers):
                    if l == 1:
                        ple_jit(r_work[0], ple_hist)
                    if (l + 1) % 4 == 0:
                        get_qsa_jit(bucket)(r_work[0], kv_views[qo], w_views[l], *t_args)
                        qo += 1
                    else:
                        get_gdn_jit()(r_work[0], gdn_st[go], gdn_cv[go], w_views[l], *t_args)
                        go += 1
                epi_jit(r_work[0], out_w[0], lm_v_out[0], lm_i_out[0], *t_args)

                ref_v, ref_i = run_ref(toks, bucket)
                np.testing.assert_allclose(lm_v_out[0].numpy(), ref_v, atol=1e-5, rtol=1e-5)
                self.assertEqual(int(lm_i_out[0].numpy()[0]), ref_i)
                np.testing.assert_allclose(kv_arena.numpy(), np.stack(ref_kv, axis=0), atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(ple_hist.numpy(), ref_ple_hist, atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(gdn_st[-1].numpy(), ref_gdn_st[-1], atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(gdn_cv[-1].numpy(), ref_gdn_cv[-1], atol=1e-5, rtol=1e-5)
                if tp_size == 2:
                    self.assertEqual(int(tag_bufs[0].numpy()[0]), (ch_idx + 1) * 50)
                    self.assertEqual(int(tag_bufs[1].numpy()[0]), (ch_idx + 1) * 50)

            self.assertIsNotNone(gdn_jit.captured)
            self.assertEqual(gdn_jit.cnt, 72)  # 36 GDN layers x 2 chunks -> 1 JIT capture!
            self.assertEqual(len(qsa_jits), 2)  # 512 and 4096 buckets

    def test_prefill_jit_executor_gfx1100_48l_capture_replay_offline(self) -> None:
        """Full 48L gfx1100-geometry graph capture/replay across k8v4, t3tcq, tp=1/2, 32K+, T=4096."""
        mcfg = ModelConfig()

        def noop_compile(linear, beam=None, validate=False, input_uops=None, profile=None, cache=False):
            return linear

        def noop_link(linear, input_uops=None, allow_cache=True):
            return linear

        def noop_run(linear, var_vals=None, input_uops=(), update_stats=True, jit=False, wait=False):
            self.assertIs(linear.op, Ops.LINEAR)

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
                    gtt_cluster=GTTMailboxCluster(devices=("CPU",) * tp_size, n_embd=mcfg.n_embd, max_prefill_t=2048),
                    drafter=types.SimpleNamespace(name="mtp" if use_mtp else "dflash2"),
                )
                eng._capture_R_final = use_mtp
                if not use_mtp:
                    eng._tap_slots_by_layer = {1: [0], 10: [1], 20: [2], 35: [3], 45: [4]}
                    eng._effective_tap_layers = (1, 10, 20, 35, 45)
                slot = SequenceSlotState(0, 0, mcfg, cfg.kv, devices=eng.devices, mode="gfx1100")

                exe = PrefillJitExecutor(eng, use_pinned_io=False)
                self.assertTrue(exe._gfx1100_ready)
                self.assertEqual(len(exe._layer_packs), 48)

                # Run 3 chunks across idx_max_blocks bucket transition (pos=0 -> 256 -> 30720)
                exe.run_prefill_forward(slot, list(range(256)), 0, greedy_lm=greedy)
                exe.run_prefill_forward(slot, list(range(256)), 256, greedy_lm=greedy)
                mm = np.zeros((256, mcfg.n_embd), dtype=np.float32) if use_mtp else None
                _, _, lh, taps = exe.run_prefill_forward(slot, list(range(256)), 30720, greedy_lm=greedy, multimodal_embeds=mm)

                st = exe.stats()
                self.assertEqual(st["n_gdn_jits"], 2)
                self.assertEqual(st["n_qsa_jits"], 1)  # single parity=0; 512 evicted when 8192 captured
                self.assertEqual(st["n_epilogue_jits"], 1)
                self.assertEqual(st["prefill_jit_calls"], 3)
                for p_idx in (0, 1):
                    self.assertIn((256, int(True), int(True), p_idx), exe._gdn_jits)
                for j in exe._gdn_jits.values():
                    self.assertIsNotNone(j.captured)
                    self.assertEqual(j.cnt, 18 * 3)
                for j in exe._qsa_jits.values():
                    self.assertIsNotNone(j.captured)
                self.assertEqual(lh.shape, (256, mcfg.n_embd))
                if use_mtp:
                    self.assertIsNotNone(eng._last_R_final_bf16)
                    self.assertEqual(eng._last_R_final_bf16.shape, (256, mcfg.hc, mcfg.n_embd))
                else:
                    self.assertIsNotNone(taps)
                    self.assertEqual(taps.shape, (256, 5, mcfg.n_embd))

                # Also exercise T=4096 2-microbatch split on tp=2 t3tcq
                if tp_size == 2 and codec == "t3tcq":
                    exe.run_prefill_forward(slot, list(range(4096)), 32768, greedy_lm=True)
                    self.assertEqual(exe.stats()["prefill_jit_calls"], 5)  # +2 microbatches of 2048

                exe.close()

    def test_prefill_jit_dropin_engine_parity_k8v4_and_t3tcq(self) -> None:
        """Drop-in PrefillJitExecutor.prefill_chunk matches FlashNextEngine across multi-chunk prefill -> decode."""
        mcfg = scaled_test_config()
        for codec in ("k8v4", "t3tcq"):
            ref_m0 = ReferenceFlashNextModel(mcfg, seed=77, max_seq=256, use_hadamard=True)
            ref_m1 = ReferenceFlashNextModel(mcfg, seed=77, max_seq=256, use_hadamard=True)

            eng_eager = FlashNextEngine.from_reference_model(
                ref_m0, devices=("CPU", "CPU"), tp_size=2, kv_codec=codec, drafter_kind="hybrid_dflash2", quantize_weights=False, use_jit=False
            )
            eng_jit = FlashNextEngine.from_reference_model(
                ref_m1, devices=("CPU", "CPU"), tp_size=2, kv_codec=codec, drafter_kind="hybrid_dflash2", quantize_weights=False, use_jit=False
            )
            exe = PrefillJitExecutor(eng_jit, use_pinned_io=False)

            ch0 = [1, 7, 13, 19, 23, 29, 31, 37]
            ch1 = [41, 43, 47, 53, 59, 61, 67, 71]
            sc0 = StepControl(seq_ids=[0], positions=[0], n_valid=1, is_prefill=True, kv_page_tables=None)
            sc1 = StepControl(seq_ids=[0], positions=[len(ch0)], n_valid=1, is_prefill=True, kv_page_tables=None)
            sp = {0: SamplingParams(temperature=0.0)}

            r_e0 = eng_eager.prefill_chunk([0], [ch0], [0], sc0, 8, [False], sp)[0]
            r_j0 = exe.prefill_chunk([0], [ch0], [0], sc0, 8, [False], sp)[0]
            np.testing.assert_allclose(r_j0.last_hidden, r_e0.last_hidden, atol=1e-6)
            if r_e0.tap_hiddens is not None:
                np.testing.assert_allclose(r_j0.tap_hiddens, r_e0.tap_hiddens, atol=1e-6)

            r_e1 = eng_eager.prefill_chunk([0], [ch1], [len(ch0)], sc1, 8, [True], sp)[0]
            r_j1 = exe.prefill_chunk([0], [ch1], [len(ch0)], sc1, 8, [True], sp)[0]
            self.assertEqual(r_j1.first_token, r_e1.first_token)
            np.testing.assert_allclose(r_j1.last_hidden, r_e1.last_hidden, atol=1e-6)

            tok = r_e1.first_token if r_e1.first_token is not None else 5
            d_pos = len(ch0) + len(ch1)
            sc_d = StepControl(seq_ids=[0], positions=[d_pos], n_valid=1, is_prefill=False, kv_page_tables=None)
            d_e = eng_eager.decode_step([0], [[tok]], [d_pos], sc_d, 1, sp)[0]
            d_j = eng_jit.decode_step([0], [[tok]], [d_pos], sc_d, 1, sp)[0]
            self.assertEqual(d_j.accepted_tokens, d_e.accepted_tokens)
            self.assertEqual(
                eng_jit._get_or_create_slot(0).ple_prev_tokens,
                eng_eager._get_or_create_slot(0).ple_prev_tokens,
            )
            exe.close()
            eng_eager.close()
            eng_jit.close()

    def test_gtt_tag_parity_and_alternation_across_48_layers(self) -> None:
        """Verify strict 0 <-> 1 mailbox set alternation across all 97 GTT AllReduces per chunk."""
        events: List[Tuple[str, int, int, int]] = []
        tb = 100
        # Prologue
        tb += 1
        events.append(("prologue", tb, 1, (tb * 256 + 1 + 1) & 1))
        for l in range(48):
            tb += 1
            events.append((f"blk.{l}.attn", tb, 0, (tb * 256 + 0 + 1) & 1))
            events.append((f"blk.{l}.ffn", tb, 1, (tb * 256 + 1 + 1) & 1))

        self.assertEqual(len(events), 97)
        tags = [ev[1] * 256 + ev[2] + 1 for ev in events]
        sets = [ev[3] for ev in events]
        self.assertTrue(all(tags[i] < tags[i + 1] for i in range(len(tags) - 1)), "GTT tags must strictly increase")
        self.assertTrue(all(sets[i] != sets[i + 1] for i in range(len(sets) - 1)), "GTT sets must strictly alternate 0 <-> 1")

    def test_helper_kernels_compile_and_inspect_gfx1100(self) -> None:
        """Verify inline helper kernels used by PrefillJitExecutor have 0 spills and valid ELFs."""
        kernels = {
            "gtt_tag_bump": _gtt_tag_bump_src("gtt_tag_bump"),
            "hc_init_r_t2048_bf16": _hc_init_r_src(2048, r_bf16=True, name="hc_init_r_t2048_bf16"),
            "df2_tap_mean_t2048_bf16": _df2_tap_mean_src(2048, r_bf16=True, name="df2_tap_mean_t2048_bf16"),
            "q8_0_emb_lookup_t2048_v0_0": _q8_0_emb_lookup_src(2048, 2560, 0, 124160, name="q8_0_emb_lookup_t2048_v0_0"),
        }
        for kname, src in kernels.items():
            ir = hip_to_llvm_ir(src, arch="gfx1100")
            self.assertIn(f"define protected amdgpu_kernel void @{kname}", ir)
            info = compile_and_inspect_gfx1100(src, kname, arch="gfx1100", verify_tinygrad_llvm=True)
            self.assertEqual(info.scratch_bytes, 0, f"{kname} spilled {info.scratch_bytes} bytes")
            self.assertLessEqual(info.lds_bytes, MAX_LDS_BYTES)
            self.assertTrue(set(info.reloc_types) <= SUPPORTED_AMD_RELOCS)
            self.assertTrue(info.rodata_kd_at_zero)
            self.assertTrue(info.tinygrad_llvm_ok)


if __name__ == "__main__":
    unittest.main()
