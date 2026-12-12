"""RDNA3 (gfx1100) TQ2_T MoE decode & FP16 WMMA prefill, router top-10 + EP=2 grouping, and shared expert kernels.

Exact Qwen3.8-Flash-Next Gyro-M-v2 MoE geometry (EP=2 across 2x RX 7900 XTX):
  - n_embd = 2560, n_ff = 640, n_ff_shexp = 640, n_expert = 512 (256 local experts/card), top_k = 10
  - Hadamard block = 128 (0-LDS Wave32 in-register FWHT-128)
  - TQ2_T block = 128 weights in 34 bytes (f16 d + u8 qs[32]), expert blob = 1,305,600 bytes:
      gate: [0, 435200)      (640 rows x 20 blocks x 34 B = 680 B/row)
      up:   [435200, 870400) (640 rows x 680 B/row)
      down: [870400, 1305600)(2560 rows x 5 blocks x 34 B = 170 B/row)
  - Exact 2048-entry TQ_LUT_I8 & TQ_LUT_I8_SCALE copied verbatim from Strata tq_lut_i8.cuh.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from tinygrad import Tensor, dtypes
from tinygrad.renderer import Estimates

from flash_next.kernels.compiler import (
  RDNA3_PRELUDE,
  get_device_arch,
  make_program_fxn,
)
from flash_next.kernels.q8_linear import Q8_0_BLOCK_BYTES, Q8_1_BLOCK_BYTES


N_EMBD = 2560
N_FF = 640
N_EXPERT = 512
N_EXPERT_LOCAL = 256
TOP_K = 10
HAD_BLOCK = 128
TQ2_BLOCK_ELEMS = 128
TQ2_BLOCK_BYTES = 34
GU_ROW_BYTES = (N_EMBD // TQ2_BLOCK_ELEMS) * TQ2_BLOCK_BYTES  # 680
D_ROW_BYTES = (N_FF // TQ2_BLOCK_ELEMS) * TQ2_BLOCK_BYTES     # 170
UP_OFF = N_FF * GU_ROW_BYTES                                  # 435200
DOWN_OFF = 2 * UP_OFF                                         # 870400
EXPERT_BLOB_BYTES = DOWN_OFF + N_EMBD * D_ROW_BYTES           # 1305600

TQ_LUT_I8_SCALE: float = 3.984375 / 127.0
TQ_LUT_I8_SCALE_C: str = "(3.984375f / 127.0f)"

# Exact 2048-entry int8 trellis codebook verbatim from Strata tq_lut_i8.cuh
TQ_LUT_I8: Tuple[int, ...] = (
  0xecd6, 0x27f2, 0x76d3, 0xed2e, 0xf815, 0x2e1f, 0x25eb, 0x1bdb, 0xed27, 0x30e3, 0xe41a, 0x2dd5, 0x1ec7, 0x0df8, 0xfef8, 0x0b4f,
  0x16bb, 0x16cf, 0xe9eb, 0x2415, 0xd155, 0xd8f5, 0x41f8, 0x361e, 0x41f3, 0xcf1c, 0xf72d, 0xedee, 0x13f6, 0x0906, 0x1208, 0x13e7,
  0x1dd9, 0x2a07, 0x263a, 0xea05, 0x160e, 0xf2f2, 0xd3cc, 0xd0da, 0x430d, 0x35f6, 0x1623, 0xd5f3, 0x0b36, 0xe158, 0xfa04, 0x06ef,
  0xe0f5, 0xfc27, 0x3b14, 0xf91e, 0xf3fb, 0x0701, 0xebe2, 0xff0a, 0x0fbc, 0x2406, 0x2303, 0x0304, 0xd502, 0x320f, 0x27ec, 0x13da,
  0xd206, 0xd80e, 0x13ca, 0x11eb, 0x0408, 0x0d0f, 0x3a04, 0xcb19, 0xdd20, 0xd9e3, 0x24ff, 0xed12, 0x0803, 0xf20d, 0xede2, 0x15eb,
  0x1615, 0xf51c, 0x95fd, 0xe80a, 0xf208, 0xfa11, 0xfcee, 0xdd19, 0x0b18, 0x0747, 0xfb12, 0xfcfb, 0xf4fe, 0x2a20, 0xf5fa, 0xe0f8,
  0x3a29, 0x13dd, 0xf2ed, 0xd103, 0x01cb, 0xe322, 0x031e, 0xfa6f, 0x07f5, 0xd312, 0x0b03, 0x11ed, 0xf318, 0xd537, 0xd60c, 0x1019,
  0x0414, 0x1010, 0xdf00, 0x0c01, 0xef03, 0x12ef, 0x2520, 0x0fac, 0x38f8, 0x23c0, 0x1bd3, 0x00fb, 0xf3e9, 0xf711, 0xff19, 0xe8da,
  0x21d8, 0x0a04, 0xd2dd, 0xd1e1, 0xebf7, 0xd3f5, 0xd20a, 0x3d1f, 0x1f18, 0x02f3, 0x1b40, 0x0c2a, 0xf405, 0xe2d7, 0x26fb, 0xf918,
  0x2af6, 0x01fa, 0xcc11, 0xf0dc, 0xfb06, 0x05e1, 0x10db, 0x0310, 0x559c, 0x19d9, 0xd22d, 0x22fa, 0xc041, 0xfb1f, 0x10d6, 0xffeb,
  0x2823, 0x680b, 0xdbe9, 0x0bea, 0xfce8, 0xe00c, 0x16f3, 0x0123, 0xf3fd, 0x2eee, 0xf40c, 0x070d, 0x1b15, 0xf5e4, 0xff38, 0x2227,
  0xfa4b, 0xe7e6, 0x2ad1, 0x2010, 0xd9d4, 0x0de7, 0xcff0, 0xd4e7, 0x091e, 0xf0a4, 0x0f09, 0x00f7, 0x09ea, 0xeaf8, 0x0614, 0x30ff,
  0x2f01, 0xd215, 0xf8f1, 0xf5e8, 0xb1ed, 0x0fd4, 0x360d, 0x22d0, 0x0e1b, 0x4709, 0x03d3, 0x261b, 0xff0e, 0xdbdb, 0xf600, 0x060a,
  0xfb43, 0x08e5, 0xda2f, 0xdddd, 0x1b39, 0x1812, 0x272d, 0xccee, 0xf120, 0xe4ef, 0xe60e, 0x0af4, 0xc60a, 0xd8ec, 0x0ff5, 0xd8ef,
  0x16c8, 0x2b37, 0x1fe3, 0xf0c4, 0x1545, 0x04fc, 0xf3dc, 0x020a, 0xe021, 0x06c2, 0xf21a, 0xd3eb, 0x221b, 0x0f12, 0x312e, 0x01f0,
  0xccff, 0xf1f4, 0xdb13, 0xeb19, 0x0ad1, 0xf51e, 0x0416, 0x00fd, 0x1ff0, 0x0318, 0xe3e3, 0xfbd3, 0xe510, 0x040f, 0xe5d4, 0x092b,
  0xe728, 0xecfd, 0xf2d0, 0xf6bb, 0x040c, 0x17ed, 0x34ed, 0x134d, 0xfee6, 0xfaf3, 0xf4b5, 0x2811, 0x0006, 0xe208, 0xefe6, 0x3511,
  0xeeaf, 0x03d0, 0xed00, 0x0cf6, 0xfc11, 0x09dc, 0x052b, 0x0eb5, 0x40fc, 0x3525, 0xf4d6, 0x2f28, 0x0639, 0x05eb, 0x03f0, 0xf3f9,
  0x0af1, 0x9be8, 0x24df, 0x0ccb, 0x49af, 0xc705, 0x06d0, 0x04f4, 0x0b23, 0x0507, 0x9b21, 0xe125, 0x0109, 0x520f, 0x0605, 0xfd03,
  0xc2e1, 0xcdfb, 0xe3fb, 0xc828, 0x18d2, 0x0141, 0x16f1, 0xbae1, 0x01e5, 0x2ff3, 0xfed7, 0x2f58, 0x2c31, 0xfefc, 0xf613, 0x88eb,
  0x28c9, 0xfafe, 0xcb03, 0xe1cf, 0x1ac5, 0x2ce0, 0x0bf6, 0xbe11, 0xf0ec, 0x1e07, 0x1bf2, 0xf413, 0x25f8, 0x3900, 0x02ee, 0x15f9,
  0x3ad2, 0x17df, 0x04de, 0xecf8, 0x24b9, 0xf8f3, 0xf229, 0xf310, 0xcaf9, 0x07e7, 0xf01b, 0xcef8, 0x4aea, 0xe7f4, 0xf41c, 0x15d4,
  0x03e7, 0xede4, 0xfd02, 0x12d4, 0xbffe, 0x230d, 0xe504, 0xf914, 0xc307, 0xfffe, 0x13fc, 0x0a28, 0xfd1d, 0xfa54, 0xe7f9, 0x1802,
  0xef47, 0xf7e9, 0xe800, 0xd6f9, 0x04e5, 0x3409, 0xf300, 0xd806, 0xddef, 0x3b9f, 0xcc2d, 0x0715, 0xeb00, 0x0f35, 0x14fd, 0x2bf0,
  0x0817, 0x5ec1, 0xf737, 0xeee9, 0xb30d, 0x46f5, 0x23e6, 0x1beb, 0xf031, 0xfb0b, 0x22ed, 0xfc00, 0x0519, 0xeb02, 0x3be1, 0x30ed,
  0xb9f9, 0xda4f, 0x1c09, 0xd814, 0x12df, 0xd83c, 0xfc08, 0xee24, 0xec0d, 0x0cef, 0xde0d, 0x18f3, 0x24f9, 0xf104, 0x0b07, 0x1529,
  0xc314, 0x2fc0, 0xfc19, 0x2ccd, 0xd090, 0x29fb, 0xf111, 0x1b4f, 0xbeed, 0x31ea, 0xd1e5, 0xf0d6, 0xcff4, 0xfeec, 0x1040, 0x6e2a,
  0xfaf9, 0xfebd, 0xb9d7, 0x0ef2, 0x06e5, 0xf015, 0x0617, 0xf7d8, 0x2310, 0xe414, 0x121d, 0xff02, 0xf71d, 0x269c, 0x1bfa, 0xcc0e,
  0x0a63, 0x1f1b, 0x0f1f, 0x27da, 0x411b, 0xc21a, 0xe9f0, 0xc8c4, 0xfff2, 0xf420, 0xf036, 0xdb0a, 0x13e5, 0xebf4, 0x3930, 0x04f0,
  0xdbfe, 0x2ce4, 0xd6db, 0xe0e3, 0xe91a, 0xfd0f, 0xc8ea, 0xddd0, 0x0be8, 0x0ee4, 0xf822, 0x23ee, 0x3319, 0xed1a, 0x090a, 0x234c,
  0xdecc, 0x00e7, 0xf2ea, 0xe011, 0x18f7, 0xb05a, 0x0324, 0x1bde, 0x190e, 0x0ef4, 0x21e9, 0xfbe1, 0x07fa, 0x2116, 0xf511, 0x2927,
  0x3dea, 0xfb30, 0x1125, 0xfd09, 0x1a1e, 0x07e3, 0x1b0a, 0xe8f2, 0x0eda, 0x0cee, 0x1ad0, 0x0f1d, 0x14f2, 0xf4f7, 0x0f06, 0x1215,
  0x02f1, 0xefe0, 0xe215, 0x12f2, 0x0212, 0x0cfe, 0x1be9, 0xedf4, 0x3fba, 0xef1e, 0x1eec, 0xf1fc, 0x21e4, 0x16f6, 0xb3e5, 0xd1f7,
  0xbfe7, 0xdb10, 0x1bf8, 0x3202, 0xed1e, 0x1a13, 0xf225, 0x10e4, 0xfbe6, 0xfb15, 0xef11, 0x0c17, 0x021c, 0x1e0f, 0x10ff, 0x5df0,
  0x1b04, 0xffdb, 0x0ec7, 0x09ef, 0xd5f7, 0xf6fd, 0xe5ed, 0xd5ff, 0x2633, 0x0800, 0x21fe, 0x00e9, 0xf416, 0xedf1, 0x0401, 0x01d6,
  0xe520, 0x0cf1, 0xf60e, 0xfbef, 0xb5cc, 0x31f1, 0x31fc, 0x1ddf, 0x06a9, 0x0c0d, 0xf2f7, 0xf81a, 0x4604, 0xd6ed, 0x171e, 0xfdcb,
  0xfb1c, 0x0dfc, 0xe5d1, 0xd50f, 0x26dd, 0x030b, 0xe82b, 0xfeea, 0xf9c5, 0xab0b, 0x0707, 0xf1e8, 0x1022, 0x0720, 0xdf1e, 0xd71d,
  0x17e9, 0xe506, 0x0cfa, 0xfd14, 0xf2ef, 0xe1e6, 0x0e08, 0xabfc, 0xf11c, 0xdef7, 0xf5c4, 0xdb24, 0x23da, 0xfb17, 0xf50f, 0xdaf4,
  0x381b, 0x0abf, 0xf312, 0x07eb, 0xd2ef, 0x5118, 0x00d9, 0x0210, 0xfffa, 0x2df7, 0xf6ed, 0xf30e, 0x0efa, 0x0ffe, 0xdc2c, 0xeae8,
  0x0723, 0xfca7, 0xd4d7, 0x311d, 0xf3e6, 0x0a02, 0x01f9, 0xc24e, 0xf4f0, 0x1a26, 0xfa08, 0x0e21, 0x4aff, 0x22f0, 0x0532, 0xe8e9,
  0xe624, 0xfd16, 0xe7c1, 0x2c09, 0xc3f5, 0x06ed, 0x091c, 0xf52a, 0x022d, 0x2b17, 0x1bf6, 0x1ffd, 0x00d2, 0x11e9, 0xb1dd, 0x1631,
  0xff2e, 0xbfc7, 0x17eb, 0x3e0c, 0x2af8, 0x20db, 0x07d6, 0x0a3b, 0x1132, 0xef08, 0x000f, 0x10f3, 0x38b0, 0x13eb, 0x1ff7, 0xe706,
  0x12c6, 0x0bc4, 0xdeed, 0x48d4, 0xfbf3, 0xe5fe, 0xeb21, 0x19ec, 0x38f4, 0xe512, 0x36bc, 0xe6f2, 0xfbea, 0xf702, 0x2fe7, 0x1bcd,
  0x12f7, 0x232b, 0x23f6, 0xf0cd, 0x0230, 0xde31, 0xf20b, 0x2dc7, 0x06d9, 0x03f8, 0xeefe, 0xf407, 0xf50a, 0x17e6, 0xc7f2, 0x03d9,
  0x4134, 0xe3eb, 0x0309, 0x1c47, 0xea1e, 0xd921, 0x2135, 0x14d1, 0x3214, 0x30df, 0xe80f, 0xed07, 0x0931, 0x0ae6, 0x29e5, 0xcdea,
  0xa204, 0xd0d0, 0x04f2, 0xcd24, 0x2e0b, 0xf4f5, 0xf6f8, 0xf9fa, 0x16f8, 0x28d6, 0x1c17, 0xd701, 0x2bd9, 0xf4ee, 0xf60c, 0x0bf7,
  0x1313, 0x17ef, 0x1fff, 0x24fc, 0x0302, 0xf8e3, 0xe102, 0xd725, 0xe229, 0xd0ec, 0x2b11, 0xb2f5, 0x0923, 0x01ea, 0x11d1, 0x3938,
  0x21f7, 0xc9fd, 0x0119, 0xf0fe, 0xf646, 0xfa23, 0xe50b, 0xe206, 0x2f12, 0xf109, 0xe81f, 0x00f1, 0xec0f, 0x26d3, 0x1127, 0x0404,
  0x0afe, 0x43e9, 0xdc03, 0xc9f5, 0x0b09, 0x1e0a, 0x070b, 0x1835, 0xed40, 0x0b2e, 0xe20b, 0x100b, 0xdee6, 0x08fb, 0x2200, 0x19d5,
  0xe8b4, 0xd745, 0xee21, 0x0e13, 0x0201, 0x0d1d, 0xbe0a, 0x45cb, 0xffde, 0xc932, 0xe3fe, 0x4df2, 0x0ff8, 0xe4f7, 0x0825, 0x1be6,
  0x14df, 0xb5c0, 0xefee, 0x0113, 0x46ef, 0x65fc, 0x231e, 0x20e6, 0xe6fb, 0xf42d, 0x2fd1, 0x1407, 0x4b0d, 0xe40e, 0xe2fc, 0xa1f7,
  0x493b, 0xfd2d, 0x0015, 0x4add, 0x19f9, 0x1104, 0xf305, 0x8111, 0xfff0, 0x04dc, 0xca0a, 0x2706, 0xfd3d, 0xf12d, 0x11f5, 0x1111,
  0x04d7, 0xf9e8, 0xf2d3, 0x1bee, 0xcf0c, 0x0c11, 0x2501, 0xd521, 0x0b05, 0x1c1c, 0x36e4, 0x23c6, 0x0f2a, 0xd6c6, 0x1520, 0x2009,
  0xe409, 0xe6c6, 0xeb64, 0xb61c, 0x07f2, 0x05f5, 0xed0b, 0x2daa, 0x24f1, 0xf7eb, 0x2103, 0x03fd, 0xe6dd, 0xfbce, 0x33db, 0x3f25,
  0xe1c4, 0x3fee, 0x4c1f, 0xe31f, 0x26ee, 0xfae4, 0x1419, 0x27fd, 0xd4d3, 0xd3fc, 0xec2b, 0xd514, 0x03f6, 0xcf33, 0x0d09, 0xf2e4,
  0xc30e, 0x09fc, 0x10fa, 0x08e9, 0x3716, 0xf2f4, 0x1302, 0x000d, 0x2add, 0xf1f1, 0xecec, 0x0c1f, 0xd5b9, 0x16d9, 0x28e0, 0x0107,
  0x52d8, 0xf0c9, 0x35f1, 0x0af2, 0x2508, 0xe4f2, 0xdfd9, 0x1435, 0x1fe9, 0x0e15, 0x16e1, 0x3f40, 0xea3a, 0xcf17, 0xf9f7, 0x051b,
  0x4cf9, 0x1e21, 0x1718, 0x5128, 0xe20d, 0x1924, 0x20f5, 0x1b29, 0xef85, 0x0d03, 0xd4f9, 0x2cfa, 0x25d7, 0x090f, 0xf525, 0x4d07,
  0x4201, 0xff03, 0xed14, 0x2007, 0xe3dd, 0xdfe0, 0x010f, 0x2ff6, 0x3601, 0xd2f2, 0xe426, 0x0329, 0xc2bc, 0x0ec2, 0xfd07, 0x29bc,
  0x023b, 0x1c0f, 0xbd05, 0x1311, 0xfe21, 0xe9e1, 0x1503, 0x4b14, 0x0011, 0xe804, 0x1a0c, 0x1217, 0x38e9, 0xdac0, 0x15e6, 0xfef4,
  0x0a00, 0xe3f8, 0xf1e1, 0x08e1, 0xf3bf, 0x08ff, 0x2db5, 0xf2ff, 0xd9e9, 0xf804, 0x040a, 0xc127, 0x098e, 0xd224, 0x180f, 0xfe15,
  0xd61a, 0xf698, 0xc302, 0xebdb, 0x06e9, 0x12fe, 0x0804, 0xec32, 0x05e7, 0xbd18, 0xf71b, 0xf106, 0xc6af, 0xfcfc, 0x0321, 0xdd1c,
  0x14f4, 0x3cf1, 0xc71c, 0x2787, 0x0125, 0xd00f, 0xb926, 0xaa39, 0x0a20, 0x28f6, 0x04bd, 0x11f9, 0xdba4, 0x3708, 0xfe00, 0xf123,
  0xe9f5, 0x02e8, 0xfe11, 0x59fe, 0x1409, 0x21a7, 0xf102, 0xcc15, 0xd6fc, 0x1b2d, 0x23eb, 0x0528, 0xdd10, 0xef05, 0x290f, 0x435d,
  0x20f9, 0xde05, 0xedfa, 0x2a45, 0x0120, 0xa8f0, 0x052e, 0xd6ea, 0xeb07, 0xd013, 0xb90d, 0xdd08, 0xb714, 0x1425, 0x95cf, 0xf810,
  0x1dfe, 0x01ec, 0xd30d, 0x39ee, 0xaf04, 0x18f1, 0x1d05, 0x05f9, 0x1706, 0x040d, 0xe014, 0x08ee, 0x20ee, 0xe711, 0x041d, 0x127a,
  0xfb0d, 0xecf0, 0xd1e9, 0x64e2, 0x090e, 0xa71e, 0x0610, 0x4512, 0x2be7, 0x0de9, 0x1016, 0x10ec, 0x0e0d, 0xf82a, 0x26e5, 0xfdd1,
  0xfb02, 0x12e1, 0xcae5, 0x2b0c, 0x250b, 0x2aea, 0x260f, 0x412c, 0x140f, 0x051f, 0xfafb, 0x1a08, 0xf216, 0x0b13, 0xeccc, 0xcea2,
  0xcccc, 0xeb16, 0xfa1a, 0x0a0d, 0xdaf1, 0xf5fc, 0xe8ca, 0x4fe3, 0xb347, 0xc661, 0x0a08, 0xf60f, 0xf7f6, 0x1d35, 0xffe8, 0xe90d,
  0x08f9, 0x203b, 0xef19, 0x30d8, 0xdcb9, 0xe00e, 0x0d01, 0x010c, 0xe8f7, 0x19ee, 0xd704, 0x120f, 0xee1c, 0xff21, 0x00ee, 0xfcf9,
  0xfc0f, 0xfbb7, 0x5d08, 0x09f1, 0xe62f, 0xeafc, 0x0e3a, 0x6ceb, 0xf5dd, 0x0b1d, 0x2cf4, 0x01ff, 0xfe1b, 0x26ce, 0xe6ef, 0x0aee,
  0xea2f, 0x16a5, 0xa72a, 0x33f9, 0xd8f2, 0xe6aa, 0x2f17, 0xf5c8, 0xece7, 0x0c1b, 0xe9fb, 0x19e7, 0xfac9, 0xe59a, 0x1829, 0x1401,
  0x22f4, 0xe0fe, 0x0fe9, 0xf408, 0xd6e0, 0x1102, 0x19ea, 0xead8, 0x19c0, 0xfd0d, 0x7714, 0x1357, 0x2e1a, 0xeef8, 0xfb35, 0x2205,
  0x1dea, 0x2cfc, 0x09f5, 0xf43b, 0x1219, 0xddfc, 0xea11, 0xf8ed, 0x0feb, 0xe84e, 0x4719, 0xdff1, 0xfddd, 0xe818, 0x323a, 0xde28,
  0x34ea, 0xf118, 0xdd0b, 0xe61a, 0xd507, 0xe925, 0x06d4, 0xd9d8, 0xe6f7, 0xe0dc, 0xea0e, 0xccf6, 0xfad9, 0x1f05, 0xe538, 0xc21f,
  0xc4fd, 0x02fc, 0x9432, 0x51cc, 0xda1d, 0xd72c, 0x0f0e, 0x1916, 0xda03, 0x2628, 0x390b, 0xfb5f, 0x33e6, 0x31f8, 0x0336, 0xdcfa,
  0xbd20, 0xe4da, 0x2213, 0x201e, 0x0117, 0xebd1, 0x0e46, 0xfdf0, 0xc813, 0x100c, 0x2902, 0x10e8, 0x1006, 0x16e4, 0xf5ea, 0x0df0,
  0x1dee, 0x0911, 0xf41a, 0x1ebd, 0x001e, 0xd1fe, 0x0b40, 0x08fd, 0x22d4, 0x1d1e, 0x12e3, 0xe81c, 0x3c08, 0x000a, 0xff1d, 0x2424,
  0xef27, 0x1417, 0xe417, 0xfaec, 0xe21c, 0x571f, 0x060e, 0xdcf8, 0x15e8, 0xe617, 0x58e3, 0x07f4, 0xe1e9, 0x270c, 0xdaf6, 0xfe31,
  0xe902, 0x0522, 0x080a, 0xf6d0, 0x1cf4, 0x0ed7, 0x0e24, 0xed18, 0x693e, 0xc70f, 0x2517, 0xf83e, 0xe2ee, 0xf916, 0xf4d9, 0xf813,
  0x4827, 0xeff2, 0xd21a, 0xf909, 0x031a, 0xf434, 0x33cb, 0x17fb, 0xe7ff, 0xd020, 0xff17, 0xd531, 0x5c2c, 0xca07, 0xdefa, 0xeaf2,
  0x2d06, 0x1a11, 0x2914, 0xcf01, 0xe9cf, 0xe1f0, 0x0be1, 0xafd4, 0xfdf4, 0xefb9, 0xf7ae, 0xf113, 0x1be4, 0x1008, 0x1900, 0x1af6,
  0x34e1, 0xdcf2, 0x4949, 0x08cd, 0x172d, 0x0047, 0x22fc, 0xe036, 0x2715, 0x3543, 0xf920, 0xfadc, 0x2c03, 0xe2c9, 0xe213, 0xfbdf,
  0xf9ef, 0x35fb, 0x1ddc, 0x04e3, 0x0ef7, 0x13ce, 0xfeee, 0xe51d, 0x071b, 0x0da0, 0x0e0b, 0x034e, 0xfbf5, 0xcee6, 0xfcff, 0x03fa,
  0x3fc4, 0x14ef, 0x07de, 0xf30a, 0x09f7, 0xf00e, 0xf733, 0x060c, 0x0813, 0xea14, 0x5b14, 0xfaf1, 0x140d, 0xffb0, 0xd9cb, 0xeedd,
  0xef3b, 0x122b, 0xfdfe, 0xd901, 0xef13, 0xb9e9, 0xf71f, 0x1797, 0x5407, 0x131b, 0x1de5, 0xf61a, 0x2b2b, 0xeff5, 0x0102, 0xd80b,
  0xf70a, 0xf4cc, 0xfd17, 0xfef6, 0x090c, 0x150a, 0x04ec, 0x0ce5, 0x2512, 0x130c, 0xd8f8, 0x04ee, 0x0ddc, 0x0612, 0xe601, 0x0603,
  0x29f1, 0xcf4a, 0xf4e2, 0x22e1, 0xe2f4, 0x2001, 0x02c2, 0xf80b, 0x11fc, 0x05f3, 0xfa28, 0xf518, 0x38d8, 0x0c08, 0x3008, 0x3bcb,
  0xff05, 0xf906, 0x0600, 0x24b1, 0xec09, 0x1113, 0x001b, 0x02b7, 0xfec7, 0x0eef, 0x09b9, 0x161a, 0x17cc, 0xbef4, 0xe7e3, 0x1904,
  0xe3e7, 0x29f4, 0x1c0c, 0x1b20, 0x1af0, 0x15fb, 0xedf6, 0x0cd4, 0xfc04, 0x14b5, 0xe714, 0xe049, 0x0ceb, 0xb49e, 0xe5e5, 0x00f8,
  0xc6dc, 0xdc00, 0xeeeb, 0xff08, 0x0658, 0x0af9, 0xee15, 0xe52b, 0xff23, 0x09d3, 0x16c4, 0x160c, 0xe834, 0xbed0, 0x06dc, 0x29e2,
  0xdbeb, 0xc3f0, 0xfa0b, 0x08f7, 0xe4e9, 0x0ffc, 0x20fb, 0x2efe, 0x06f6, 0xeafe, 0x1a1a, 0x2d6a, 0x3305, 0x030f, 0x0307, 0xf1e5,
  0x07f0, 0xe22e, 0xcf28, 0xd8cf, 0xcad8, 0x0de2, 0x4015, 0x0e10, 0x1e30, 0xf902, 0xbd2e, 0xf9bf, 0x1808, 0xee0d, 0xfee2, 0xd428,
  0xeefc, 0xe1bf, 0xf9e1, 0x2bed, 0x03e1, 0x14ed, 0x1af4, 0xb706, 0x3c18, 0x0e05, 0x9612, 0xfbf7, 0x3cf6, 0xfa00, 0x0ce3, 0xe70b,
  0x00ce, 0xd5f0, 0xf303, 0xae16, 0x0f02, 0xccf2, 0x2342, 0x09e8, 0xebea, 0xefea, 0xc5e6, 0xf0f6, 0xf24e, 0x2600, 0x1a02, 0xc337,
  0x19fb, 0xe009, 0x063f, 0x002b, 0xf000, 0x071d, 0x0d31, 0xe02c, 0xda28, 0xf40d, 0xee0f, 0x24f3, 0xe8f0, 0xfd0b, 0x04cd, 0x04e9,
  0x29fd, 0xf8fe, 0x54f7, 0xf622, 0x0bfc, 0xe0f3, 0x1fe1, 0x2818, 0x0b0e, 0x18dd, 0xf323, 0x1322, 0xfd05, 0xe9d4, 0x0efe, 0x029e,
  0xf7db, 0x1239, 0xf4f3, 0x1d00, 0xfdf2, 0xfe26, 0xd517, 0xe400, 0x101b, 0xe0ef, 0xb8b2, 0x1611, 0xf925, 0x0e00, 0xe946, 0x0625,
  0x0811, 0x0d12, 0x2df1, 0xf9f5, 0xf6e6, 0x07c6, 0xec10, 0xc42d, 0x0fde, 0xfde0, 0x2c24, 0x1819, 0x42dd, 0x3321, 0xfcda, 0x06fc,
  0xc7ee, 0xfce4, 0x0919, 0xdefe, 0x2c3f, 0xc717, 0xfdc2, 0xeff0, 0x0ff1, 0xf314, 0x15dc, 0xeb0b, 0xd9de, 0x09e3, 0x0028, 0x0502,
  0xdef4, 0x0719, 0x1303, 0x22dd, 0xe9e5, 0x14e3, 0xecc6, 0xfa0f, 0x0df5, 0x181c, 0x19e2, 0x03c7, 0x10f7, 0xd23e, 0x3f10, 0xf608,
  0xca42, 0xfb2a, 0x13e9, 0x0cf3, 0x1bd7, 0x173a, 0xecdf, 0xf10f, 0xdafc, 0x12f4, 0x13f0, 0xf9fc, 0xe5f9, 0xeaee, 0xc5cc, 0x26f5,
  0xb8f1, 0x0412, 0xe478, 0x0106, 0xf8de, 0x1ed6, 0xf240, 0x3a4d, 0x151d, 0x5a52, 0x1a30, 0xf6f2, 0xdd15, 0x0e27, 0xf0f8, 0x0d06,
  0x1814, 0x13f9, 0xf616, 0xdffc, 0xff0c, 0x163f, 0xb22e, 0x1100, 0x1b00, 0xda07, 0xeed9, 0x5fd5, 0xd8e6, 0xa9e5, 0xf4df, 0xdbe5,
  0xe2b8, 0x563b, 0xcb20, 0x3923, 0x50ff, 0xcfc7, 0x17db, 0xe0ec, 0x17f9, 0x641c, 0xfdf6, 0x0a0b, 0x1405, 0xa7c9, 0x11e6, 0xec24,
  0xf724, 0x2208, 0x0fe6, 0x00f5, 0x40d4, 0x3f04, 0x1f2b, 0x102e, 0x09df, 0xee2a, 0x1120, 0xe916, 0xf1d9, 0xfc1b, 0x06f2, 0x1604,
  0x2b00, 0x1f0c, 0xe310, 0xf9ea, 0x1bb6, 0x4b30, 0x08d9, 0xee09, 0x0b25, 0xfed4, 0xffe4, 0xfb09, 0xf705, 0xe200, 0xf730, 0x4421,
  0x1609, 0xecf2, 0x13d7, 0x4bc0, 0xe342, 0x3234, 0xf21e, 0x1e03, 0xfd12, 0x1b06, 0xea28, 0x0a15, 0xe104, 0x10d9, 0xdf02, 0x142e,
  0xe2f6, 0x12fb, 0xef17, 0xf9d6, 0xe6eb, 0x0d2d, 0x2efa, 0x0d19, 0x271d, 0xcffe, 0x1ed3, 0x0c0b, 0x0728, 0x03ea, 0x0eed, 0x1cf0,
  0xd2c0, 0xedc0, 0x072e, 0x09f3, 0x0808, 0xb3fe, 0x280a, 0x180d, 0x03ff, 0x1df6, 0x10e2, 0xf7fb, 0xfefa, 0x23cb, 0xdeea, 0x1ecf,
  0xc4d5, 0x14f7, 0x07b2, 0x0508, 0x46e4, 0xcfd5, 0xdd12, 0xe007, 0x2f04, 0xf800, 0x1906, 0xe5cd, 0x26e2, 0x35d0, 0xdc05, 0x210e,
  0xcde2, 0x05fd, 0x01f7, 0xe922, 0xdf17, 0x2d14, 0xdb0d, 0xf727, 0x40e4, 0x0c15, 0xddd6, 0xd817, 0x9652, 0x10cb, 0x08ec, 0x19e5,
  0x45fb, 0x3023, 0x18f5, 0xe6e8, 0x0000, 0x22f2, 0xd809, 0xf6f6, 0x020d, 0xd1fb, 0x2deb, 0xf6e0, 0xe304, 0xd3af, 0xa312, 0xeed3,
  0x0bde, 0x3cfb, 0xb838, 0xdbe0, 0x02e3, 0xe4fc, 0xf6f4, 0x0e17, 0x15ff, 0x0bec, 0xe0d3, 0xf718, 0x3a0f, 0x120b, 0x0c04, 0xdb16,
  0x29ff, 0x20de, 0x2024, 0xa3da, 0x2221, 0xf2fa, 0x180b, 0xe2e0, 0xce05, 0x1a18, 0x0008, 0x02de, 0x1965, 0xe73e, 0x15f5, 0xfd23,
  0xfa2d, 0xe6d7, 0x320c, 0x32f4, 0x0709, 0x0bdb, 0x24e8, 0x14e1, 0xcc39, 0xf7cc, 0x0ad6, 0xce09, 0x2edc, 0xc801, 0x23e4, 0xe609,
  0x20eb, 0xe5f4, 0x34fe, 0xe9bb, 0xeed0, 0xe9de, 0xfc25, 0xf80d, 0x06fe, 0xf912, 0x1ef4, 0xed05, 0xfc21, 0x2a1b, 0x28e7, 0xeb12,
  0xea09, 0x1e15, 0x1bfd, 0x1726, 0x1109, 0x05f7, 0xf514, 0x1ce2, 0xcddd, 0xf6d3, 0x0034, 0xf91b, 0x1de7, 0xf427, 0x1001, 0x35c5,
  0xe913, 0x0cff, 0xc0db, 0xdde3, 0x130a, 0x11f0, 0x33d5, 0xe119, 0x1c23, 0x3604, 0xc3eb, 0x1efb, 0x0215, 0x52ec, 0x27f0, 0x131f,
  0xe6e0, 0xfa39, 0xda1a, 0xebfa, 0x1004, 0x06ca, 0x16d7, 0x1415, 0x10ee, 0x0806, 0x13ff, 0xf7f9, 0x050b, 0xccba, 0x0fce, 0x1cfc,
  0xfa0d, 0x02f5, 0x19af, 0xf606, 0xddc6, 0x0104, 0xf501, 0xa4b7, 0xdbee, 0x1306, 0x06f8, 0x1c02, 0xc723, 0x1e12, 0x1821, 0x2e0e,
  0x2218, 0x28ee, 0xc9d2, 0xd201, 0x26e9, 0xe8fd, 0x1513, 0xe1fa, 0x05ff, 0x01dc, 0xfbfd, 0x070f, 0x4207, 0x28c3, 0x19fe, 0x2330,
  0x0ac9, 0x0ddf, 0xeb1c, 0x2013, 0x2158, 0x0fe0, 0x0b10, 0x220b, 0x13c0, 0xd31d, 0x02fe, 0x16ed, 0xe402, 0x1e27, 0x38fd, 0x27f9,
  0xee02, 0x3ae6, 0xe433, 0xc0f9, 0xdd41, 0xff13, 0x1d19, 0x2d4d, 0xee57, 0xd405, 0xf9e6, 0xec36, 0x05fa, 0xf430, 0x1fcc, 0xfe29,
  0xe3f2, 0x78fa, 0x0dd1, 0x120d, 0x0326, 0x0306, 0xd8fb, 0xd5e4, 0x2905, 0xd8fe, 0xc8e1, 0x1ec2, 0xddf6, 0x2604, 0xdeb0, 0x1df2,
  0xf614, 0x1c11, 0x0735, 0xd50a, 0xdc39, 0x0bd9, 0xc6f9, 0xd811, 0x1601, 0xf6ef, 0x0a17, 0x1aca, 0xb122, 0xfcd7, 0x0afa, 0xdf1b,
  0xf4ec, 0xefe3, 0xfceb, 0x342a, 0xf0fa, 0x0cce, 0x1607, 0xf603, 0x1ae0, 0xdaf9, 0xf807, 0x00e1, 0x37de, 0xfe1f, 0xf9d1, 0x3cdb,
  0xba00, 0xef0b, 0xe13b, 0x1df9, 0x00f3, 0xdb34, 0xe7ed, 0xd863, 0x3d00, 0x16fd, 0xe907, 0x1014, 0xde24, 0xf1de, 0x17ff, 0x20f2,
)


def _format_tq_lut_c_array() -> str:
  rows = []
  for i in range(0, len(TQ_LUT_I8), 16):
    rows.append("  " + ", ".join(f"0x{v:04x}u" for v in TQ_LUT_I8[i:i + 16]) + ",")
  return (
    f"#define TQ_LUT_I8_SCALE {TQ_LUT_I8_SCALE_C}\n"
    "alignas(16) static const __attribute__((device)) u16 tq_lut_i8[2048] = {\n"
    + "\n".join(rows)
    + "\n};\n"
  )


TQ_LUT_I8_C_DEF = _format_tq_lut_c_array()


# Shared TQ2_T Wave32 decode helper (exact port of tq2_rdna3.cuh tq2_load_sub8 + tq2_row_dot_l0)
_TQ2_DECODE_HELPERS = TQ_LUT_I8_C_DEF + r"""
// Decode 16 weights from pre-fetched raw 32-bit weight + scale words (allows batched VMEM clauses).
DEV void tq2_load_sub8_from_raw(
    u32 w,
    u32 d16,
    u32 lane,
    u32 t,
    const u16* __restrict__ s_lut,
    u32 (&q)[4],
    float &d) {
  const u32 b0 = w & 0xffu;
  const u32 b1 = (w >> 8) & 0xffu;
  const u32 b2 = (w >> 16) & 0xffu;
  const u32 b3 = w >> 24;
  const u32 prev = shfl_idx_u32(b3, (lane & ~7u) | ((t + 7u) & 7u));
  const u32 s0 = ((prev << 8) | b0) & 0x7fffu;
  const u32 s1 = ((b0 << 8) | b1) & 0x7fffu;
  const u32 s2 = ((b1 << 8) | b2) & 0x7fffu;
  const u32 s3 = ((b2 << 8) | b3) & 0x7fffu;
  const u32 x0 = s0 * 0x9e3779b1u;
  const u32 x1 = s1 * 0x9e3779b1u;
  const u32 x2 = s2 * 0x9e3779b1u;
  const u32 x3 = s3 * 0x9e3779b1u;
  q[0] = (u32)s_lut[x0 >> 21] | ((u32)s_lut[(x0 >> 10) & 2047u] << 16);
  q[1] = (u32)s_lut[x1 >> 21] | ((u32)s_lut[(x1 >> 10) & 2047u] << 16);
  q[2] = (u32)s_lut[x2 >> 21] | ((u32)s_lut[(x2 >> 10) & 2047u] << 16);
  q[3] = (u32)s_lut[x3 >> 21] | ((u32)s_lut[(x3 >> 10) & 2047u] << 16);
  d = f16_to_f32(d16);
}

// Load 16 weights (4 trellis steps) for sub-lane t = (lane & 7) of one 128-weight block_tq2_t.
// Single 32-bit global loads (0 flat_load) + Wave32 ds_bpermute shuffle for prev byte + 4 KB LDS s_lut.
DEV void tq2_load_sub8(
    const u8* __restrict__ bptr,
    u32 lane,
    u32 t,
    const u16* __restrict__ s_lut,
    u32 (&q)[4],
    float &d) {
  const u32 w = ld_u32(bptr + 2u + 4u * t);
  const u32 d16 = ld_u32(bptr) & 0xffffu;
  tq2_load_sub8_from_raw(w, d16, lane, t, s_lut, q, d);
}

// Compute dot of one TQ2_T weight row (NB blocks of 128 weights) against up to NC block_q8_1 rows from L0D.
template <u32 NB, u32 NC, bool EXACT_N>
DEV void tq2_row_dot_l0(
    const u8* __restrict__ wrow,
    const u8* __restrict__ xq,
    const u32 (&tok_blk_off)[NC],
    u32 n,
    u32 lane,
    u32 t,
    const u16* __restrict__ s_lut,
    float (&acc)[NC]) {
  #pragma unroll
  for (u32 c = 0u; c < NC; ++c) acc[c] = 0.0f;
  const u32 q_off = (t & 1u) * 16u;
  const u32 b8_sub = t >> 1;
  #pragma clang loop unroll(disable)
  for (u32 kbx = 0u; kbx < NB; ++kbx) {
    u32 q[4];
    float d;
    tq2_load_sub8(wrow + kbx * 34u, lane, t, s_lut, q, d);
    const u32 xb = kbx * 4u + b8_sub;
    #pragma unroll
    for (u32 c = 0u; c < NC; ++c) {
      if (EXACT_N || c < n) {
        const u8* b8 = xq + (u64)(tok_blk_off[c] + xb) * 36ull;
        const float dx = f16_to_f32(ld_u32(b8)) * TQ_LUT_I8_SCALE;
        const u32x4 xv = ld_u32x4(b8 + 4u + q_off);
        const i32 sumi = dot16_ss((u32x4){q[0], q[1], q[2], q[3]}, xv);
        acc[c] += (d * dx) * (float)sumi;
      }
    }
  }
  #pragma unroll
  for (u32 c = 0u; c < NC; ++c) {
    if (EXACT_N || c < n) {
      acc[c] = sub8_sum(acc[c]);
    }
  }
}
"""


# -----------------------------------------------------------------------------
# 1. Router Top-10 + Local-Rank EP=2 Filter + Token Grouping (Decode & Prefill)
# -----------------------------------------------------------------------------

def router_logits_src(T: int, *, has_sh_gate: bool = True, name: str = "router_logits") -> str:
  """Compute router logits[T, 512] = x[T, 2560] @ W_router[512, 2560].T (+ optional sh_logit[T]).

  T <= 4: 256 WGs x 128t (2 experts/WG, 2 waves/expert) for high CU saturation.
  5 <= T <= 16: 128 WGs x 128t reading W_router once across all T tokens.
  16 < T < 512: tiled 16x32 / 32x32 FP32 GEMM.
  T >= 512: pipelined 64x64x16 (4x4 outputs/thread, conflict-free LDS) FP32 GEMM.
  """
  sh_params = ", float* __restrict__ sh_logit, const float* __restrict__ w_sh_gate" if has_sh_gate else ""
  if T <= 4:
    sh_block = ""
    if has_sh_gate:
      sh_block = rf"""
  if (b == 256u) {{
    float acc[{T}];
    #pragma unroll
    for (u32 tk = 0u; tk < {T}u; ++tk) acc[tk] = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 k = wave * 128u + lane * 4u; k < {N_EMBD}u; k += 512u) {{
      const f32x4 wv = ld_f32x4(w_sh_gate + k);
      #pragma unroll
      for (u32 tk = 0u; tk < {T}u; ++tk) {{
        const f32x4 xv = ld_f32x4(x + (u64)tk * {N_EMBD}ull + k);
        acc[tk] += xv[0] * wv[0] + xv[1] * wv[1] + xv[2] * wv[2] + xv[3] * wv[3];
      }}
    }}
    #pragma unroll
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const float ws = wave_sum(acc[tk]);
      if (lane == 0u) s_sh[wave * {T}u + tk] = ws;
    }}
    BAR();
    if (t_id < {T}u) {{
      float s = 0.0f;
      #pragma unroll
      for (u32 w = 0u; w < 4u; ++w) s += s_sh[w * {T}u + t_id];
      sh_logit[t_id] = s;
    }}
    return;
  }}"""
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 128)(
    float* __restrict__ logits{sh_params},
    const float* __restrict__ x,
    const float* __restrict__ W_router) {{
  {"__attribute__((shared)) float s_sh[4 * " + str(T) + "];" if has_sh_gate else ""}
  __attribute__((shared)) float s_ep[2][2][{T}];
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 b = wg_id();{sh_block}
  const u32 el = wave >> 1;
  const u32 kh = wave & 1u;
  const u32 exp_id = b * 2u + el;
  const float* wr = W_router + (u64)exp_id * {N_EMBD}ull;
  float acc[{T}];
  #pragma unroll
  for (u32 tk = 0u; tk < {T}u; ++tk) acc[tk] = 0.0f;
  const u32 k_start = kh * {N_EMBD // 2}u + lane * 4u;
  const u32 k_end = (kh + 1u) * {N_EMBD // 2}u;
  #pragma clang loop unroll(disable)
  for (u32 k = k_start; k < k_end; k += 128u) {{
    const f32x4 wv = ld_f32x4(wr + k);
    #pragma unroll
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const f32x4 xv = ld_f32x4(x + (u64)tk * {N_EMBD}ull + k);
      acc[tk] += xv[0] * wv[0] + xv[1] * wv[1] + xv[2] * wv[2] + xv[3] * wv[3];
    }}
  }}
  #pragma unroll
  for (u32 tk = 0u; tk < {T}u; ++tk) {{
    const float s = wave_sum(acc[tk]);
    if (lane == 0u) s_ep[el][kh][tk] = s;
  }}
  BAR();
  if (t_id < 2u * {T}u) {{
    const u32 el_o = t_id / {T}u;
    const u32 tk_o = t_id - el_o * {T}u;
    logits[(u64)tk_o * {N_EXPERT}ull + b * 2u + el_o] = s_ep[el_o][0][tk_o] + s_ep[el_o][1][tk_o];
  }}
}}
"""

  if T <= 16:
    sh_block = ""
    if has_sh_gate:
      sh_block = rf"""
  if (b == 128u) {{
    float acc[{T}];
    #pragma unroll
    for (u32 tk = 0u; tk < {T}u; ++tk) acc[tk] = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 k = wave * 128u + lane * 4u; k < {N_EMBD}u; k += 512u) {{
      const f32x4 wv = ld_f32x4(w_sh_gate + k);
      #pragma unroll
      for (u32 tk = 0u; tk < {T}u; ++tk) {{
        const f32x4 xv = ld_f32x4(x + (u64)tk * {N_EMBD}ull + k);
        acc[tk] += xv[0] * wv[0] + xv[1] * wv[1] + xv[2] * wv[2] + xv[3] * wv[3];
      }}
    }}
    #pragma unroll
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const float ws = wave_sum(acc[tk]);
      if (lane == 0u) s_sh[wave * {T}u + tk] = ws;
    }}
    BAR();
    if (t_id < {T}u) {{
      float s = 0.0f;
      #pragma unroll
      for (u32 w = 0u; w < 4u; ++w) s += s_sh[w * {T}u + t_id];
      sh_logit[t_id] = s;
    }}
    return;
  }}"""
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 128)(
    float* __restrict__ logits{sh_params},
    const float* __restrict__ x,
    const float* __restrict__ W_router) {{
  {"__attribute__((shared)) float s_sh[4 * " + str(T) + "];" if has_sh_gate else ""}
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 b = wg_id();{sh_block}
  const u32 exp_id = b * 4u + wave;
  const float* wr = W_router + (u64)exp_id * {N_EMBD}ull;
  float acc[{T}];
  #pragma unroll
  for (u32 tk = 0u; tk < {T}u; ++tk) acc[tk] = 0.0f;
  #pragma clang loop unroll(disable)
  for (u32 k = lane * 4u; k < {N_EMBD}u; k += 128u) {{
    const f32x4 wv = ld_f32x4(wr + k);
    #pragma unroll
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const f32x4 xv = ld_f32x4(x + (u64)tk * {N_EMBD}ull + k);
      acc[tk] += xv[0] * wv[0] + xv[1] * wv[1] + xv[2] * wv[2] + xv[3] * wv[3];
    }}
  }}
  #pragma unroll
  for (u32 tk = 0u; tk < {T}u; ++tk) {{
    const float s = wave_sum(acc[tk]);
    if (lane == 0u) logits[(u64)tk * {N_EXPERT}ull + exp_id] = s;
  }}
}}
"""

  if T >= 512:
    NT = (T + 63) // 64
    NGEMM = NT * 8
    sh_pf_block = ""
    if has_sh_gate:
      sh_pf_block = rf"""
  if (b >= {NGEMM}u) {{
    const u32 tok = (b - {NGEMM}u) * 8u + wave;
    if (tok >= {T}u) return;
    const float* xr = x + (u64)tok * {N_EMBD}ull;
    float acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 k = lane * 4u; k < {N_EMBD}u; k += 128u) {{
      const f32x4 xv = ld_f32x4(xr + k);
      const f32x4 wv = ld_f32x4(w_sh_gate + k);
      acc += xv[0] * wv[0] + xv[1] * wv[1] + xv[2] * wv[2] + xv[3] * wv[3];
    }}
    acc = wave_sum(acc);
    if (lane == 0u) sh_logit[tok] = acc;
    return;
  }}"""
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ logits{sh_params},
    const float* __restrict__ x,
    const float* __restrict__ W_router) {{
  __attribute__((shared)) float sx[32][64];
  __attribute__((shared)) float sw[32][64];
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 b = wg_id();{sh_pf_block}

  const u32 t0 = (b >> 3) * 64u;
  const u32 e0 = (b & 7u) * 64u;
  const u32 lr = t_id >> 2;
  const u32 lc = (t_id & 3u) * 4u;
  const u32 ty = t_id >> 4;
  const u32 tx = t_id & 15u;
  const u32 gt = (t0 + lr < {T}u) ? (t0 + lr) : ({T - 1}u);
  const float* xp = x + (u64)gt * {N_EMBD}ull + lc;
  const float* wp = W_router + (u64)(e0 + lr) * {N_EMBD}ull + lc;

  f32x4 xv0 = ld_f32x4(xp);
  f32x4 xv1 = ld_f32x4(xp + 16u);
  f32x4 wv0 = ld_f32x4(wp);
  f32x4 wv1 = ld_f32x4(wp + 16u);
  float c[4][4];
  #pragma unroll
  for (u32 m = 0u; m < 4u; ++m)
    #pragma unroll
    for (u32 n = 0u; n < 4u; ++n) c[m][n] = 0.0f;

  #pragma clang loop unroll(disable)
  for (u32 k = 0u; k < {N_EMBD}u; k += 32u) {{
    sx[lc + 0u][lr]  = xv0[0]; sx[lc + 1u][lr]  = xv0[1]; sx[lc + 2u][lr]  = xv0[2]; sx[lc + 3u][lr]  = xv0[3];
    sx[lc + 16u][lr] = xv1[0]; sx[lc + 17u][lr] = xv1[1]; sx[lc + 18u][lr] = xv1[2]; sx[lc + 19u][lr] = xv1[3];
    sw[lc + 0u][lr]  = wv0[0]; sw[lc + 1u][lr]  = wv0[1]; sw[lc + 2u][lr]  = wv0[2]; sw[lc + 3u][lr]  = wv0[3];
    sw[lc + 16u][lr] = wv1[0]; sw[lc + 17u][lr] = wv1[1]; sw[lc + 18u][lr] = wv1[2]; sw[lc + 19u][lr] = wv1[3];
    BAR();
    if (k + 32u < {N_EMBD}u) {{
      xv0 = ld_f32x4(xp + k + 32u);
      xv1 = ld_f32x4(xp + k + 48u);
      wv0 = ld_f32x4(wp + k + 32u);
      wv1 = ld_f32x4(wp + k + 48u);
    }}
    #pragma unroll
    for (u32 kk = 0u; kk < 32u; ++kk) {{
      const f32x4 x4 = ld_f32x4(&sx[kk][ty * 4u]);
      const f32x4 w4 = ld_f32x4(&sw[kk][tx * 4u]);
      #pragma unroll
      for (u32 m = 0u; m < 4u; ++m) {{
        c[m][0] += x4[m] * w4[0];
        c[m][1] += x4[m] * w4[1];
        c[m][2] += x4[m] * w4[2];
        c[m][3] += x4[m] * w4[3];
      }}
    }}
    BAR();
  }}
  #pragma unroll
  for (u32 m = 0u; m < 4u; ++m) {{
    const u32 gt_o = t0 + ty * 4u + m;
    if (gt_o < {T}u) {{
      st_f32x4(logits + (u64)gt_o * {N_EXPERT}ull + e0 + tx * 4u, (f32x4){{c[m][0], c[m][1], c[m][2], c[m][3]}});
    }}
  }}
}}
"""

  T_BLK = 16 if T <= 128 else 32
  NT = (T + T_BLK - 1) // T_BLK
  NGEMM = NT * 16
  sh_pf_block = ""
  if has_sh_gate:
    sh_pf_block = rf"""
  if (b >= {NGEMM}u) {{
    const u32 tok = (b - {NGEMM}u) * 8u + wave;
    if (tok >= {T}u) return;
    const float* xr = x + (u64)tok * {N_EMBD}ull;
    float acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 k = lane * 4u; k < {N_EMBD}u; k += 128u) {{
      const f32x4 xv = ld_f32x4(xr + k);
      const f32x4 wv = ld_f32x4(w_sh_gate + k);
      acc += xv[0] * wv[0] + xv[1] * wv[1] + xv[2] * wv[2] + xv[3] * wv[3];
    }}
    acc = wave_sum(acc);
    if (lane == 0u) sh_logit[tok] = acc;
    return;
  }}"""

  if T_BLK == 16:
    load_x = rf"""if (t_id < 128u) {{
      const u32 gt = (t0 + lr < {T}u) ? (t0 + lr) : ({T - 1}u);
      st_f32x4(&sx[lr][lc], ld_f32x4(x + (u64)gt * {N_EMBD}ull + lc + k));
    }}"""
    compute_acc = """float c0 = 0.0f, c1 = 0.0f;"""
    mac_body = """
    #pragma unroll
    for (u32 kk = 0u; kk < 32u; ++kk) {
      const float xv = sx[ty][kk];
      c0 += xv * sw[tx][kk];
      c1 += xv * sw[tx + 16u][kk];
    }"""
    store_body = rf"""if (t0 + ty < {T}u) {{
    logits[(u64)(t0 + ty) * {N_EXPERT}ull + e0 + tx] = c0;
    logits[(u64)(t0 + ty) * {N_EXPERT}ull + e0 + tx + 16u] = c1;
  }}"""
  else:
    load_x = rf"""{{
      const u32 gt = (t0 + lr < {T}u) ? (t0 + lr) : ({T - 1}u);
      st_f32x4(&sx[lr][lc], ld_f32x4(x + (u64)gt * {N_EMBD}ull + lc + k));
    }}"""
    compute_acc = """float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;"""
    mac_body = """
    #pragma unroll
    for (u32 kk = 0u; kk < 32u; ++kk) {
      const float x0 = sx[ty][kk], x1 = sx[ty + 16u][kk];
      const float w0 = sw[tx][kk], w1 = sw[tx + 16u][kk];
      c00 += x0 * w0; c01 += x0 * w1;
      c10 += x1 * w0; c11 += x1 * w1;
    }"""
    store_body = rf"""if (t0 + ty < {T}u) {{
    logits[(u64)(t0 + ty) * {N_EXPERT}ull + e0 + tx] = c00;
    logits[(u64)(t0 + ty) * {N_EXPERT}ull + e0 + tx + 16u] = c01;
  }}
  if (t0 + ty + 16u < {T}u) {{
    logits[(u64)(t0 + ty + 16u) * {N_EXPERT}ull + e0 + tx] = c10;
    logits[(u64)(t0 + ty + 16u) * {N_EXPERT}ull + e0 + tx + 16u] = c11;
  }}"""

  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ logits{sh_params},
    const float* __restrict__ x,
    const float* __restrict__ W_router) {{
  __attribute__((shared)) float sx[{T_BLK}][33];
  __attribute__((shared)) float sw[32][33];
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 b = wg_id();{sh_pf_block}

  const u32 t0 = (b / 16u) * {T_BLK}u;
  const u32 e0 = (b % 16u) * 32u;
  const u32 lr = t_id >> 3;
  const u32 lc = (t_id & 7u) * 4u;
  const u32 ty = t_id >> 4;
  const u32 tx = t_id & 15u;
  const float* wp = W_router + (u64)(e0 + lr) * {N_EMBD}ull + lc;
  {compute_acc}
  #pragma clang loop unroll(disable)
  for (u32 k = 0u; k < {N_EMBD}u; k += 32u) {{
    {load_x}
    st_f32x4(&sw[lr][lc], ld_f32x4(wp + k));
    BAR();{mac_body}
    BAR();
  }}
  {store_body}
}}
"""


def router_topk_src(
  T: int,
  *,
  top_k: int = TOP_K,
  k_train: int = TOP_K,
  norm_calibration: str = "none",
  name: str = "router_topk",
) -> str:
  """0-LDS Wave32 in-register softmax over 512 experts -> top-K -> re-normalize (or token_alpha) weights (8 tokens/WG)."""
  assert 1 <= top_k <= 32 and 1 <= k_train <= 32
  use_ta = (norm_calibration == "token_alpha") and (top_k != k_train)
  sel_iters = max(top_k, k_train) if use_ta else top_k
  denom_k = k_train if use_ta else top_k
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    i32* __restrict__ top_idx,
    float* __restrict__ top_w,
    const float* __restrict__ logits) {{
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 tok = wg_id() * 8u + wave;
  if (tok >= {T}u) return;

  const float* lrow = logits + (u64)tok * {N_EXPERT}ull;
  float vals[16];
  float mx = -1e38f;
  #pragma unroll
  for (u32 i = 0u; i < 16u; ++i) {{
    vals[i] = lrow[lane + i * 32u];
    mx = __builtin_fmaxf(mx, vals[i]);
  }}
  mx = wave_max(mx);
  float sum = 0.0f;
  #pragma unroll
  for (u32 i = 0u; i < 16u; ++i) {{
    vals[i] = fast_expf(vals[i] - mx);
    sum += vals[i];
  }}
  const float inv_z = 1.0f / wave_sum(sum);
  #pragma unroll
  for (u32 i = 0u; i < 16u; ++i) {{
    vals[i] *= inv_z;
    if (!(vals[i] == vals[i])) vals[i] = -1e38f;
  }}

  float sel_w = 0.0f;
  i32 sel_id = 0;
  #pragma clang loop unroll(disable)
  for (u32 k = 0u; k < {sel_iters}u; ++k) {{
    float bv = vals[0];
    i32 bi = (i32)lane;
    #pragma unroll
    for (u32 i = 1u; i < 16u; ++i) {{
      if (vals[i] > bv) {{ bv = vals[i]; bi = (i32)(lane + i * 32u); }}
    }}
    {{
      float ov; i32 oi;
      ov = shfl_xor_c_f32<16u>(bv); oi = shfl_xor_c_i32<16u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      ov = shfl_xor_c_f32<8u>(bv);  oi = shfl_xor_c_i32<8u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      ov = shfl_xor_c_f32<4u>(bv);  oi = shfl_xor_c_i32<4u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      ov = shfl_xor_c_f32<2u>(bv);  oi = shfl_xor_c_i32<2u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      ov = shfl_xor_c_f32<1u>(bv);  oi = shfl_xor_c_i32<1u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
    }}
    if ((u32)(bi & 31) == lane) vals[bi >> 5] = -1e38f;
    if (lane == k) {{ sel_w = bv; sel_id = bi; }}
  }}
  const float sel_sum = wave_sum((lane < {denom_k}u) ? sel_w : 0.0f);
  const float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
  if (lane < {top_k}u) {{
    top_idx[(u64)tok * {top_k}ull + lane] = sel_id;
    top_w[(u64)tok * {top_k}ull + lane] = sel_w * inv_sel;
  }}
}}
"""


def router_topk_group_decode_src(
  T: int,
  *,
  e_start: int = 0,
  n_local_experts: int = N_EXPERT_LOCAL,
  name: str = "router_topk_group_decode",
) -> str:
  """Filter top-10 routes to local EP=2 shard [e_start, e_start + n_local_experts) and group by expert."""
  assert 1 <= T <= 16 and n_local_experts <= 256
  MAX_PAIRS = T * TOP_K
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    i32* __restrict__ grp_exp,
    i32* __restrict__ grp_start,
    i32* __restrict__ n_groups,
    i32* __restrict__ ent_tok,
    i32* __restrict__ ent_slot,
    float* __restrict__ ent_weight,
    const i32* __restrict__ top_idx,
    const float* __restrict__ top_w) {{
  __attribute__((shared)) u32 s_cnt[256];
  __attribute__((shared)) u32 s_off[256];
  const u32 t_id = tid();
  s_cnt[t_id] = 0u;
  s_off[t_id] = 0u;
  BAR();

  if (t_id < {MAX_PAIRS}u) {{
    const i32 e = top_idx[t_id];
    const i32 loc = e - {e_start};
    if (loc >= 0 && loc < {n_local_experts}) {{
      __atomic_fetch_add(&s_cnt[loc], 1u, __ATOMIC_RELAXED);
    }}
  }}
  BAR();

  if (t_id == 0u) {{
    u32 ng = 0u;
    u32 cur = 0u;
    for (u32 e = 0u; e < {n_local_experts}u; ++e) {{
      const u32 c = s_cnt[e];
      if (c > 0u) {{
        grp_exp[ng] = (i32)e;
        grp_start[ng] = (i32)cur;
        s_off[e] = cur;
        cur += c;
        ++ng;
      }}
    }}
    grp_start[ng] = (i32)cur;
    n_groups[0] = (i32)ng;
  }}
  BAR();

  if (t_id < {MAX_PAIRS}u) {{
    const i32 e = top_idx[t_id];
    const i32 loc = e - {e_start};
    if (loc >= 0 && loc < {n_local_experts}) {{
      const u32 dst = __atomic_fetch_add(&s_off[loc], 1u, __ATOMIC_RELAXED);
      ent_tok[dst] = (i32)(t_id / {TOP_K}u);
      ent_slot[dst] = (i32)t_id;
      ent_weight[dst] = top_w[t_id];
    }}
  }}
}}
"""


def router_topk_group_decode_fused_src(
  T: int,
  *,
  e_start: int = 0,
  n_local_experts: int = N_EXPERT_LOCAL,
  top_k: int = TOP_K,
  k_train: int = TOP_K,
  norm_calibration: str = "none",
  name: str = "router_topk_group_decode_fused",
) -> str:
  """Single-WG fused Wave32 Softmax + Top-K (+ optional token_alpha) + parallel EP=2 local-rank grouping for T <= 16 decode."""
  assert 1 <= T <= 16 and n_local_experts <= 256 and 1 <= top_k <= 32 and 1 <= k_train <= 32
  use_ta = (norm_calibration == "token_alpha") and (top_k != k_train)
  sel_iters = max(top_k, k_train) if use_ta else top_k
  denom_k = k_train if use_ta else top_k
  MAX_PAIRS = T * top_k
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    i32* __restrict__ top_idx,
    float* __restrict__ top_w,
    i32* __restrict__ grp_exp,
    i32* __restrict__ grp_start,
    i32* __restrict__ n_groups,
    i32* __restrict__ ent_tok,
    i32* __restrict__ ent_slot,
    float* __restrict__ ent_weight,
    const float* __restrict__ logits) {{
  __attribute__((shared)) u32 s_cnt[256];
  __attribute__((shared)) u32 s_off[256];
  __attribute__((shared)) i32 s_tid[{MAX_PAIRS}];
  __attribute__((shared)) float s_tw[{MAX_PAIRS}];
  __attribute__((shared)) u32 s_wa[8];
  __attribute__((shared)) u32 s_wc[8];
  __attribute__((shared)) u32 s_wa_off[8];
  __attribute__((shared)) u32 s_wc_off[8];
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  s_cnt[t_id] = 0u;
  s_off[t_id] = 0u;
  BAR();

  for (u32 tok = wave; tok < {T}u; tok += 8u) {{
    const float* lrow = logits + (u64)tok * {N_EXPERT}ull;
    float vals[16];
    float mx = -1e38f;
    #pragma unroll
    for (u32 i = 0u; i < 16u; ++i) {{
      vals[i] = lrow[lane + i * 32u];
      mx = __builtin_fmaxf(mx, vals[i]);
    }}
    mx = wave_max(mx);
    float sum = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 16u; ++i) {{
      vals[i] = fast_expf(vals[i] - mx);
      sum += vals[i];
    }}
    const float inv_z = 1.0f / wave_sum(sum);
    #pragma unroll
    for (u32 i = 0u; i < 16u; ++i) {{
      vals[i] *= inv_z;
      if (!(vals[i] == vals[i])) vals[i] = -1e38f;
    }}

    float sel_w = 0.0f;
    i32 sel_id = 0;
    #pragma clang loop unroll(disable)
    for (u32 k = 0u; k < {sel_iters}u; ++k) {{
      float bv = vals[0];
      i32 bi = (i32)lane;
      #pragma unroll
      for (u32 i = 1u; i < 16u; ++i) {{
        if (vals[i] > bv) {{ bv = vals[i]; bi = (i32)(lane + i * 32u); }}
      }}
      {{
        float ov; i32 oi;
        ov = shfl_xor_c_f32<16u>(bv); oi = shfl_xor_c_i32<16u>(bi);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
        ov = shfl_xor_c_f32<8u>(bv);  oi = shfl_xor_c_i32<8u>(bi);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
        ov = shfl_xor_c_f32<4u>(bv);  oi = shfl_xor_c_i32<4u>(bi);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
        ov = shfl_xor_c_f32<2u>(bv);  oi = shfl_xor_c_i32<2u>(bi);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
        ov = shfl_xor_c_f32<1u>(bv);  oi = shfl_xor_c_i32<1u>(bi);
        if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      }}
      if ((u32)(bi & 31) == lane) vals[bi >> 5] = -1e38f;
      if (lane == k) {{ sel_w = bv; sel_id = bi; }}
    }}
    const float sel_sum = wave_sum((lane < {denom_k}u) ? sel_w : 0.0f);
    const float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
    if (lane < {top_k}u) {{
      const float wn = sel_w * inv_sel;
      const u32 slot = tok * {top_k}u + lane;
      top_idx[slot] = sel_id;
      top_w[slot] = wn;
      s_tid[slot] = sel_id;
      s_tw[slot] = wn;
      const i32 loc = sel_id - {e_start};
      if (loc >= 0 && loc < {n_local_experts}) {{
        __atomic_fetch_add(&s_cnt[loc], 1u, __ATOMIC_RELAXED);
      }}
    }}
  }}
  BAR();

  // Parallel 8-wave compaction + prefix sum over all 256 local experts (zero serial loop).
  const u32 c = (t_id < {n_local_experts}u) ? s_cnt[t_id] : 0u;
  const u32 act = (c > 0u) ? 1u : 0u;
  u32 pa = act, pc = c;
  #pragma unroll
  for (u32 d = 1u; d < 32u; d <<= 1) {{
    const u32 src_l = (lane >= d) ? (lane - d) : 0u;
    const u32 oa = shfl_idx_u32(pa, src_l);
    const u32 oc = shfl_idx_u32(pc, src_l);
    if (lane >= d) {{ pa += oa; pc += oc; }}
  }}
  const u32 ex_a = pa - act;
  const u32 ex_c = pc - c;
  if (lane == 31u) {{ s_wa[wave] = pa; s_wc[wave] = pc; }}
  BAR();
  if (t_id < 8u) {{
    u32 sa = 0u, sc = 0u;
    for (u32 w = 0u; w < t_id; ++w) {{ sa += s_wa[w]; sc += s_wc[w]; }}
    s_wa_off[t_id] = sa;
    s_wc_off[t_id] = sc;
    if (t_id == 7u) {{
      const u32 tot_a = sa + s_wa[7];
      const u32 tot_c = sc + s_wc[7];
      n_groups[0] = (i32)tot_a;
      grp_start[tot_a] = (i32)tot_c;
    }}
  }}
  BAR();
  if (act > 0u) {{
    const u32 g = s_wa_off[wave] + ex_a;
    const u32 off = s_wc_off[wave] + ex_c;
    grp_exp[g] = (i32)t_id;
    grp_start[g] = (i32)off;
    s_off[t_id] = off;
  }}
  BAR();

  for (u32 idx = t_id; idx < {MAX_PAIRS}u; idx += 256u) {{
    const i32 loc = s_tid[idx] - {e_start};
    if (loc >= 0 && loc < {n_local_experts}) {{
      const u32 dst = __atomic_fetch_add(&s_off[loc], 1u, __ATOMIC_RELAXED);
      ent_tok[dst] = (i32)(idx / {top_k}u);
      ent_slot[dst] = (i32)idx;
      ent_weight[dst] = s_tw[idx];
    }}
  }}
}}
"""


def moe_prefill_group_tiles_src(
  T: int,
  *,
  e_start: int = 0,
  n_local_experts: int = N_EXPERT_LOCAL,
  tile_rows: int = 128,
  top_k: int = TOP_K,
  name: str = "moe_prefill_group_tiles",
) -> str:
  """EP=2 prefill grouping + parallel bitonic Zipf-balanced tile builder."""
  assert T >= 1 and n_local_experts <= 256 and 1 <= top_k <= 32
  TOTAL_PAIRS = T * top_k
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    i32* __restrict__ tiles,
    i32* __restrict__ meta_out,
    i32* __restrict__ ent_tok,
    float* __restrict__ ent_weight,
    i32* __restrict__ tok_ent_idx,
    const i32* __restrict__ top_idx,
    const float* __restrict__ top_w) {{
  __attribute__((shared)) u32 s_cnt[256];
  __attribute__((shared)) u32 s_off[256];
  __attribute__((shared)) u32 s_start[256];
  __attribute__((shared)) u32 s_key[256];
  __attribute__((shared)) u32 s_wsum[8];
  __attribute__((shared)) u32 s_woff[8];
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  s_cnt[t_id] = 0u;
  s_off[t_id] = 0u;
  BAR();

  for (u32 idx = t_id; idx < {TOTAL_PAIRS}u; idx += 256u) {{
    const i32 loc = top_idx[idx] - {e_start};
    if (loc >= 0 && loc < {n_local_experts}) {{
      __atomic_fetch_add(&s_cnt[loc], 1u, __ATOMIC_RELAXED);
    }}
  }}
  BAR();

  const u32 c = (t_id < {n_local_experts}u) ? s_cnt[t_id] : 0u;
  u32 pc = c;
  #pragma unroll
  for (u32 d = 1u; d < 32u; d <<= 1) {{
    const u32 oc = shfl_idx_u32(pc, (lane >= d) ? (lane - d) : 0u);
    if (lane >= d) pc += oc;
  }}
  if (lane == 31u) s_wsum[wave] = pc;
  BAR();
  if (t_id < 8u) {{
    u32 sc = 0u;
    for (u32 w = 0u; w < t_id; ++w) sc += s_wsum[w];
    s_woff[t_id] = sc;
    if (t_id == 7u) meta_out[1] = (i32)(sc + s_wsum[7]);
  }}
  BAR();
  const u32 cur = s_woff[wave] + (pc - c);
  s_start[t_id] = cur;
  s_off[t_id] = cur;
  s_key[t_id] = (c << 8) | (255u - t_id);
  BAR();

  // Parallel 256-thread Bitonic sort descending by (count, -expert_idx)
  for (u32 k = 2u; k <= 256u; k <<= 1) {{
    for (u32 j = k >> 1; j > 0u; j >>= 1) {{
      const u32 ixj = t_id ^ j;
      if (ixj > t_id) {{
        const u32 a = s_key[t_id], b = s_key[ixj];
        const bool asc = (t_id & k) != 0u;
        if (asc ? (a > b) : (a < b)) {{ s_key[t_id] = b; s_key[ixj] = a; }}
      }}
      BAR();
    }}
  }}

  const u32 kv = s_key[t_id];
  const u32 c_i = kv >> 8;
  const u32 e_i = 255u - (kv & 0xffu);
  const u32 nt_i = (c_i > 0u) ? ((c_i + {tile_rows - 1}u) / {tile_rows}u) : 0u;
  u32 pt = nt_i;
  #pragma unroll
  for (u32 d = 1u; d < 32u; d <<= 1) {{
    const u32 ot = shfl_idx_u32(pt, (lane >= d) ? (lane - d) : 0u);
    if (lane >= d) pt += ot;
  }}
  if (lane == 31u) s_wsum[wave] = pt;
  BAR();
  if (t_id < 8u) {{
    u32 st = 0u;
    for (u32 w = 0u; w < t_id; ++w) st += s_wsum[w];
    s_woff[t_id] = st;
    if (t_id == 7u) {{
      meta_out[0] = (i32)(st + s_wsum[7]);
      meta_out[2] = 0;
      meta_out[3] = 0;
    }}
  }}
  BAR();
  const u32 t_off = s_woff[wave] + (pt - nt_i);
  if (c_i > 0u) {{
    const u32 r0_base = s_start[e_i];
    for (u32 q = 0u; q < nt_i; ++q) {{
      const u32 off = q * {tile_rows}u;
      const u32 nr = (c_i - off < {tile_rows}u) ? (c_i - off) : {tile_rows}u;
      const u32 nt = t_off + q;
      tiles[(u64)nt * 4ull + 0ull] = (i32)e_i;
      tiles[(u64)nt * 4ull + 1ull] = (i32)(r0_base + off);
      tiles[(u64)nt * 4ull + 2ull] = (i32)nr;
      tiles[(u64)nt * 4ull + 3ull] = 0;
    }}
  }}
  BAR();

  for (u32 idx = t_id; idx < {TOTAL_PAIRS}u; idx += 256u) {{
    const i32 loc = top_idx[idx] - {e_start};
    if (loc >= 0 && loc < {n_local_experts}) {{
      const u32 dst = __atomic_fetch_add(&s_off[loc], 1u, __ATOMIC_RELAXED);
      ent_tok[dst] = (i32)(idx / {top_k}u);
      ent_weight[dst] = top_w[idx];
      tok_ent_idx[idx] = (i32)dst;
    }} else {{
      tok_ent_idx[idx] = -1;
    }}
  }}
}}
"""


def moe_prefill_hist_src(
  T: int,
  *,
  e_start: int = 0,
  n_local_experts: int = N_EXPERT_LOCAL,
  n_hist: int = 64,
  top_k: int = TOP_K,
  name: str = "moe_prefill_hist",
) -> str:
  """Multi-WG histogram for EP=2 prefill expert counts (n_hist WGs x 256t)."""
  assert 1 <= top_k <= 32
  TOTAL_PAIRS = T * top_k
  CHUNK = (TOTAL_PAIRS + n_hist - 1) // n_hist
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    u32* __restrict__ block_cnt,
    const i32* __restrict__ top_idx) {{
  __attribute__((shared)) u32 s_cnt[256];
  const u32 t_id = tid();
  const u32 b = wg_id();
  s_cnt[t_id] = 0u;
  BAR();
  const u32 s0 = b * {CHUNK}u;
  const u32 s1 = (s0 + {CHUNK}u < {TOTAL_PAIRS}u) ? (s0 + {CHUNK}u) : {TOTAL_PAIRS}u;
  for (u32 idx = s0 + t_id; idx < s1; idx += 256u) {{
    const i32 loc = top_idx[idx] - {e_start};
    if (loc >= 0 && loc < {n_local_experts}) {{
      __atomic_fetch_add(&s_cnt[loc], 1u, __ATOMIC_RELAXED);
    }}
  }}
  BAR();
  block_cnt[(u64)b * 256ull + t_id] = s_cnt[t_id];
}}
"""


def moe_prefill_scan_sort_tiles_src(
  *,
  n_local_experts: int = N_EXPERT_LOCAL,
  tile_rows: int = 64,
  n_hist: int = 64,
  name: str = "moe_prefill_scan_sort_tiles",
) -> str:
  """1-WG parallel prefix scan + 256-thread bitonic Zipf sort + parallel tile emit."""
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    i32* __restrict__ tiles,
    i32* __restrict__ meta_out,
    u32* __restrict__ block_off,
    const u32* __restrict__ block_cnt) {{
  __attribute__((shared)) u32 s_start[256];
  __attribute__((shared)) u32 s_key[256];
  __attribute__((shared)) u32 s_wsum[8];
  __attribute__((shared)) u32 s_woff[8];
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;

  u32 run = 0u;
  for (u32 b = 0u; b < {n_hist}u; ++b) {{
    run += block_cnt[(u64)b * 256ull + t_id];
  }}
  const u32 c_e = (t_id < {n_local_experts}u) ? run : 0u;
  u32 pc = c_e;
  #pragma unroll
  for (u32 d = 1u; d < 32u; d <<= 1) {{
    const u32 oc = shfl_idx_u32(pc, (lane >= d) ? (lane - d) : 0u);
    if (lane >= d) pc += oc;
  }}
  if (lane == 31u) s_wsum[wave] = pc;
  BAR();
  if (t_id < 8u) {{
    u32 sc = 0u;
    for (u32 w = 0u; w < t_id; ++w) sc += s_wsum[w];
    s_woff[t_id] = sc;
    if (t_id == 7u) meta_out[1] = (i32)(sc + s_wsum[7]);
  }}
  BAR();
  const u32 e_off = s_woff[wave] + (pc - c_e);
  s_start[t_id] = e_off;
  u32 cur_off = e_off;
  for (u32 b = 0u; b < {n_hist}u; ++b) {{
    block_off[(u64)b * 256ull + t_id] = cur_off;
    cur_off += block_cnt[(u64)b * 256ull + t_id];
  }}
  s_key[t_id] = (c_e << 8) | (255u - t_id);
  BAR();

  for (u32 k = 2u; k <= 256u; k <<= 1) {{
    for (u32 j = k >> 1; j > 0u; j >>= 1) {{
      const u32 ixj = t_id ^ j;
      if (ixj > t_id) {{
        const u32 a = s_key[t_id], b = s_key[ixj];
        const bool asc = (t_id & k) != 0u;
        if (asc ? (a > b) : (a < b)) {{ s_key[t_id] = b; s_key[ixj] = a; }}
      }}
      BAR();
    }}
  }}

  const u32 kv = s_key[t_id];
  const u32 c_i = kv >> 8;
  const u32 e_i = 255u - (kv & 0xffu);
  const u32 nt_i = (c_i > 0u) ? ((c_i + {tile_rows - 1}u) / {tile_rows}u) : 0u;
  u32 pt = nt_i;
  #pragma unroll
  for (u32 d = 1u; d < 32u; d <<= 1) {{
    const u32 ot = shfl_idx_u32(pt, (lane >= d) ? (lane - d) : 0u);
    if (lane >= d) pt += ot;
  }}
  if (lane == 31u) s_wsum[wave] = pt;
  BAR();
  if (t_id < 8u) {{
    u32 st = 0u;
    for (u32 w = 0u; w < t_id; ++w) st += s_wsum[w];
    s_woff[t_id] = st;
    if (t_id == 7u) {{
      meta_out[0] = (i32)(st + s_wsum[7]);
      meta_out[2] = 0;
      meta_out[3] = 0;
    }}
  }}
  BAR();
  const u32 t_off = s_woff[wave] + (pt - nt_i);
  if (c_i > 0u) {{
    const u32 r0_base = s_start[e_i];
    for (u32 q = 0u; q < nt_i; ++q) {{
      const u32 off = q * {tile_rows}u;
      const u32 nr = (c_i - off < {tile_rows}u) ? (c_i - off) : {tile_rows}u;
      const u32 nt = t_off + q;
      tiles[(u64)nt * 4ull + 0ull] = (i32)e_i;
      tiles[(u64)nt * 4ull + 1ull] = (i32)(r0_base + off);
      tiles[(u64)nt * 4ull + 2ull] = (i32)nr;
      tiles[(u64)nt * 4ull + 3ull] = 0;
    }}
  }}
}}
"""


def moe_prefill_scatter_src(
  T: int,
  *,
  e_start: int = 0,
  n_local_experts: int = N_EXPERT_LOCAL,
  n_hist: int = 64,
  top_k: int = TOP_K,
  name: str = "moe_prefill_scatter",
) -> str:
  """Multi-WG parallel scatter of (ent_tok, ent_weight, tok_ent_idx) using per-WG offsets."""
  assert 1 <= top_k <= 32
  TOTAL_PAIRS = T * top_k
  CHUNK = (TOTAL_PAIRS + n_hist - 1) // n_hist
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    i32* __restrict__ ent_tok,
    float* __restrict__ ent_weight,
    i32* __restrict__ tok_ent_idx,
    const u32* __restrict__ block_off,
    const i32* __restrict__ top_idx,
    const float* __restrict__ top_w) {{
  __attribute__((shared)) u32 s_off[256];
  const u32 t_id = tid();
  const u32 b = wg_id();
  s_off[t_id] = block_off[(u64)b * 256ull + t_id];
  BAR();
  const u32 s0 = b * {CHUNK}u;
  const u32 s1 = (s0 + {CHUNK}u < {TOTAL_PAIRS}u) ? (s0 + {CHUNK}u) : {TOTAL_PAIRS}u;
  for (u32 idx = s0 + t_id; idx < s1; idx += 256u) {{
    const i32 loc = top_idx[idx] - {e_start};
    if (loc >= 0 && loc < {n_local_experts}) {{
      const u32 dst = __atomic_fetch_add(&s_off[loc], 1u, __ATOMIC_RELAXED);
      ent_tok[dst] = (i32)(idx / {top_k}u);
      ent_weight[dst] = top_w[idx];
      tok_ent_idx[idx] = (i32)dst;
    }} else {{
      tok_ent_idx[idx] = -1;
    }}
  }}
}}
"""


# -----------------------------------------------------------------------------
# 2. RDNA3 TQ2_T Grouped Decode MoE (T=1..16, EP=2, Hadamard-128)
# -----------------------------------------------------------------------------

def hadamard128_q8_1_src(
  T: int,
  width: int = N_EMBD,
  *,
  has_signs: bool = True,
  name: str = "hadamard128_q8_1",
) -> str:
  """0-LDS Wave32 FWHT-128 + GGUF block_q8_1 quant for [T, width] (32 threads/WG for max CU spread)."""
  assert width % 128 == 0 and T >= 1
  NBLK_ROW = width >> 7
  TOTAL_BLKS = T * NBLK_ROW
  sign_param = ", const float* __restrict__ signs" if has_signs else ""
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 32)(
    u8* __restrict__ yq,
    const float* __restrict__ x{sign_param}) {{
#pragma clang fp contract(off)
  const u32 w = wg_id();
  if (w >= {TOTAL_BLKS}u) return;
  const u32 lane = lane_id();
  const u32 r = w / {NBLK_ROW}u;
  const u32 b = w - r * {NBLK_ROW}u;
  const u32 col0 = b << 7;
  const u64 base = (u64)r * {width}ull + col0;
  float v[4];
  #pragma unroll
  for (u32 k = 0u; k < 4u; ++k) {{
    const u32 c = col0 + 32u * k + lane;
    float val = x[(u64)r * {width}ull + c];
    {"val *= signs[c];" if has_signs else ""}
    v[k] = val;
  }}
  fwht128_warp(v, lane);
  #pragma unroll
  for (u32 k = 0u; k < 4u; ++k) {{
    q8_1_store_lane(v[k], yq + ((base >> 5) + k) * 36ull, lane);
  }}
}}
"""


def tq2_moe_gu_decode_src(
  *,
  max_nc: int = 4,
  grid_y: int = 64,
  name: str = "tq2_moe_gu_decode",
) -> str:
  """RDNA3 TQ2_T grouped Gate+Up + fused SwiGLU decode kernel (4KB s_lut, batched 4-block VMEM bursts)."""
  return RDNA3_PRELUDE + _TQ2_DECODE_HELPERS + rf"""
KERNEL_WPE({name}, 256, 10, 16)(
    float* __restrict__ h_out,
    const u8* __restrict__ W_experts,
    const i32* __restrict__ grp_exp,
    const i32* __restrict__ grp_start,
    const i32* __restrict__ n_groups,
    const i32* __restrict__ ent_tok,
    const u8* __restrict__ xq) {{
  const u32 ng = (u32)n_groups[0];
  const u32 gy = wg_id_y();
  if (gy >= ng) return;

  __attribute__((shared)) u16 s_lut[2048];
  {{
    const u32* src = (const u32*)tq_lut_i8;
    u32* dst = (u32*)s_lut;
    for (u32 i = tid(); i < 1024u; i += 256u) dst[i] = src[i];
    BAR();
  }}

  const u32 lane = lane_id();
  const u32 t = tid() & 7u;
  const u32 sw = tid() >> 3;
  const u32 rc = wg_id();
  const u32 r = rc * 32u + sw;
  if (r >= {N_FF}u) return;

  const u32 q_off = (t & 1u) * 16u;
  const u32 b8_sub = t >> 1;

  for (u32 g = gy; g < ng; g += {grid_y}u) {{
    const u32 e0 = (u32)grp_start[g];
    const u32 e1 = (u32)grp_start[g + 1u];
    if (e0 >= e1) continue;
    const u8* blob = W_experts + (u64)(u32)grp_exp[g] * {EXPERT_BLOB_BYTES}ull;
    const u8* bg = blob + (u64)r * {GU_ROW_BYTES}ull;
    const u8* bu = blob + {UP_OFF}ull + (u64)r * {GU_ROW_BYTES}ull;

    for (u32 e = e0; e < e1; e += {max_nc}u) {{
      const u32 n = (e1 - e < {max_nc}u) ? (e1 - e) : {max_nc}u;
      if (n == 1u) {{
        const u32 xoff = (u32)ent_tok[e] * 80u;
        float ag = 0.0f, au = 0.0f;
        #pragma clang loop unroll(disable)
        for (u32 kbx = 0u; kbx < 20u; kbx += 4u) {{
          u32 wg[4], wu[4], dg_raw[4], du_raw[4], dx_raw[4];
          u32x4 xv[4];
          const u8* xbase = xq + (u64)(xoff + kbx * 4u + b8_sub) * 36ull;
          #pragma unroll
          for (u32 s = 0u; s < 4u; ++s) {{
            const u8* bpg = bg + (kbx + s) * 34u;
            const u8* bpu = bu + (kbx + s) * 34u;
            wg[s] = ld_u32(bpg + 2u + 4u * t);
            dg_raw[s] = ld_u32(bpg) & 0xffffu;
            wu[s] = ld_u32(bpu + 2u + 4u * t);
            du_raw[s] = ld_u32(bpu) & 0xffffu;
            const u8* b8 = xbase + s * 4u * 36ull;
            dx_raw[s] = ld_u32(b8);
            xv[s] = ld_u32x4(b8 + 4u + q_off);
          }}
          #pragma unroll
          for (u32 s = 0u; s < 4u; ++s) {{
            u32 qg[4], qu[4];
            float dg, du;
            tq2_load_sub8_from_raw(wg[s], dg_raw[s], lane, t, s_lut, qg, dg);
            tq2_load_sub8_from_raw(wu[s], du_raw[s], lane, t, s_lut, qu, du);
            const float dx = f16_to_f32(dx_raw[s]) * TQ_LUT_I8_SCALE;
            ag += (dg * dx) * (float)dot16_ss((u32x4){{qg[0], qg[1], qg[2], qg[3]}}, xv[s]);
            au += (du * dx) * (float)dot16_ss((u32x4){{qu[0], qu[1], qu[2], qu[3]}}, xv[s]);
          }}
        }}
        const float gv = sub8_sum(ag);
        const float uv = sub8_sum(au);
        if (t == 0u) h_out[(u64)e * {N_FF}ull + r] = fast_silu(gv) * uv;
      }} else {{
        u32 oN[{max_nc}];
        #pragma unroll
        for (u32 c = 0u; c < {max_nc}u; ++c) {{
          const u32 idx = e + ((c < n) ? c : (n - 1u));
          oN[c] = (u32)ent_tok[idx] * 80u;
        }}
        float ag[{max_nc}], au[{max_nc}];
        #pragma unroll
        for (u32 c = 0u; c < {max_nc}u; ++c) ag[c] = au[c] = 0.0f;
        #pragma clang loop unroll(disable)
        for (u32 kbx = 0u; kbx < 20u; kbx += 2u) {{
          u32 wg[2], wu[2], dg_raw[2], du_raw[2];
          #pragma unroll
          for (u32 s = 0u; s < 2u; ++s) {{
            const u8* bpg = bg + (kbx + s) * 34u;
            const u8* bpu = bu + (kbx + s) * 34u;
            wg[s] = ld_u32(bpg + 2u + 4u * t);
            dg_raw[s] = ld_u32(bpg) & 0xffffu;
            wu[s] = ld_u32(bpu + 2u + 4u * t);
            du_raw[s] = ld_u32(bpu) & 0xffffu;
          }}
          #pragma unroll
          for (u32 s = 0u; s < 2u; ++s) {{
            u32 qg[4], qu[4];
            float dg, du;
            tq2_load_sub8_from_raw(wg[s], dg_raw[s], lane, t, s_lut, qg, dg);
            tq2_load_sub8_from_raw(wu[s], du_raw[s], lane, t, s_lut, qu, du);
            const u32 xb = (kbx + s) * 4u + b8_sub;
            #pragma unroll
            for (u32 c = 0u; c < {max_nc}u; ++c) {{
              if (c < n) {{
                const u8* b8 = xq + (u64)(oN[c] + xb) * 36ull;
                const float dx = f16_to_f32(ld_u32(b8)) * TQ_LUT_I8_SCALE;
                const u32x4 xv = ld_u32x4(b8 + 4u + q_off);
                ag[c] += (dg * dx) * (float)dot16_ss((u32x4){{qg[0], qg[1], qg[2], qg[3]}}, xv);
                au[c] += (du * dx) * (float)dot16_ss((u32x4){{qu[0], qu[1], qu[2], qu[3]}}, xv);
              }}
            }}
          }}
        }}
        #pragma unroll
        for (u32 c = 0u; c < {max_nc}u; ++c) {{
          if (c < n) {{
            const float gv = sub8_sum(ag[c]);
            const float uv = sub8_sum(au[c]);
            if (t == 0u) h_out[(u64)(e + c) * {N_FF}ull + r] = fast_silu(gv) * uv;
          }}
        }}
      }}
    }}
  }}
}}
"""


def tq2_moe_gu_hq_decode_src(
  *,
  max_nc: int = 4,
  has_signs: bool = True,
  grid_y: int = 64,
  name: str = "tq2_moe_gu_hq_decode",
) -> str:
  """Fused RDNA3 TQ2_T grouped Gate+Up + SwiGLU + FWHT-128 + Q8_1 quant decode kernel (grid=(5, gy))."""
  sign_param = ", const float* __restrict__ d_signs" if has_signs else ""
  sign_lds = "__attribute__((shared)) float s_signs[128];" if has_signs else ""
  sign_load = "if (t_id < 128u) s_signs[t_id] = d_signs[r_base + t_id];" if has_signs else ""
  sign_mul = " * s_signs[32u * k + lane]" if has_signs else ""
  return RDNA3_PRELUDE + _TQ2_DECODE_HELPERS + rf"""
KERNEL_WPE({name}, 256, 10, 16)(
    u8* __restrict__ hq_out,
    const u8* __restrict__ W_experts,
    const i32* __restrict__ grp_exp,
    const i32* __restrict__ grp_start,
    const i32* __restrict__ n_groups,
    const i32* __restrict__ ent_tok,
    const u8* __restrict__ xq{sign_param}) {{
#pragma clang fp contract(off)
  const u32 ng = (u32)n_groups[0];
  const u32 gy = wg_id_y();
  if (gy >= ng) return;

  __attribute__((shared)) u16 s_lut[2048];
  __attribute__((shared)) float s_h[{max_nc} * 128];
  {sign_lds}

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 t = t_id & 7u;
  const u32 sw = t_id >> 3;
  const u32 bx = wg_id();
  const u32 r_base = bx * 128u;
  {{
    const u32* src = (const u32*)tq_lut_i8;
    u32* dst = (u32*)s_lut;
    for (u32 i = t_id; i < 1024u; i += 256u) dst[i] = src[i];
    {sign_load}
    BAR();
  }}

  const u32 q_off = (t & 1u) * 16u;
  const u32 b8_sub = t >> 1;

  for (u32 g = gy; g < ng; g += {grid_y}u) {{
    const u32 e0 = (u32)grp_start[g];
    const u32 e1 = (u32)grp_start[g + 1u];
    if (e0 >= e1) continue;
    const u8* blob = W_experts + (u64)(u32)grp_exp[g] * {EXPERT_BLOB_BYTES}ull;

    for (u32 e = e0; e < e1; e += {max_nc}u) {{
      const u32 n = (e1 - e < {max_nc}u) ? (e1 - e) : {max_nc}u;
      if (n == 1u) {{
        const u32 xoff = (u32)ent_tok[e] * 80u;
        #pragma clang loop unroll(disable)
        for (u32 rp = 0u; rp < 4u; ++rp) {{
          const u32 r = r_base + rp * 32u + sw;
          const u8* bg = blob + (u64)r * {GU_ROW_BYTES}ull;
          const u8* bu = blob + {UP_OFF}ull + (u64)r * {GU_ROW_BYTES}ull;
          float ag = 0.0f, au = 0.0f;
          #pragma clang loop unroll(disable)
          for (u32 kbx = 0u; kbx < 20u; kbx += 4u) {{
            u32 wg[4], wu[4], dg_raw[4], du_raw[4], dx_raw[4];
            u32x4 xv[4];
            const u8* xbase = xq + (u64)(xoff + kbx * 4u + b8_sub) * 36ull;
            #pragma unroll
            for (u32 s = 0u; s < 4u; ++s) {{
              const u8* bpg = bg + (kbx + s) * 34u;
              const u8* bpu = bu + (kbx + s) * 34u;
              wg[s] = ld_u32(bpg + 2u + 4u * t);
              dg_raw[s] = ld_u32(bpg) & 0xffffu;
              wu[s] = ld_u32(bpu + 2u + 4u * t);
              du_raw[s] = ld_u32(bpu) & 0xffffu;
              const u8* b8 = xbase + s * 4u * 36ull;
              dx_raw[s] = ld_u32(b8);
              xv[s] = ld_u32x4(b8 + 4u + q_off);
            }}
            #pragma unroll
            for (u32 s = 0u; s < 4u; ++s) {{
              u32 qg[4], qu[4];
              float dg, du;
              tq2_load_sub8_from_raw(wg[s], dg_raw[s], lane, t, s_lut, qg, dg);
              tq2_load_sub8_from_raw(wu[s], du_raw[s], lane, t, s_lut, qu, du);
              const float dx = f16_to_f32(dx_raw[s]) * TQ_LUT_I8_SCALE;
              ag += (dg * dx) * (float)dot16_ss((u32x4){{qg[0], qg[1], qg[2], qg[3]}}, xv[s]);
              au += (du * dx) * (float)dot16_ss((u32x4){{qu[0], qu[1], qu[2], qu[3]}}, xv[s]);
            }}
          }}
          const float gv = sub8_sum(ag);
          const float uv = sub8_sum(au);
          if (t == 0u) s_h[rp * 32u + sw] = fast_silu(gv) * uv;
        }}
        BAR();
        if (wave == 0u) {{
          float v[4];
          #pragma unroll
          for (u32 k = 0u; k < 4u; ++k) v[k] = s_h[32u * k + lane]{sign_mul};
          fwht128_warp(v, lane);
          const u64 out_b = (u64)e * 20ull + bx * 4ull;
          #pragma unroll
          for (u32 k = 0u; k < 4u; ++k) q8_1_store_lane(v[k], hq_out + (out_b + k) * 36ull, lane);
        }}
        BAR();
      }} else {{
        u32 oN[{max_nc}];
        #pragma unroll
        for (u32 c = 0u; c < {max_nc}u; ++c) {{
          const u32 idx = e + ((c < n) ? c : (n - 1u));
          oN[c] = (u32)ent_tok[idx] * 80u;
        }}
        #pragma clang loop unroll(disable)
        for (u32 rp = 0u; rp < 4u; ++rp) {{
          const u32 r = r_base + rp * 32u + sw;
          const u8* bg = blob + (u64)r * {GU_ROW_BYTES}ull;
          const u8* bu = blob + {UP_OFF}ull + (u64)r * {GU_ROW_BYTES}ull;
          float ag[{max_nc}], au[{max_nc}];
          #pragma unroll
          for (u32 c = 0u; c < {max_nc}u; ++c) ag[c] = au[c] = 0.0f;
          #pragma clang loop unroll(disable)
          for (u32 kbx = 0u; kbx < 20u; kbx += 2u) {{
            u32 wg[2], wu[2], dg_raw[2], du_raw[2];
            #pragma unroll
            for (u32 s = 0u; s < 2u; ++s) {{
              const u8* bpg = bg + (kbx + s) * 34u;
              const u8* bpu = bu + (kbx + s) * 34u;
              wg[s] = ld_u32(bpg + 2u + 4u * t);
              dg_raw[s] = ld_u32(bpg) & 0xffffu;
              wu[s] = ld_u32(bpu + 2u + 4u * t);
              du_raw[s] = ld_u32(bpu) & 0xffffu;
            }}
            #pragma unroll
            for (u32 s = 0u; s < 2u; ++s) {{
              u32 qg[4], qu[4];
              float dg, du;
              tq2_load_sub8_from_raw(wg[s], dg_raw[s], lane, t, s_lut, qg, dg);
              tq2_load_sub8_from_raw(wu[s], du_raw[s], lane, t, s_lut, qu, du);
              const u32 xb = (kbx + s) * 4u + b8_sub;
              #pragma unroll
              for (u32 c = 0u; c < {max_nc}u; ++c) {{
                if (c < n) {{
                  const u8* b8 = xq + (u64)(oN[c] + xb) * 36ull;
                  const float dx = f16_to_f32(ld_u32(b8)) * TQ_LUT_I8_SCALE;
                  const u32x4 xv = ld_u32x4(b8 + 4u + q_off);
                  ag[c] += (dg * dx) * (float)dot16_ss((u32x4){{qg[0], qg[1], qg[2], qg[3]}}, xv);
                  au[c] += (du * dx) * (float)dot16_ss((u32x4){{qu[0], qu[1], qu[2], qu[3]}}, xv);
                }}
              }}
            }}
          }}
          #pragma unroll
          for (u32 c = 0u; c < {max_nc}u; ++c) {{
            if (c < n) {{
              const float gv = sub8_sum(ag[c]);
              const float uv = sub8_sum(au[c]);
              if (t == 0u) s_h[c * 128u + rp * 32u + sw] = fast_silu(gv) * uv;
            }}
          }}
        }}
        BAR();
        if (wave < n) {{
          float v[4];
          #pragma unroll
          for (u32 k = 0u; k < 4u; ++k) v[k] = s_h[wave * 128u + 32u * k + lane]{sign_mul};
          fwht128_warp(v, lane);
          const u64 out_b = (u64)(e + wave) * 20ull + bx * 4ull;
          #pragma unroll
          for (u32 k = 0u; k < 4u; ++k) q8_1_store_lane(v[k], hq_out + (out_b + k) * 36ull, lane);
        }}
        BAR();
      }}
    }}
  }}
}}
"""


def hadamard128_entries_q8_1_src(
  max_entries: int,
  *,
  has_signs: bool = True,
  name: str = "hadamard128_entries_q8_1",
) -> str:
  """Fuse down-input FWHT-128 + GGUF block_q8_1 quant over active grouped entries [0, grp_start[ng]) (64t/WG)."""
  NBLK_ROW = N_FF >> 7
  GRID_X = (max_entries * NBLK_ROW + 1) // 2
  sign_param = ", const float* __restrict__ signs" if has_signs else ""
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 64)(
    u8* __restrict__ hq,
    const float* __restrict__ h,
    const i32* __restrict__ grp_start,
    const i32* __restrict__ n_groups{sign_param}) {{
#pragma clang fp contract(off)
  const u32 ng = (u32)n_groups[0];
  const u32 e1 = (u32)grp_start[ng];
  const u32 total_blks = e1 * {NBLK_ROW}u;
  const u32 lane = lane_id();
  const u32 stride = {GRID_X}u * 2u;
  for (u32 w = wg_id() * 2u + (tid() >> 5); w < total_blks; w += stride) {{
    const u32 er = w / {NBLK_ROW}u;
    const u32 b = w - er * {NBLK_ROW}u;
    const u32 col0 = b << 7;
    const u64 base = (u64)er * {N_FF}ull + col0;
    float v[4];
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {{
      const u32 c = col0 + 32u * k + lane;
      float val = h[(u64)er * {N_FF}ull + c];
      {"val *= signs[c];" if has_signs else ""}
      v[k] = val;
    }}
    fwht128_warp(v, lane);
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {{
      q8_1_store_lane(v[k], hq + ((base >> 5) + k) * 36ull, lane);
    }}
  }}
}}
"""


def tq2_moe_down_combine_src(
  T: int,
  *,
  max_nc: int = 4,
  add_shexp: bool = True,
  write_gtt_mbox: bool = False,
  call_id: int = 1,
  name: str = "tq2_moe_down_combine",
) -> str:
  """Zero-atomic TQ2_T Down projection + weighted top-K combine + optional shared expert & GTT mailbox write.

  Batches all 5 NB=5 weight & activation global loads before LUT decode for full memory-level parallelism.
  Uses 320 WGs (8 rows/WG, 64 threads/WG) when write_gtt_mbox=False for full 96-CU saturation.
  """
  assert 1 <= T <= 16
  WG = 256 if write_gtt_mbox else 64
  ROWS_PER_WG = 32 if write_gtt_mbox else 8
  ROW_SHIFT = 5 if write_gtt_mbox else 3
  ROW_MASK = ROWS_PER_WG - 1
  extra_params: List[str] = []
  if add_shexp:
    extra_params.append("const float* __restrict__ shexp_out")
    extra_params.append("const float* __restrict__ sh_logit")
  if write_gtt_mbox:
    extra_params.append("const u64* __restrict__ mbox_vas")
    extra_params.append("const u32* __restrict__ tag_buf")
  extra_sig = (", " + ", ".join(extra_params)) if extra_params else ""

  sacc_decl = "" if T == 1 else f"__attribute__((shared)) float s_acc[{T * ROWS_PER_WG}];"
  sacc_init = "" if T == 1 else f"for (u32 i = t_id; i < {T * ROWS_PER_WG}u; i += {WG}u) s_acc[i] = 0.0f;"
  acc_decl = "float acc0 = 0.0f;" if T == 1 else ""
  up1 = "acc0 += w_out;" if T == 1 else f"s_acc[(u32)ent_tok[e] * {ROWS_PER_WG}u + sw] += w_out;"
  upn = "acc0 += w_out;" if T == 1 else f"s_acc[(u32)ent_tok[e + c] * {ROWS_PER_WG}u + sw] += w_out;"

  sh_add_t1 = f" + fast_sigmoid(sh_logit[0]) * shexp_out[dc]" if add_shexp else ""
  sh_add_tn = f" + fast_sigmoid(sh_logit[tk]) * shexp_out[(u64)tk * {N_EMBD}ull + dc]" if add_shexp else ""

  if T == 1 and not write_gtt_mbox:
    epilogue = rf"""
  if (t == 0u) {{
    const u32 dc = rc * {ROWS_PER_WG}u + sw;
    out[dc] = acc0{sh_add_t1};
  }}"""
  elif T == 1 and write_gtt_mbox:
    epilogue = rf"""
  if (t == 0u) {{
    const u32 dc = rc * 32u + sw;
    const float v = acc0{sh_add_t1};
    out[dc] = v;
    s_acc[sw] = v;
  }}
  BAR();"""
  else:
    epilogue = rf"""
  BAR();
  for (u32 i = t_id; i < {T * ROWS_PER_WG}u; i += {WG}u) {{
    const u32 tk = i >> {ROW_SHIFT}u;
    const u32 col = i & {ROW_MASK}u;
    const u32 dc = rc * {ROWS_PER_WG}u + col;
    const float v = s_acc[i]{sh_add_tn};
    out[(u64)tk * {N_EMBD}ull + dc] = v;
    {"s_acc[i] = v;" if write_gtt_mbox else ""}
  }}"""

  if write_gtt_mbox:
    sacc_decl = f"__attribute__((shared)) float s_acc[{T * ROWS_PER_WG}];"
    if T > 1:
      sacc_init = f"for (u32 i = t_id; i < {T * ROWS_PER_WG}u; i += {WG}u) s_acc[i] = 0.0f;"
    mbox_ep = rf"""
  BAR();
  const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
  const u32 set = tag & 1u;
  u32x4* my_data = (u32x4*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
  for (u32 q = t_id; q < {T * 4}u; q += 256u) {{
    const u32 tk = q >> 2;
    const u32 quad = q & 3u;
    const u32 base = tk * 32u + quad * 8u;
    const u32x4 pkt = (u32x4){{
      pack_bf16x2(s_acc[base + 0u], s_acc[base + 1u]),
      pack_bf16x2(s_acc[base + 2u], s_acc[base + 3u]),
      pack_bf16x2(s_acc[base + 4u], s_acc[base + 5u]),
      pack_bf16x2(s_acc[base + 6u], s_acc[base + 7u]),
    }};
    st_u32x4_volatile(my_data + (u64)tk * {N_EMBD // 8}ull + rc * 4u + quad, pkt);
  }}
  BAR();
  if (t_id == 0u) {{
    u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
    sys_fence_release();
    st_u32_volatile(my_flag + rc, tag);
  }}"""
  else:
    mbox_ep = ""

  return RDNA3_PRELUDE + _TQ2_DECODE_HELPERS + rf"""
KERNEL_WPE({name}, {WG}, 10, 16)(
    float* __restrict__ out,
    const u8* __restrict__ W_experts,
    const i32* __restrict__ grp_exp,
    const i32* __restrict__ grp_start,
    const i32* __restrict__ n_groups,
    const i32* __restrict__ ent_tok,
    const float* __restrict__ ent_weight,
    const u8* __restrict__ hq{extra_sig}) {{
  __attribute__((shared)) u16 s_lut[2048];
  {sacc_decl}

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 t = t_id & 7u;
  const u32 sw = t_id >> 3;
  const u32 rc = wg_id();
  const u32 r = rc * {ROWS_PER_WG}u + sw;

  {{
    const u32* src = (const u32*)tq_lut_i8;
    u32* dst = (u32*)s_lut;
    for (u32 i = t_id; i < 1024u; i += {WG}u) dst[i] = src[i];
    {sacc_init}
    BAR();
  }}

  {acc_decl}
  const u32 ng = (u32)n_groups[0];
  const u32 q_off = (t & 1u) * 16u;
  const u32 b8_sub = t >> 1;

  #pragma clang loop unroll(disable)
  for (u32 g = 0u; g < ng; ++g) {{
    const u32 e0 = (u32)grp_start[g];
    const u32 e1 = (u32)grp_start[g + 1u];
    if (e0 >= e1) continue;
    const u8* blob = W_experts + (u64)(u32)grp_exp[g] * {EXPERT_BLOB_BYTES}ull;
    const u8* bw = blob + {DOWN_OFF}ull + (u64)r * {D_ROW_BYTES}ull;

    for (u32 e = e0; e < e1; e += {max_nc}u) {{
      const u32 n = (e1 - e < {max_nc}u) ? (e1 - e) : {max_nc}u;
      if (n == 1u) {{
        float acc = 0.0f;
        u32 wr[5], d16[5], dx_raw[5];
        u32x4 xv[5];
        const u8* hbase = hq + (u64)(e * 20u + b8_sub) * 36ull;
        #pragma unroll
        for (u32 kbx = 0u; kbx < 5u; ++kbx) {{
          const u8* bp = bw + kbx * 34u;
          wr[kbx] = ld_u32(bp + 2u + 4u * t);
          d16[kbx] = ld_u32(bp) & 0xffffu;
          const u8* b8 = hbase + (u64)kbx * 4ull * 36ull;
          dx_raw[kbx] = ld_u32(b8);
          xv[kbx] = ld_u32x4(b8 + 4u + q_off);
        }}
        #pragma unroll
        for (u32 kbx = 0u; kbx < 5u; ++kbx) {{
          u32 q[4];
          float d;
          tq2_load_sub8_from_raw(wr[kbx], d16[kbx], lane, t, s_lut, q, d);
          const float dx = f16_to_f32(dx_raw[kbx]) * TQ_LUT_I8_SCALE;
          acc += (d * dx) * (float)dot16_ss((u32x4){{q[0], q[1], q[2], q[3]}}, xv[kbx]);
        }}
        acc = sub8_sum(acc);
        if (t == 0u) {{
          const float w_out = ent_weight[e] * acc;
          {up1}
        }}
      }} else {{
        float sN[{max_nc}];
        #pragma unroll
        for (u32 c = 0u; c < {max_nc}u; ++c) sN[c] = 0.0f;
        u32 wr[5], d16[5];
        #pragma unroll
        for (u32 kbx = 0u; kbx < 5u; ++kbx) {{
          const u8* bp = bw + kbx * 34u;
          wr[kbx] = ld_u32(bp + 2u + 4u * t);
          d16[kbx] = ld_u32(bp) & 0xffffu;
        }}
        #pragma unroll
        for (u32 kbx = 0u; kbx < 5u; ++kbx) {{
          u32 q[4];
          float d;
          tq2_load_sub8_from_raw(wr[kbx], d16[kbx], lane, t, s_lut, q, d);
          const u32 xb = kbx * 4u + b8_sub;
          #pragma unroll
          for (u32 c = 0u; c < {max_nc}u; ++c) {{
            if (c < n) {{
              const u8* b8 = hq + (u64)((e + c) * 20u + xb) * 36ull;
              const float dx = f16_to_f32(ld_u32(b8)) * TQ_LUT_I8_SCALE;
              const u32x4 xv = ld_u32x4(b8 + 4u + q_off);
              sN[c] += (d * dx) * (float)dot16_ss((u32x4){{q[0], q[1], q[2], q[3]}}, xv);
            }}
          }}
        }}
        #pragma unroll
        for (u32 c = 0u; c < {max_nc}u; ++c) {{
          if (c < n) {{
            const float sv = sub8_sum(sN[c]);
            if (t == 0u) {{
              const float w_out = ent_weight[e + c] * sv;
              {upn}
            }}
          }}
        }}
      }}
    }}
  }}{epilogue}{mbox_ep}
}}
"""


# -----------------------------------------------------------------------------
# 3. Shared Expert Fused SwiGLU (Q8_0 Decode, supports n_ff_local = 320 or 640)
# -----------------------------------------------------------------------------

def shexp_gate_up_swiglu_q8_src(
  T: int,
  n_ff_local: int = N_FF,
  *,
  name: str = "shexp_gate_up_swiglu_q8",
) -> str:
  """Fused Q8_0 Shared Expert Gate+Up -> SwiGLU -> block_q8_1 quant in ONE launch."""
  assert n_ff_local % 32 == 0 and 1 <= T <= 16
  NB = N_EMBD // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  NBLK_FF = n_ff_local // 32
  T_CHUNK = min(T, 4)
  N_CHUNKS = (T + T_CHUNK - 1) // T_CHUNK

  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    u8* __restrict__ hq_out,
    const u8* __restrict__ W_gate,
    const u8* __restrict__ W_up,
    const u8* __restrict__ xq) {{
  __attribute__((shared)) float s_h[{T_CHUNK} * 32];
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 rblk = wg_id();

  #pragma clang loop unroll(disable)
  for (u32 tc = 0u; tc < {N_CHUNKS}u; ++tc) {{
    const u32 t0 = tc * {T_CHUNK}u;
    for (u32 rr = 0u; rr < 4u; ++rr) {{
      const u32 local_r = wave * 4u + rr;
      const u32 row = rblk * 32u + local_r;
      const u8* wg_row = W_gate + (u64)row * {ROW_BYTES}ull;
      const u8* wu_row = W_up + (u64)row * {ROW_BYTES}ull;

      float ag[{T_CHUNK}], au[{T_CHUNK}];
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) ag[tk] = au[tk] = 0.0f;

      #pragma clang loop unroll(disable)
      for (u32 b = lane; b < {NB}u; b += 32u) {{
        const u8* bpg = wg_row + (u64)b * 34ull;
        const u8* bpu = wu_row + (u64)b * 34ull;
        const float dg = f16_to_f32(ld_u32(bpg));
        const u32x4 qgA = ld_u32x4(bpg + 2u), qgB = ld_u32x4(bpg + 18u);
        const float du = f16_to_f32(ld_u32(bpu));
        const u32x4 quA = ld_u32x4(bpu + 2u), quB = ld_u32x4(bpu + 18u);
        #pragma unroll
        for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
          const u32 tk_g = t0 + (u32)tk;
          if (tk_g < {T}u) {{
            const u8* xp = xq + (u64)tk_g * {X_ROW_BYTES}ull + (u64)b * 36ull;
            const float dx = f16_to_f32(ld_u32(xp));
            const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
            ag[tk] += dg * dx * (float)(dot16_ss(qgA, xA) + dot16_ss(qgB, xB));
            au[tk] += du * dx * (float)(dot16_ss(quA, xA) + dot16_ss(quB, xB));
          }}
        }}
      }}
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
        const u32 tk_g = t0 + (u32)tk;
        if (tk_g < {T}u) {{
          const float gval = wave_sum(ag[tk]);
          const float uval = wave_sum(au[tk]);
          if (lane == 0u) s_h[tk * 32u + local_r] = fast_silu(gval) * uval;
        }}
      }}
    }}
    BAR();
    if (wave < {T_CHUNK}u) {{
      const u32 tk_g = t0 + wave;
      if (tk_g < {T}u) {{
        q8_1_store_lane(s_h[wave * 32u + lane], hq_out + ((u64)tk_g * {NBLK_FF}ull + rblk) * 36ull, lane);
      }}
    }}
    BAR();
  }}
}}
"""


def shexp_down_gated_src(
  T: int,
  n_ff_local: int = N_FF,
  *,
  apply_gate: bool = True,
  name: str = "shexp_down_gated",
) -> str:
  """Q8_0 Shared Expert Down projection [T, 2560] with optional fused sigmoid(sh_logit[t]) scaling."""
  assert n_ff_local % 32 == 0 and 1 <= T <= 16
  NB = n_ff_local // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  T_CHUNK = min(T, 8)
  N_CHUNKS = (T + T_CHUNK - 1) // T_CHUNK
  gate_param = ", const float* __restrict__ sh_logit" if apply_gate else ""
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out,
    const u8* __restrict__ W_down,
    const u8* __restrict__ hq{gate_param}) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 row = wg_id() * 8u + wave;
  if (row >= {N_EMBD}u) return;
  const u8* wrow = W_down + (u64)row * {ROW_BYTES}ull;

  #pragma clang loop unroll(disable)
  for (u32 tc = 0u; tc < {N_CHUNKS}u; ++tc) {{
    const u32 t0 = tc * {T_CHUNK}u;
    float acc[{T_CHUNK}];
    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) acc[tk] = 0.0f;

    #pragma clang loop unroll(disable)
    for (u32 b = lane; b < {NB}u; b += 32u) {{
      const u8* bp = wrow + (u64)b * 34ull;
      const float dw = f16_to_f32(ld_u32(bp));
      const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
        const u32 tk_g = t0 + (u32)tk;
        if (tk_g < {T}u) {{
          const u8* xp = hq + (u64)tk_g * {X_ROW_BYTES}ull + (u64)b * 36ull;
          const float dx = f16_to_f32(ld_u32(xp));
          const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
          acc[tk] += dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
        }}
      }}
    }}
    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
      const u32 tk_g = t0 + (u32)tk;
      if (tk_g < {T}u) {{
        float s = wave_sum(acc[tk]);
        {"s *= fast_sigmoid(sh_logit[tk_g]);" if apply_gate else ""}
        if (lane == 0u) out[(u64)tk_g * {N_EMBD}ull + row] = s;
      }}
    }}
  }}
}}
"""


def shexp_gu_f32_src(
  T: int,
  n_ff_local: int = N_FF,
  *,
  name: str = "shexp_gu_f32",
) -> str:
  """High-CU-saturation Q8_0 Shared Expert Gate+Up -> SwiGLU -> f32[T, n_ff_local] (2 rows/WG, 4 waves/row)."""
  assert n_ff_local % 32 == 0 and 1 <= T <= 16
  NB = N_EMBD // 32  # 80
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  T_CHUNK = T if T <= 8 else 4
  N_CHUNKS = (T + T_CHUNK - 1) // T_CHUNK
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ h_out,
    const u8* __restrict__ W_gate,
    const u8* __restrict__ W_up,
    const u8* __restrict__ xq) {{
  __attribute__((shared)) float sg[8 * {T_CHUNK}];
  __attribute__((shared)) float su[8 * {T_CHUNK}];
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 rr_w = wave >> 2;
  const u32 kw = wave & 3u;
  const u32 row = wg_id() * 2u + rr_w;
  if (row >= {n_ff_local}u) return;

  const u8* wg_row = W_gate + (u64)row * {ROW_BYTES}ull;
  const u8* wu_row = W_up + (u64)row * {ROW_BYTES}ull;

  #pragma clang loop unroll(disable)
  for (u32 tc = 0u; tc < {N_CHUNKS}u; ++tc) {{
    const u32 t0 = tc * {T_CHUNK}u;
    float ag[{T_CHUNK}], au[{T_CHUNK}];
    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) ag[tk] = au[tk] = 0.0f;

    if (lane < 20u) {{
      const u32 bb = kw * 20u + lane;
      const u8* bpg = wg_row + (u64)bb * 34ull;
      const u8* bpu = wu_row + (u64)bb * 34ull;
      const float dg = f16_to_f32(ld_u32(bpg));
      const u32x4 qgA = ld_u32x4(bpg + 2u), qgB = ld_u32x4(bpg + 18u);
      const float du = f16_to_f32(ld_u32(bpu));
      const u32x4 quA = ld_u32x4(bpu + 2u), quB = ld_u32x4(bpu + 18u);
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
        const u32 tk_g = t0 + (u32)tk;
        if (tk_g < {T}u) {{
          const u8* xp = xq + (u64)tk_g * {X_ROW_BYTES}ull + (u64)bb * 36ull;
          const float dx = f16_to_f32(ld_u32(xp));
          const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
          ag[tk] = dg * dx * (float)(dot16_ss(qgA, xA) + dot16_ss(qgB, xB));
          au[tk] = du * dx * (float)(dot16_ss(quA, xA) + dot16_ss(quB, xB));
        }}
      }}
    }}
    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
      const float gs = wave_sum(ag[tk]);
      const float us = wave_sum(au[tk]);
      if (lane == 0u) {{
        sg[wave * {T_CHUNK}u + (u32)tk] = gs;
        su[wave * {T_CHUNK}u + (u32)tk] = us;
      }}
    }}
    BAR();
    if (t_id < 2u * {T_CHUNK}u) {{
      const u32 rr = t_id / {T_CHUNK}u;
      const u32 tk = t_id - rr * {T_CHUNK}u;
      const u32 tk_g = t0 + tk;
      if (tk_g < {T}u) {{
        const u32 wb = rr * 4u;
        const float gv = sg[wb * {T_CHUNK}u + tk] + sg[(wb + 1u) * {T_CHUNK}u + tk]
                       + sg[(wb + 2u) * {T_CHUNK}u + tk] + sg[(wb + 3u) * {T_CHUNK}u + tk];
        const float uv = su[wb * {T_CHUNK}u + tk] + su[(wb + 1u) * {T_CHUNK}u + tk]
                       + su[(wb + 2u) * {T_CHUNK}u + tk] + su[(wb + 3u) * {T_CHUNK}u + tk];
        h_out[(u64)tk_g * {n_ff_local}ull + wg_id() * 2u + rr] = fast_silu(gv) * uv;
      }}
    }}
    BAR();
  }}
}}
"""


def shexp_down_f32_src(
  T: int,
  n_ff_local: int = N_FF,
  *,
  apply_gate: bool = True,
  name: str = "shexp_down_f32",
) -> str:
  """LDS-quantizing Q8_0 Shared Expert Down projection reading f32[T, n_ff_local] with 20-lane dot16_ss."""
  assert n_ff_local % 32 == 0 and 1 <= T <= 16
  NB = n_ff_local // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  T_CHUNK = min(T, 8)
  N_CHUNKS = (T + T_CHUNK - 1) // T_CHUNK
  gate_param = ", const float* __restrict__ sh_logit" if apply_gate else ""

  if NB == 10:
    dot_body = rf"""
    if (lane < 20u) {{
      const u32 b = lane >> 1;
      const u32 h_half = lane & 1u;
      const u8* bp = wrow + (u64)b * 34ull;
      const float dw = f16_to_f32(ld_u32(bp));
      const u32x4 qw = ld_u32x4(bp + 2u + h_half * 16u);
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
        const u32 tk_g = t0 + (u32)tk;
        if (tk_g < {T}u) {{
          const u8* xp = s_hq + (u64)((u32)tk * {NB}u + b) * 36ull;
          const float dx = f16_to_f32(ld_u32(xp));
          const u32x4 xw = ld_u32x4(xp + 4u + h_half * 16u);
          acc[tk] = dw * dx * (float)dot16_ss(qw, xw);
        }}
      }}
    }}"""
  else:
    dot_body = rf"""
    #pragma clang loop unroll(disable)
    for (u32 b = lane; b < {NB}u; b += 32u) {{
      const u8* bp = wrow + (u64)b * 34ull;
      const float dw = f16_to_f32(ld_u32(bp));
      const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
        const u32 tk_g = t0 + (u32)tk;
        if (tk_g < {T}u) {{
          const u8* xp = s_hq + (u64)((u32)tk * {NB}u + b) * 36ull;
          const float dx = f16_to_f32(ld_u32(xp));
          const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
          acc[tk] += dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
        }}
      }}
    }}"""

  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out,
    const u8* __restrict__ W_down,
    const float* __restrict__ h_in{gate_param}) {{
  __attribute__((shared)) u8 s_hq[{T_CHUNK * NB * Q8_1_BLOCK_BYTES}];
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 row = wg_id() * 8u + wave;
  const u8* wrow = W_down + (u64)row * {ROW_BYTES}ull;

  #pragma clang loop unroll(disable)
  for (u32 tc = 0u; tc < {N_CHUNKS}u; ++tc) {{
    const u32 t0 = tc * {T_CHUNK}u;
    const u32 cur_t = ({T}u - t0 < {T_CHUNK}u) ? ({T}u - t0) : {T_CHUNK}u;
    for (u32 b_idx = wave; b_idx < cur_t * {NB}u; b_idx += 8u) {{
      const u32 tk = b_idx / {NB}u;
      const u32 blk = b_idx - tk * {NB}u;
      const float xi = h_in[(u64)(t0 + tk) * {n_ff_local}ull + blk * 32u + lane];
      q8_1_store_lane(xi, s_hq + (u64)b_idx * 36ull, lane);
    }}
    BAR();

    float acc[{T_CHUNK}];
    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) acc[tk] = 0.0f;{dot_body}
    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
      const u32 tk_g = t0 + (u32)tk;
      if (tk_g < {T}u) {{
        float s = wave_sum(acc[tk]);
        {"s *= fast_sigmoid(sh_logit[tk_g]);" if apply_gate else ""}
        if (lane == 0u) out[(u64)tk_g * {N_EMBD}ull + row] = s;
      }}
    }}
    BAR();
  }}
}}
"""


# -----------------------------------------------------------------------------
# 4. RDNA3 TQ2_T FP16 WMMA Prefill MoE (T=64..4096, 128x64x32 High-Occupancy)
# -----------------------------------------------------------------------------

def hadamard128_f32_to_f16_src(
  T: int,
  cols: int = N_EMBD,
  *,
  has_signs: bool = True,
  name: str = "hadamard128_f32_to_f16",
) -> str:
  """1-pass FP32 -> 0-LDS Wave32 FWHT-128 -> FP16 rows (gate/up input into TQ2_T WMMA prefill)."""
  assert cols % 128 == 0 and T >= 1
  NBLK_ROW = cols >> 7
  TOTAL_BLKS = T * NBLK_ROW
  sign_param = ", const float* __restrict__ signs" if has_signs else ""
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    f16* __restrict__ y,
    const float* __restrict__ x{sign_param}) {{
#pragma clang fp contract(off)
  const u32 w = wg_id() * 8u + (tid() >> 5);
  if (w >= {TOTAL_BLKS}u) return;
  const u32 lane = lane_id();
  const u32 c0 = (w % {NBLK_ROW}u) << 7;
  const float* px = x + (u64)w * 128ull;
  f16* py = y + (u64)w * 128ull;
  float v[4];
  #pragma unroll
  for (u32 k = 0u; k < 4u; ++k) {{
    const u32 idx = 32u * k + lane;
    const float rv = px[idx] {"* signs[c0 + idx]" if has_signs else ""};
    v[k] = is_finite_f32(rv) ? rv : 0.0f;
  }}
  fwht128_warp(v, lane);
  #pragma unroll
  for (u32 k = 0u; k < 4u; ++k) {{
    py[32u * k + lane] = f32_to_f16_clamped(v[k]);
  }}
}}
"""


def hadamard128_f16_inplace_src(
  max_entries: int,
  cols: int = N_FF,
  *,
  has_signs: bool = True,
  name: str = "hadamard128_f16_inplace",
) -> str:
  """In-place FP16 Wave32 FWHT-128 over active prefill entries [0, meta_out[1]) of h16 [max_entries, 640]."""
  assert cols % 128 == 0 and max_entries >= 1
  BLK = cols >> 7
  GRID_X = min(768, (max_entries * BLK + 7) // 8)
  sign_param = ", const float* __restrict__ signs" if has_signs else ""
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    f16* __restrict__ h16,
    const i32* __restrict__ meta_out{sign_param}) {{
#pragma clang fp contract(off)
  const u32 m = (u32)meta_out[1];
  const u32 total = m * {BLK}u;
  const u32 lane = lane_id();
  const u32 stride = {GRID_X}u * 8u;
  for (u32 w = wg_id() * 8u + (tid() >> 5); w < total; w += stride) {{
    const u32 row = w / {BLK}u;
    const u32 b = w - row * {BLK}u;
    f16* p = h16 + (u64)row * {cols}ull + (u64)b * 128ull;
    float v[4];
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {{
      const u32 idx = 32u * k + lane;
      const float rv = (float)p[idx] {"* signs[b * 128u + idx]" if has_signs else ""};
      v[k] = is_finite_f32(rv) ? rv : 0.0f;
    }}
    fwht128_warp(v, lane);
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {{
      p[32u * k + lane] = f32_to_f16_clamped(v[k]);
    }}
  }}
}}
"""


_NH11P_HELPERS = TQ_LUT_I8_C_DEF + r"""
#define LDS_BAR() do { \
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); \
  __builtin_amdgcn_s_barrier(); \
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); \
} while (0)

DEV f16x16 nh_ld_f16x16(const f16* p) {
  f16x16 v;
  __builtin_memcpy(&v, p, 32);
  return v;
}

DEV u32 permlanex16_u32(u32 v) {
  return (u32)__builtin_amdgcn_permlanex16(0, (i32)v, 0x76543210u, 0xfedcba98u, true, false);
}

DEV u32 u_s(u32 v) {
  return (u32)__builtin_amdgcn_readfirstlane((i32)v);
}

DEV float silu_fast_hw(float x) {
  float e;
  const float k = -1.4426950408889634f * x;
  __asm__("v_exp_f32_e32 %0, %1" : "=v"(e) : "v"(k));
  const float r = __builtin_amdgcn_rcpf(1.0f + e);
  return (x > 88.0f) ? x : ((x < -88.0f) ? 0.0f : (x * r));
}

// Decodes 16 weights (4 trellis steps, 32 B into 8 f16x2 words) using 8 KB pre-scaled FP16 LDS LUT.
DEV void nh_put_32_from_128(
    u32 w_a, u32 prev_byte, f16x2 d2, const u32* __restrict__ lut32, u32 (&hw)[8]) {
  u32 prev = prev_byte;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32 b = (w_a >> (8u * (u32)j)) & 0xffu;
    const u32 st = ((prev << 8) | b) & 0x7fffu;
    prev = b;
    const u32 x = st * 0x9e3779b1u;
    const u32 p0 = lut32[x >> 21];
    const u32 p1 = lut32[(x >> 10) & 2047u];
    hw[2 * j]     = __builtin_bit_cast(u32, __builtin_bit_cast(f16x2, p0) * d2);
    hw[2 * j + 1] = __builtin_bit_cast(u32, __builtin_bit_cast(f16x2, p1) * d2);
  }
}
"""


def _tq2_moe_wmma_prefill_src(*, is_gu: bool, dm_bf16: bool = True, name: str) -> str:
  """Persistent WGP work-stealing FP16 WMMA TQ2_T prefill kernel (16 waves/SIMD, half-wave coop dequant, XOR-swizzled 16 KB LDS)."""
  KD = N_EMBD if is_gu else N_FF
  NB = KD // 128
  NS = KD // 32
  NFB = (2 * N_FF // 128) if is_gu else (N_EMBD // 128)
  CTR_IDX = 2 if is_gu else 3
  if is_gu:
    out_decl = "f16* __restrict__ h16_out"
  else:
    out_decl = "u16* __restrict__ dm_out" if dm_bf16 else "float* __restrict__ dm_out"
  extra_in = ", const i32* __restrict__ ent_tok" if is_gu else ""

  if is_gu:
    woff_expr = rf"(((l16 & 1u) ? {UP_OFF}u : 0u) + (fb * 64u + wave * 8u + (l16 >> 1)) * {GU_ROW_BYTES}u)"
    srow_load = """
    if (t_id < 64u) {
      ((i32*)&bt[1][32][0])[t_id] = ent_tok[row0 + ((t_id < nrows) ? t_id : 0u)];
    }
    LDS_BAR();
    const u32 my_tok = (u32)((const i32*)&bt[1][32][0])[t_id >> 2];"""

    def ep_j(j: int) -> str:
      return rf"""
      if ({16 * j}u + lep < nrows) {{
        u32x4 pack4;
        {{
          const float u0 = permlanex16_f32(acc{j}[0]), u1 = permlanex16_f32(acc{j}[1]);
          pack4.x = pack_f16x2((float)f32_to_f16_clamped(silu_fast_hw(acc{j}[0]) * u0), (float)f32_to_f16_clamped(silu_fast_hw(acc{j}[1]) * u1));
        }}
        {{
          const float u2 = permlanex16_f32(acc{j}[2]), u3 = permlanex16_f32(acc{j}[3]);
          pack4.y = pack_f16x2((float)f32_to_f16_clamped(silu_fast_hw(acc{j}[2]) * u2), (float)f32_to_f16_clamped(silu_fast_hw(acc{j}[3]) * u3));
        }}
        {{
          const float u4 = permlanex16_f32(acc{j}[4]), u5 = permlanex16_f32(acc{j}[5]);
          pack4.z = pack_f16x2((float)f32_to_f16_clamped(silu_fast_hw(acc{j}[4]) * u4), (float)f32_to_f16_clamped(silu_fast_hw(acc{j}[5]) * u5));
        }}
        {{
          const float u6 = permlanex16_f32(acc{j}[6]), u7 = permlanex16_f32(acc{j}[7]);
          pack4.w = pack_f16x2((float)f32_to_f16_clamped(silu_fast_hw(acc{j}[6]) * u6), (float)f32_to_f16_clamped(silu_fast_hw(acc{j}[7]) * u7));
        }}
        if (hi == 0u) __builtin_memcpy(out_base + ({16 * j}u + lep) * {N_FF}u, &pack4, 16);
      }}"""

    epilogue = rf"""
      u32 lep = lane & 15u; __asm__("" : "+v"(lep));
      f16* out_base = h16_out + (u64)row0 * {N_FF}ull + fb * 64u + wave * 8u;
      {ep_j(0)}{ep_j(1)}{ep_j(2)}{ep_j(3)}"""
  else:
    woff_expr = rf"({DOWN_OFF}u + (fb * 128u + wave * 16u + l16) * {D_ROW_BYTES}u)"
    srow_load = """
    const u32 my_tok = row0 + (((t_id >> 2) < nrows) ? (t_id >> 2) : 0u);"""

    def ep_j(j: int) -> str:
      if dm_bf16:
        store_code = rf"""
          u32x4 pk;
          if (hi == 0u) {{
            pk.x = pack_bf16x2(acc{j}[0], p0); pk.y = pack_bf16x2(acc{j}[1], p1);
            pk.z = pack_bf16x2(acc{j}[2], p2); pk.w = pack_bf16x2(acc{j}[3], p3);
          }} else {{
            pk.x = pack_bf16x2(p0, acc{j}[4]); pk.y = pack_bf16x2(p1, acc{j}[5]);
            pk.z = pack_bf16x2(p2, acc{j}[6]); pk.w = pack_bf16x2(p3, acc{j}[7]);
          }}
          __builtin_memcpy(out_base + ({16 * j}u + lep) * {N_EMBD}u, &pk, 16);"""
      else:
        store_code = rf"""
          float* dp = out_base + ({16 * j}u + lep) * {N_EMBD}u;
          if (hi == 0u) {{
            st_f32x4(dp + 0u, (f32x4){{acc{j}[0], p0, acc{j}[1], p1}});
            st_f32x4(dp + 4u, (f32x4){{acc{j}[2], p2, acc{j}[3], p3}});
          }} else {{
            st_f32x4(dp + 0u, (f32x4){{p0, acc{j}[4], p1, acc{j}[5]}});
            st_f32x4(dp + 4u, (f32x4){{p2, acc{j}[6], p3, acc{j}[7]}});
          }}"""
      return rf"""
      if ({16 * j}u + lep < nrows) {{
        const float p0 = shfl_xor_c_f32<16u>((hi == 0u) ? acc{j}[4] : acc{j}[0]);
        const float p1 = shfl_xor_c_f32<16u>((hi == 0u) ? acc{j}[5] : acc{j}[1]);
        const float p2 = shfl_xor_c_f32<16u>((hi == 0u) ? acc{j}[6] : acc{j}[2]);
        const float p3 = shfl_xor_c_f32<16u>((hi == 0u) ? acc{j}[7] : acc{j}[3]);
        {store_code}
      }}"""

    ptr_ty = "u16*" if dm_bf16 else "float*"
    epilogue = rf"""
      u32 lep = lane & 15u; __asm__("" : "+v"(lep));
      {ptr_ty} out_base = dm_out + (u64)row0 * {N_EMBD}ull + fb * 128u + wave * 16u + hi * 8u;
      {ep_j(0)}{ep_j(1)}{ep_j(2)}{ep_j(3)}"""

  def q_body(buf_s: str, b_sync_s: str) -> str:
    return rf"""
          u32 hw[8];
          nh_put_32_from_128(w_me, p_me, d2_val, s_lut_f16, hw);
          u32 other[8];
          #pragma unroll
          for (int i = 0; i < 8; ++i) other[i] = permlanex16_u32(hw[i]);
          f16x16 B0_pre = nh_ld_f16x16(&bt[{buf_s}][0][0] + bt_rd0_off);
          if (hi) {{
            #pragma unroll
            for (int i = 0; i < 8; ++i) __asm__("v_swap_b32 %0, %1" : "+v"(hw[i]), "+v"(other[i]));
          }}
          __builtin_amdgcn_sched_barrier(0);
          {{
            const f16* bp = &bt[{buf_s}][0][0] + bt_rd0_off;
            f16x16 A0; __builtin_memcpy(&A0, hw, 32);
            {{ acc0 = wmma_f16_f32(A0, B0_pre, acc0); __asm__("" : "+v"(acc0)); }}
            __builtin_amdgcn_sched_barrier(0);
            if (nrows > 16u) {{ const f16x16 B = nh_ld_f16x16(bp + 512u); acc1 = wmma_f16_f32(A0, B, acc1); }}
            __builtin_amdgcn_sched_barrier(0);
            if (nrows > 32u) {{ const f16x16 B = nh_ld_f16x16(bp + 1024u); acc2 = wmma_f16_f32(A0, B, acc2); }}
            __builtin_amdgcn_sched_barrier(0);
            if (nrows > 48u) {{ const f16x16 B = nh_ld_f16x16(bp + 1536u); acc3 = wmma_f16_f32(A0, B, acc3); }}
            __builtin_amdgcn_sched_barrier(0);
          }}
          {{
            const f16* bp = &bt[{buf_s}][0][0] + (bt_rd0_off ^ 16u);
            f16x16 A1; __builtin_memcpy(&A1, other, 32);
            {{ const f16x16 B = nh_ld_f16x16(bp); acc0 = wmma_f16_f32(A1, B, acc0); __asm__("" : "+v"(acc0)); }}
            __builtin_amdgcn_sched_barrier(0);
            if (nrows > 16u) {{ const f16x16 B = nh_ld_f16x16(bp + 512u); acc1 = wmma_f16_f32(A1, B, acc1); }}
            __builtin_amdgcn_sched_barrier(0);
            if (nrows > 32u) {{ const f16x16 B = nh_ld_f16x16(bp + 1024u); acc2 = wmma_f16_f32(A1, B, acc2); }}
            __builtin_amdgcn_sched_barrier(0);
            if (nrows > 48u) {{ const f16x16 B = nh_ld_f16x16(bp + 1536u); acc3 = wmma_f16_f32(A1, B, acc3); }}
            __builtin_amdgcn_sched_barrier(0);
          }}
          {b_sync_s}"""

  b0_sync = rf"""
          {{
            const u32 br = t_id >> 2, bc_sw = (t_id & 3u) ^ (((br >> 1) & 1u) << 1);
            if (br < nrows) __builtin_memcpy(&bt[1][br][bc_sw * 8u], &b_cur, 16);
            const u32 s_abs = kbx * 4u + h * 2u;
            if ((br < nrows) && (s_abs + 2u < {NS}u)) b_cur = ld_u32x4((const u8*)act + boff + (s_abs + 2u) * 64u);
            LDS_BAR();
          }}"""
  b1_sync = rf"""
          if (h == 0u || kbx + 1u < {NB}u) {{
            const u32 br = t_id >> 2, bc_sw = (t_id & 3u) ^ (((br >> 1) & 1u) << 1);
            if (br < nrows) __builtin_memcpy(&bt[0][br][bc_sw * 8u], &b_cur, 16);
            const u32 s_abs = kbx * 4u + h * 2u + 1u;
            if ((br < nrows) && (s_abs + 2u < {NS}u)) b_cur = ld_u32x4((const u8*)act + boff + (s_abs + 2u) * 64u);
            if (h == 1u) {{
              const u32 woff_n = woff + (kbx + 1u) * 34u;
              w_cur = ld_u32x4(blob + woff_n + ((hi == 0u) ? 2u : 18u));
              if (hi == 0u) d_val = ld_u32(blob + woff_n);
            }}
            LDS_BAR();
          }}"""

  return RDNA3_PRELUDE + _NH11P_HELPERS + rf"""
KERNEL_WPE({name}, 256, 16, 16)(
    {out_decl},
    const u8* __restrict__ W_experts,
    const f16* __restrict__ act,
    const i32* __restrict__ tiles,
    i32* __restrict__ meta_inout{extra_in}) {{
  __attribute__((shared, aligned(16))) f16 bt[2][64][32];
  __attribute__((shared, aligned(16))) u32 s_lut_f16[2048];

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = u_s(t_id >> 5);
  const u32 l16 = lane & 15u;
  const u32 hi = lane >> 4;
  const u32 bt_rd0_off = (l16 << 5) | ((l16 & 2u) << 3);

  for (u32 i = t_id; i < 1024u; i += 256u) {{
    const u32 g = ((const u32*)tq_lut_i8)[i];
    const f16x2 lo = {{
      (f16)((float)(i8)(g & 0xffu) * TQ_LUT_I8_SCALE),
      (f16)((float)(i8)((g >> 8) & 0xffu) * TQ_LUT_I8_SCALE)
    }};
    const f16x2 hi2 = {{
      (f16)((float)(i8)((g >> 16) & 0xffu) * TQ_LUT_I8_SCALE),
      (f16)((float)(i8)(g >> 24) * TQ_LUT_I8_SCALE)
    }};
    s_lut_f16[2u * i]      = __builtin_bit_cast(u32, lo);
    s_lut_f16[2u * i + 1u] = __builtin_bit_cast(u32, hi2);
  }}
  LDS_BAR();

  const u32 n_tiles = u_s((u32)meta_inout[0]);
  const u32 nwork = n_tiles * {NFB}u;
  u32* work_ctr = (u32*)(meta_inout + {CTR_IDX});

  for (;;) {{
    if (t_id == 0u) *(u32*)&bt[1][0][0] = dev_atomic_add_u32(work_ctr, 1u);
    LDS_BAR();
    const u32 w = u_s(*(const u32*)&bt[1][0][0]);
    if (w >= nwork) break;

    const u32 ti = w / {NFB}u;
    const u32 fb = w - ti * {NFB}u;
    const u32 e_loc = u_s((u32)tiles[(u64)ti * 4ull + 0ull]);
    const u32 row0  = u_s((u32)tiles[(u64)ti * 4ull + 1ull]);
    const u32 nrows = u_s((u32)tiles[(u64)ti * 4ull + 2ull]);
    if (nrows == 0u) {{ LDS_BAR(); continue; }}
    {srow_load}

    const u8* blob = W_experts + (u64)e_loc * {EXPERT_BLOB_BYTES}ull;
    const u32 woff = {woff_expr};
    const u32 boff = (my_tok * {KD}u + 8u * (t_id & 3u)) * 2u;

    f32x8 acc0 = (f32x8){{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    f32x8 acc1 = (f32x8){{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    f32x8 acc2 = (f32x8){{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    f32x8 acc3 = (f32x8){{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    u32x4 b_cur = {{0u, 0u, 0u, 0u}};
    if ((t_id >> 2) < nrows) b_cur = ld_u32x4((const u8*)act + boff);
    u32x4 w_cur = ld_u32x4(blob + woff + ((hi == 0u) ? 2u : 18u));
    u32 d_val = (hi == 0u) ? ld_u32(blob + woff) : 0u;
    {{
      const u32 br = t_id >> 2;
      const u32 bc_sw = (t_id & 3u) ^ (((br >> 1) & 1u) << 1);
      if (br < nrows) __builtin_memcpy(&bt[0][br][bc_sw * 8u], &b_cur, 16);
    }}
    if (((t_id >> 2) < nrows) && ({NS}u > 1u)) b_cur = ld_u32x4((const u8*)act + boff + 64u);
    LDS_BAR();

    #pragma clang loop unroll(disable)
    for (u32 kbx = 0u; kbx < {NB}u; ++kbx) {{
      const u32 d_raw = hi ? permlanex16_u32(d_val) : d_val;
      const f16 d_h = __builtin_bit_cast(f16, (u16)(d_raw & 0xffffu));
      const f16x2 d2_val = {{d_h, d_h}};
      u32 prev_end = permlanex16_u32(w_cur.w) >> 24;

      #pragma clang loop unroll(disable)
      for (u32 h = 0u; h < 2u; ++h) {{
        {{
          const u32 wb_o = permlanex16_u32(w_cur.y);
          const u32 pb_o = permlanex16_u32(w_cur.x >> 24);
          const u32 w_me = (hi == 0u) ? w_cur.x : wb_o;
          const u32 p_me = (hi == 0u) ? prev_end : pb_o;
          {q_body("0", b0_sync)}
        }}
        {{
          const u32 wb_o = permlanex16_u32(w_cur.w);
          const u32 pb_o = permlanex16_u32(w_cur.z >> 24);
          const u32 w_me = (hi == 0u) ? w_cur.z : wb_o;
          const u32 p_me = (hi == 0u) ? (w_cur.y >> 24) : pb_o;
          prev_end = w_cur.w >> 24;
          if (h == 0u) {{
            w_cur.x = permlanex16_u32(w_cur.x);
            w_cur.y = permlanex16_u32(w_cur.y);
            w_cur.z = permlanex16_u32(w_cur.z);
            w_cur.w = wb_o;
          }}
          {q_body("1", b1_sync)}
        }}
      }}
    }}{epilogue}
    LDS_BAR();
  }}
}}
"""


def tq2_moe_wmma_prefill_gu_src(name: str = "tq2_moe_wmma_prefill_gu") -> str:
  return _tq2_moe_wmma_prefill_src(is_gu=True, name=name)


def tq2_moe_wmma_prefill_down_src(
  name: str = "tq2_moe_wmma_prefill_down",
  *,
  dm_bf16: bool = True,
) -> str:
  return _tq2_moe_wmma_prefill_src(is_gu=False, dm_bf16=dm_bf16, name=name)


def moe_prefill_combine_src(
  T: int,
  *,
  add_shexp: bool = True,
  dm_bf16: bool = True,
  top_k: int = TOP_K,
  name: str = "moe_prefill_combine",
) -> str:
  """Zero-atomic coalesced gather-combine of local-rank prefill MoE down projections + optional shared expert.

  Uses 128-thread workgroups caching tok_ent_idx[0..9], top_w[0..9], and sh_logit in LDS once per WG:
    - T >= 128: (1, T) WGs x 128t (5 chunks/thread = 2560 cols, 10x fewer WGs & metadata loads)
    - T < 128:  (5, T) WGs x 128t (1 chunk/thread, high CU spread on small prefill)
  """
  N_CHUNKS = 1 if T < 128 else 5
  dm_ty = "const u16* __restrict__ dm" if dm_bf16 else "const float* __restrict__ dm"
  extra_sig = ", const float* __restrict__ shexp_out, const float* __restrict__ sh_logit" if add_shexp else ""
  sh_lds = "\n  __attribute__((shared)) float s_shg;" if add_shexp else ""
  sh_init = "\n  if (t_id == 0u) s_shg = fast_sigmoid(sh_logit[tok]);" if add_shexp else ""
  if dm_bf16:
    acc_chunk = """
      const u16* dp = dm + (u64)(u32)ent * {N_EMBD}ull + col0;
      #pragma unroll
      for (u32 c = 0u; c < {N_CHUNKS}u; ++c) {{
        const u32x2 v2 = ld_u32x2((const u8*)(dp + c * 512u));
        s[c][0] += wk * bf16_to_f32(v2.x);
        s[c][1] += wk * bf16_to_f32(v2.x >> 16);
        s[c][2] += wk * bf16_to_f32(v2.y);
        s[c][3] += wk * bf16_to_f32(v2.y >> 16);
      }}""".format(N_EMBD=N_EMBD, N_CHUNKS=N_CHUNKS)
  else:
    acc_chunk = """
      const float* dp = dm + (u64)(u32)ent * {N_EMBD}ull + col0;
      #pragma unroll
      for (u32 c = 0u; c < {N_CHUNKS}u; ++c) {{
        s[c] += wk * ld_f32x4(dp + c * 512u);
      }}""".format(N_EMBD=N_EMBD, N_CHUNKS=N_CHUNKS)
  sh_add = (
    f"\n  const float shg = s_shg;"
    f"\n  const float* sp = shexp_out + (u64)tok * {N_EMBD}ull + col0;"
    f"\n  #pragma unroll"
    f"\n  for (u32 c = 0u; c < {N_CHUNKS}u; ++c) s[c] += shg * ld_f32x4(sp + c * 512u);"
  ) if add_shexp else ""
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 128)(
    float* __restrict__ out,
    {dm_ty},
    const i32* __restrict__ tok_ent_idx,
    const float* __restrict__ top_w{extra_sig}) {{
  __attribute__((shared)) i32 s_ent[{top_k}];
  __attribute__((shared)) float s_w[{top_k}];{sh_lds}
  const u32 t_id = tid();
  const u32 tok = wg_id_y();
  const u32 col0 = (wg_id() * 128u + t_id) * 4u;
  if (tok >= {T}u || col0 >= {N_EMBD}u) return;

  if (t_id < {top_k}u) {{
    s_ent[t_id] = tok_ent_idx[(u64)tok * {top_k}ull + t_id];
    s_w[t_id] = top_w[(u64)tok * {top_k}ull + t_id];
  }}{sh_init}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

  f32x4 s[{N_CHUNKS}];
  #pragma unroll
  for (u32 c = 0u; c < {N_CHUNKS}u; ++c) s[c] = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};

  #pragma unroll
  for (u32 k = 0u; k < {top_k}u; ++k) {{
    const i32 ent = s_ent[k];
    if (ent >= 0) {{
      const float wk = s_w[k];{acc_chunk}
    }}
  }}{sh_add}
  float* op = out + (u64)tok * {N_EMBD}ull + col0;
  #pragma unroll
  for (u32 c = 0u; c < {N_CHUNKS}u; ++c) {{
    st_f32x4(op + c * 512u, s[c]);
  }}
}}
"""


# -----------------------------------------------------------------------------
# 5. TinyGrad Python Wrapper Functions
# -----------------------------------------------------------------------------

def router_topk_group(
  x: Tensor,
  w_router: Tensor,
  T: int,
  *,
  e_start: int = 0,
  n_local_experts: int = N_EXPERT_LOCAL,
  w_sh_gate: Optional[Tensor] = None,
  top_k: int = TOP_K,
  k_train: int = TOP_K,
  norm_calibration: str = "none",
) -> Dict[str, Tensor]:
  """Compute F32 router logits, exact softmax top-10, and EP=2 local-rank grouping."""
  dev, arch = x.device, get_device_arch(x.device)
  has_sh = w_sh_gate is not None
  if T <= 4:
    n_wg_log = 256 + (1 if has_sh else 0)
    wg_log = 128
  elif T <= 16:
    n_wg_log = 128 + (1 if has_sh else 0)
    wg_log = 128
  elif T >= 512:
    n_wg_log = ((T + 63) // 64) * 8 + ((T + 7) // 8 if has_sh else 0)
    wg_log = 256
  else:
    t_blk = 16 if T <= 128 else 32
    n_wg_log = ((T + t_blk - 1) // t_blk) * 16 + ((T + 7) // 8 if has_sh else 0)
    wg_log = 256
  name_log = f"router_logits_t{T}" + ("_sh" if has_sh else "")
  src_log = router_logits_src(T, has_sh_gate=has_sh, name=name_log)
  logits = Tensor.empty(T * N_EXPERT, dtype=dtypes.float32, device=dev)
  est_log = Estimates(ops=2 * T * N_EXPERT * N_EMBD, mem=N_EXPERT * N_EMBD * 4 + T * N_EMBD * 4)
  sh_logit: Optional[Tensor] = None
  if has_sh:
    sh_buf = Tensor.empty(T, dtype=dtypes.float32, device=dev)
    outs = logits.custom_kernel(
      sh_buf, w_sh_gate.reshape(-1), x.reshape(-1), w_router.reshape(-1),
      fxn=make_program_fxn(name_log, src_log, n_wg_log, wg_log, est_log, arch),
    )
    logits_t, sh_logit = outs[0], outs[1]
  else:
    logits_t = logits.custom_kernel(
      x.reshape(-1), w_router.reshape(-1),
      fxn=make_program_fxn(name_log, src_log, n_wg_log, wg_log, est_log, arch),
    )[0]

  out: Dict[str, Tensor] = {}
  if sh_logit is not None:
    out["sh_logit"] = sh_logit.reshape(T)

  k_sfx = (f"_k{top_k}" if top_k != TOP_K else "")
  ta_sfx = (f"_ta{k_train}" if (norm_calibration == "token_alpha" and top_k != k_train) else "")
  if T <= 16:
    name_fused = f"router_topk_group_dec_t{T}_e{e_start}{k_sfx}{ta_sfx}"
    src_fused = router_topk_group_decode_fused_src(
      T, e_start=e_start, n_local_experts=n_local_experts,
      top_k=top_k, k_train=k_train, norm_calibration=norm_calibration, name=name_fused,
    )
    top_idx = Tensor.empty(T * top_k, dtype=dtypes.int32, device=dev)
    top_w = Tensor.empty(T * top_k, dtype=dtypes.float32, device=dev)
    grp_exp = Tensor.empty(n_local_experts, dtype=dtypes.int32, device=dev)
    grp_start = Tensor.empty(n_local_experts + 1, dtype=dtypes.int32, device=dev)
    n_groups = Tensor.empty(1, dtype=dtypes.int32, device=dev)
    ent_tok = Tensor.empty(T * top_k, dtype=dtypes.int32, device=dev)
    ent_slot = Tensor.empty(T * top_k, dtype=dtypes.int32, device=dev)
    ent_weight = Tensor.empty(T * top_k, dtype=dtypes.float32, device=dev)
    f_outs = top_idx.custom_kernel(
      top_w, grp_exp, grp_start, n_groups, ent_tok, ent_slot, ent_weight, logits_t,
      fxn=make_program_fxn(name_fused, src_fused, 1, 256, Estimates(ops=T * N_EXPERT * 16, mem=T * N_EXPERT * 4), arch),
    )
    out.update({
      "top_idx": f_outs[0].reshape(T, top_k),
      "top_w": f_outs[1].reshape(T, top_k),
      "grp_exp": f_outs[2],
      "grp_start": f_outs[3],
      "n_groups": f_outs[4],
      "ent_tok": f_outs[5],
      "ent_slot": f_outs[6],
      "ent_weight": f_outs[7],
    })
  else:
    name_tk = f"router_topk_t{T}{k_sfx}{ta_sfx}"
    src_tk = router_topk_src(T, top_k=top_k, k_train=k_train, norm_calibration=norm_calibration, name=name_tk)
    top_idx = Tensor.empty(T * top_k, dtype=dtypes.int32, device=dev)
    top_w = Tensor.empty(T * top_k, dtype=dtypes.float32, device=dev)
    tk_outs = top_idx.custom_kernel(
      top_w, logits_t,
      fxn=make_program_fxn(name_tk, src_tk, (T + 7) // 8, 256, Estimates(ops=T * N_EXPERT * 16, mem=T * N_EXPERT * 4), arch),
    )
    top_idx_t, top_w_t = tk_outs[0], tk_outs[1]
    out["top_idx"] = top_idx_t.reshape(T, top_k)
    out["top_w"] = top_w_t.reshape(T, top_k)

    tile_rows = 64
    max_tiles = (T * top_k) // tile_rows + n_local_experts + 1
    tiles = Tensor.empty(max_tiles * 4, dtype=dtypes.int32, device=dev)
    meta_out = Tensor.empty(4, dtype=dtypes.int32, device=dev)
    ent_tok = Tensor.empty(T * top_k, dtype=dtypes.int32, device=dev)
    ent_weight = Tensor.empty(T * top_k, dtype=dtypes.float32, device=dev)
    tok_ent_idx = Tensor.empty(T * top_k, dtype=dtypes.int32, device=dev)
    if T >= 128:
      n_hist = min(32, max(4, 1 << ((T * top_k + 639) // 640 - 1).bit_length())) if T < 1024 else (16 if T == 1024 else 32)
      block_cnt = Tensor.empty(n_hist * 256, dtype=dtypes.uint32, device=dev)
      block_off = Tensor.empty(n_hist * 256, dtype=dtypes.uint32, device=dev)
      name_hist = f"moe_prefill_hist_t{T}_e{e_start}{k_sfx}"
      src_hist = moe_prefill_hist_src(T, e_start=e_start, n_local_experts=n_local_experts, n_hist=n_hist, top_k=top_k, name=name_hist)
      block_cnt_t = block_cnt.custom_kernel(
        top_idx_t, fxn=make_program_fxn(name_hist, src_hist, n_hist, 256, Estimates(ops=T * top_k * 4, mem=T * top_k * 4), arch),
      )[0]
      name_scan = f"moe_prefill_scan_e{e_start}_h{n_hist}" if n_hist != (16 if T == 1024 else 32) else f"moe_prefill_scan_e{e_start}"
      src_scan = moe_prefill_scan_sort_tiles_src(n_local_experts=n_local_experts, tile_rows=tile_rows, n_hist=n_hist, name=name_scan)
      s_outs = tiles.custom_kernel(
        meta_out, block_off, block_cnt_t,
        fxn=make_program_fxn(name_scan, src_scan, 1, 256, Estimates(ops=4096, mem=n_hist * 256 * 8), arch),
      )
      tiles_t, meta_out_t, block_off_t = s_outs[0], s_outs[1], s_outs[2]
      name_scat = f"moe_prefill_scatter_t{T}_e{e_start}{k_sfx}"
      src_scat = moe_prefill_scatter_src(T, e_start=e_start, n_local_experts=n_local_experts, n_hist=n_hist, top_k=top_k, name=name_scat)
      sc_outs = ent_tok.custom_kernel(
        ent_weight, tok_ent_idx, block_off_t, top_idx_t, top_w_t,
        fxn=make_program_fxn(name_scat, src_scat, n_hist, 256, Estimates(ops=T * top_k * 4, mem=T * top_k * 20), arch),
      )
      out.update({
        "tiles": tiles_t.reshape(max_tiles, 4), "meta_out": meta_out_t,
        "ent_tok": sc_outs[0], "ent_weight": sc_outs[1], "tok_ent_idx": sc_outs[2].reshape(T, top_k),
      })
    else:
      name_grp = f"moe_prefill_group_t{T}_e{e_start}{k_sfx}"
      src_grp = moe_prefill_group_tiles_src(T, e_start=e_start, n_local_experts=n_local_experts, tile_rows=tile_rows, top_k=top_k, name=name_grp)
      g = tiles.custom_kernel(
        meta_out, ent_tok, ent_weight, tok_ent_idx, top_idx_t, top_w_t,
        fxn=make_program_fxn(name_grp, src_grp, 1, 256, Estimates(ops=T * top_k * 8, mem=T * top_k * 20), arch),
      )
      out.update({
        "tiles": g[0].reshape(max_tiles, 4), "meta_out": g[1],
        "ent_tok": g[2], "ent_weight": g[3], "tok_ent_idx": g[4].reshape(T, top_k),
      })
  return out


def hadamard128_q8_1(x: Tensor, T: int, width: int = N_EMBD, signs: Optional[Tensor] = None) -> Tensor:
  """0-LDS Wave32 FWHT-128 + GGUF block_q8_1 quant -> uint8 [T, (width // 32) * 36]."""
  dev, arch = x.device, get_device_arch(x.device)
  n_wg = T * (width >> 7)
  has_s = signs is not None
  name = f"hadamard128_q8_1_t{T}_w{width}" + ("_s" if has_s else "")
  src = hadamard128_q8_1_src(T, width, has_signs=has_s, name=name)
  out = Tensor.empty(T * (width // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
  args = [x.reshape(-1)] + ([signs.reshape(-1)] if has_s else [])
  est = Estimates(ops=T * width * 10, mem=T * width * 5)
  return out.custom_kernel(*args, fxn=make_program_fxn(name, src, n_wg, 32, est, arch))[0].reshape(T, (width // 32) * Q8_1_BLOCK_BYTES)


def tq2_moe_decode(
  x: Tensor,
  w_experts: Tensor,
  route: Dict[str, Tensor],
  T: int,
  *,
  gu_signs: Optional[Tensor] = None,
  d_signs: Optional[Tensor] = None,
  shexp_out: Optional[Tensor] = None,
  sh_logit: Optional[Tensor] = None,
  mbox_vas: Optional[Tensor] = None,
  tag_buf: Optional[Tensor] = None,
  call_id: int = 1,
) -> Tensor:
  """Full RDNA3 TQ2_T grouped decode MoE (T=1..16): FWHT-128 -> Fused GU+SwiGLU+FWHT-128+Q8_1 -> Down+Combine(+GTT)."""
  dev, arch = x.device, get_device_arch(x.device)
  xq = hadamard128_q8_1(x, T, N_EMBD, signs=gu_signs)

  top_k = int(route["top_idx"].shape[1])
  max_entries = T * top_k
  gy = min(128, max_entries)
  has_ds = d_signs is not None
  if T <= 2:
    # For T <= 2 (<= 20 entries), grid_x=20 saturates all 96 CUs (100+ active WGs vs 25 at grid_x=5).
    name_gu = f"tq2_moe_gu_decode_nc4_gy{gy}"
    src_gu = tq2_moe_gu_decode_src(max_nc=4, grid_y=gy, name=name_gu)
    h_buf = Tensor.empty(max_entries * N_FF, dtype=dtypes.float32, device=dev)
    h_t = h_buf.custom_kernel(
      w_experts.reshape(-1), route["grp_exp"], route["grp_start"], route["n_groups"], route["ent_tok"], xq.reshape(-1),
      fxn=make_program_fxn(name_gu, src_gu, (N_FF // 32, gy), 256, Estimates(ops=4 * max_entries * N_EMBD * N_FF, mem=max_entries * 870400), arch),
    )[0]
    name_h2 = f"hadamard128_entries_q8_1_e{max_entries}" + ("_s" if has_ds else "")
    src_h2 = hadamard128_entries_q8_1_src(max_entries, has_signs=has_ds, name=name_h2)
    hq_buf = Tensor.empty(max_entries * (N_FF // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    h2_args: List[Tensor] = [h_t, route["grp_start"], route["n_groups"]]
    if has_ds:
      h2_args.append(d_signs.reshape(-1))
    grid_h2 = (max_entries * (N_FF >> 7) + 1) // 2
    hq_t = hq_buf.custom_kernel(*h2_args, fxn=make_program_fxn(name_h2, src_h2, grid_h2, 64, Estimates(ops=max_entries * N_FF * 10, mem=max_entries * N_FF * 5), arch))[0]
  else:
    name_gu = f"tq2_moe_gu_hq_decode_nc4_gy{gy}" + ("_s" if has_ds else "")
    src_gu = tq2_moe_gu_hq_decode_src(max_nc=4, has_signs=has_ds, grid_y=gy, name=name_gu)
    hq_buf = Tensor.empty(max_entries * (N_FF // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    gu_args: List[Tensor] = [
      w_experts.reshape(-1), route["grp_exp"], route["grp_start"], route["n_groups"], route["ent_tok"], xq.reshape(-1),
    ]
    if has_ds:
      gu_args.append(d_signs.reshape(-1))
    hq_t = hq_buf.custom_kernel(
      *gu_args,
      fxn=make_program_fxn(name_gu, src_gu, (5, gy), 256, Estimates(ops=4 * max_entries * N_EMBD * N_FF, mem=max_entries * 870400), arch),
    )[0]

  add_sh = (shexp_out is not None) and (sh_logit is not None)
  write_mbox = mbox_vas is not None
  if write_mbox and tag_buf is None:
    raise ValueError("tag_buf is required when mbox_vas is provided")
  name_dn = f"tq2_moe_down_combine_t{T}" + ("_sh" if add_sh else "") + (f"_gtt{call_id}" if write_mbox else "")
  src_dn = tq2_moe_down_combine_src(T, max_nc=4, add_shexp=add_sh, write_gtt_mbox=write_mbox, call_id=call_id, name=name_dn)
  out_buf = Tensor.empty(T * N_EMBD, dtype=dtypes.float32, device=dev)
  dn_args: List[Tensor] = [
    w_experts.reshape(-1), route["grp_exp"], route["grp_start"], route["n_groups"],
    route["ent_tok"], route["ent_weight"], hq_t,
  ]
  if add_sh:
    dn_args.extend([shexp_out.reshape(-1), sh_logit.reshape(-1)])
  if write_mbox:
    dn_args.extend([mbox_vas.reshape(-1), tag_buf.reshape(-1)])
  grid_dn = 80 if write_mbox else 320
  wg_dn = 256 if write_mbox else 64
  est_dn = Estimates(ops=2 * max_entries * N_FF * N_EMBD, mem=max_entries * 435200 + T * N_EMBD * 4)
  return out_buf.custom_kernel(*dn_args, fxn=make_program_fxn(name_dn, src_dn, grid_dn, wg_dn, est_dn, arch))[0].reshape(T, N_EMBD)


def shexp_decode(
  xq_q8_1: Tensor,
  w_gate_q8: Tensor,
  w_up_q8: Tensor,
  w_down_q8: Tensor,
  T: int,
  *,
  n_ff_local: int = N_FF,
  sh_logit: Optional[Tensor] = None,
) -> Tensor:
  """Shared expert fused SwiGLU (Q8_0 gate/up -> f32 -> LDS Q8_1 -> Q8_0 down with optional sigmoid(sh_logit))."""
  dev, arch = xq_q8_1.device, get_device_arch(xq_q8_1.device)
  name_gu = f"shexp_gu_f32_t{T}_ff{n_ff_local}"
  src_gu = shexp_gu_f32_src(T, n_ff_local, name=name_gu)
  h_f32 = Tensor.empty(T * n_ff_local, dtype=dtypes.float32, device=dev)
  h_t = h_f32.custom_kernel(
    w_gate_q8.reshape(-1), w_up_q8.reshape(-1), xq_q8_1.reshape(-1),
    fxn=make_program_fxn(name_gu, src_gu, n_ff_local // 2, 256, Estimates(ops=4 * T * n_ff_local * N_EMBD, mem=2 * n_ff_local * 80 * 34), arch),
  )[0]
  apply_g = sh_logit is not None
  name_dn = f"shexp_down_f32_t{T}_ff{n_ff_local}" + ("_g" if apply_g else "")
  src_dn = shexp_down_f32_src(T, n_ff_local, apply_gate=apply_g, name=name_dn)
  out = Tensor.empty(T * N_EMBD, dtype=dtypes.float32, device=dev)
  dn_args = [w_down_q8.reshape(-1), h_t] + ([sh_logit.reshape(-1)] if apply_g else [])
  return out.custom_kernel(
    *dn_args,
    fxn=make_program_fxn(name_dn, src_dn, N_EMBD // 8, 256, Estimates(ops=2 * T * N_EMBD * n_ff_local, mem=N_EMBD * (n_ff_local // 32) * 34), arch),
  )[0].reshape(T, N_EMBD)


def tq2_moe_prefill(
  x: Tensor,
  w_experts: Tensor,
  route: Dict[str, Tensor],
  T: int,
  *,
  gu_signs: Optional[Tensor] = None,
  d_signs: Optional[Tensor] = None,
  shexp_out: Optional[Tensor] = None,
  sh_logit: Optional[Tensor] = None,
  persistent_wgs: int = 192,
  dm_bf16: bool = True,
) -> Tensor:
  """Full RDNA3 TQ2_T FP16 WMMA Prefill MoE (T=64..4096): FWHT-128 -> WMMA GU -> FWHT-128 -> WMMA Down -> Combine."""
  dev, arch = x.device, get_device_arch(x.device)
  top_k = int(route["top_idx"].shape[1])
  max_entries = T * top_k

  has_gs = gu_signs is not None
  name_h1 = f"hadamard128_f32_to_f16_t{T}" + ("_s" if has_gs else "")
  src_h1 = hadamard128_f32_to_f16_src(T, N_EMBD, has_signs=has_gs, name=name_h1)
  x16 = Tensor.empty(T * N_EMBD, dtype=dtypes.float16, device=dev)
  h1_args = [x.reshape(-1)] + ([gu_signs.reshape(-1)] if has_gs else [])
  x16_t = x16.custom_kernel(*h1_args, fxn=make_program_fxn(name_h1, src_h1, (T * (N_EMBD >> 7) + 7) // 8, 256, Estimates(ops=T * N_EMBD * 10, mem=T * N_EMBD * 6), arch))[0]

  name_gu = "tq2_moe_wmma_prefill_gu"
  src_gu = tq2_moe_wmma_prefill_gu_src(name=name_gu)
  h16 = Tensor.empty(max_entries * N_FF, dtype=dtypes.float16, device=dev)
  n_wgs = 384 if persistent_wgs == 192 else persistent_wgs
  gu_outs = h16.custom_kernel(
    w_experts.reshape(-1), x16_t, route["tiles"].reshape(-1), route["meta_out"], route["ent_tok"],
    fxn=make_program_fxn(name_gu, src_gu, n_wgs, 256, Estimates(ops=4 * max_entries * N_EMBD * N_FF, mem=max_entries * N_EMBD * 2), arch),
  )
  h16_t, meta_after_gu = gu_outs[0], gu_outs[4]

  has_ds = d_signs is not None
  name_h2 = f"hadamard128_f16_inplace_e{max_entries}" + ("_s" if has_ds else "")
  src_h2 = hadamard128_f16_inplace_src(max_entries, N_FF, has_signs=has_ds, name=name_h2)
  h2_args = [meta_after_gu] + ([d_signs.reshape(-1)] if has_ds else [])
  grid_h2 = min(768, (max_entries * (N_FF >> 7) + 7) // 8)
  h16_rot = h16_t.custom_kernel(*h2_args, fxn=make_program_fxn(name_h2, src_h2, grid_h2, 256, Estimates(ops=max_entries * N_FF * 10, mem=max_entries * N_FF * 4), arch))[0]

  name_dn = "tq2_moe_wmma_prefill_down" + ("" if dm_bf16 else "_f32")
  src_dn = tq2_moe_wmma_prefill_down_src(name=name_dn, dm_bf16=dm_bf16)
  dm = Tensor.empty(max_entries * N_EMBD, dtype=(dtypes.uint16 if dm_bf16 else dtypes.float32), device=dev)
  dm_bytes = 2 if dm_bf16 else 4
  dm_t = dm.custom_kernel(
    w_experts.reshape(-1), h16_rot, route["tiles"].reshape(-1), meta_after_gu,
    fxn=make_program_fxn(name_dn, src_dn, n_wgs, 256, Estimates(ops=2 * max_entries * N_FF * N_EMBD, mem=max_entries * N_EMBD * dm_bytes), arch),
  )[0]

  add_sh = (shexp_out is not None) and (sh_logit is not None)
  k_sfx = f"_k{top_k}" if top_k != TOP_K else ""
  name_cb = f"moe_prefill_combine_t{T}{k_sfx}" + ("_sh" if add_sh else "") + ("" if dm_bf16 else "_f32")
  src_cb = moe_prefill_combine_src(T, add_shexp=add_sh, dm_bf16=dm_bf16, top_k=top_k, name=name_cb)
  out = Tensor.empty(T * N_EMBD, dtype=dtypes.float32, device=dev)
  cb_args = [dm_t, route["tok_ent_idx"].reshape(-1), route["top_w"].reshape(-1)]
  if add_sh:
    cb_args.extend([shexp_out.reshape(-1), sh_logit.reshape(-1)])
  cb_grid = (5 if T < 128 else 1, T)
  return out.custom_kernel(
    *cb_args,
    fxn=make_program_fxn(name_cb, src_cb, cb_grid, 128, Estimates(ops=T * N_EMBD * top_k * 2, mem=T * N_EMBD * (12 if dm_bf16 else 24)), arch),
  )[0].reshape(T, N_EMBD)


def get_tq2_moe_verification_kernels() -> Dict[str, str]:
  """Return representative (kernel_name -> HIP source) pairs for offline gfx1100 verification."""
  return {
    "router_logits_t8_sh": router_logits_src(8, has_sh_gate=True, name="router_logits_t8_sh"),
    "router_logits_t2048_sh": router_logits_src(2048, has_sh_gate=True, name="router_logits_t2048_sh"),
    "router_topk_t8": router_topk_src(8, name="router_topk_t8"),
    "router_topk_group_decode_t8": router_topk_group_decode_src(8, e_start=0, name="router_topk_group_decode_t8"),
    "router_topk_group_decode_fused_t8": router_topk_group_decode_fused_src(8, e_start=0, name="router_topk_group_decode_fused_t8"),
    "moe_prefill_group_tiles_t2048": moe_prefill_group_tiles_src(2048, e_start=256, name="moe_prefill_group_tiles_t2048"),
    "hadamard128_q8_1_t8": hadamard128_q8_1_src(8, N_EMBD, has_signs=True, name="hadamard128_q8_1_t8"),
    "tq2_moe_gu_decode_nc4": tq2_moe_gu_decode_src(max_nc=4, name="tq2_moe_gu_decode_nc4"),
    "tq2_moe_gu_hq_decode_nc4_s": tq2_moe_gu_hq_decode_src(max_nc=4, has_signs=True, name="tq2_moe_gu_hq_decode_nc4_s"),
    "hadamard128_entries_q8_1_e160": hadamard128_entries_q8_1_src(160, has_signs=True, name="hadamard128_entries_q8_1_e160"),
    "tq2_moe_down_combine_t1_sh_gtt": tq2_moe_down_combine_src(1, max_nc=4, add_shexp=True, write_gtt_mbox=True, name="tq2_moe_down_combine_t1_sh_gtt"),
    "tq2_moe_down_combine_t16_sh": tq2_moe_down_combine_src(16, max_nc=4, add_shexp=True, write_gtt_mbox=False, name="tq2_moe_down_combine_t16_sh"),
    "shexp_gate_up_swiglu_q8_t8": shexp_gate_up_swiglu_q8_src(8, 320, name="shexp_gate_up_swiglu_q8_t8"),
    "shexp_down_gated_t8": shexp_down_gated_src(8, 320, apply_gate=True, name="shexp_down_gated_t8"),
    "shexp_gu_f32_t8": shexp_gu_f32_src(8, 320, name="shexp_gu_f32_t8"),
    "shexp_down_f32_t8": shexp_down_f32_src(8, 320, apply_gate=True, name="shexp_down_f32_t8"),
    "hadamard128_f32_to_f16_t2048": hadamard128_f32_to_f16_src(2048, N_EMBD, has_signs=True, name="hadamard128_f32_to_f16_t2048"),
    "hadamard128_f16_inplace_e20480": hadamard128_f16_inplace_src(20480, N_FF, has_signs=True, name="hadamard128_f16_inplace_e20480"),
    "moe_prefill_hist_t2048": moe_prefill_hist_src(2048, e_start=0, n_hist=32, name="moe_prefill_hist_t2048"),
    "moe_prefill_scan_e0": moe_prefill_scan_sort_tiles_src(n_hist=32, name="moe_prefill_scan_e0"),
    "moe_prefill_scatter_t2048": moe_prefill_scatter_src(2048, e_start=0, n_hist=32, name="moe_prefill_scatter_t2048"),
    "tq2_moe_wmma_prefill_gu": tq2_moe_wmma_prefill_gu_src(name="tq2_moe_wmma_prefill_gu"),
    "tq2_moe_wmma_prefill_down": tq2_moe_wmma_prefill_down_src(name="tq2_moe_wmma_prefill_down"),
    "tq2_moe_wmma_prefill_down_f32": tq2_moe_wmma_prefill_down_src(name="tq2_moe_wmma_prefill_down_f32", dm_bf16=False),
    "moe_prefill_combine_t64_sh": moe_prefill_combine_src(64, add_shexp=True, name="moe_prefill_combine_t64_sh"),
    "moe_prefill_combine_t2048_sh": moe_prefill_combine_src(2048, add_shexp=True, name="moe_prefill_combine_t2048_sh"),
  }
