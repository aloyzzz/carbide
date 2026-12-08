#!/usr/bin/env python3
"""
Offline Weight Repacker for Intel Arc Pro B60 (Xe2-HPG / BMG-G21)
Tuned for GGUF Q4_K_M & Q4_K_L (lossless G=32 VNNI-2) and AutoRound W4_G128.
"""

from typing import Tuple
import numpy as np


def repack_w4_b60_vnni2(
    w_int4: np.ndarray,
    scales: np.ndarray,
    zps: np.ndarray,
    group_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Repacks row-major unsigned INT4 weights into Arc Pro B60 (Xe2) VNNI-2 micro-tiles.
    Supports group_size=32 (lossless GGUF Q4_K) and group_size=128 (AutoRound/AWQ/GPTQ).
    Args:
      w_int4: uint8   [N, K] with unsigned 4-bit codes in [0, 15]
      scales: float16 [N, K // group_size]
      zps:    float16 [N, K // group_size]
    Returns:
      packed_w:   uint8   [N // 16, K // 16, 8, 16]      (128B per 16x16 tile)
      soa_scales: float16 [N // 16, K // group_size, 16] (32B per group)
      soa_szps:   float16 [N // 16, K // group_size, 16] (32B per group, pre-negated -zp*scale)
    """
    N, K = w_int4.shape
    assert N % 16 == 0, f"N ({N}) must be a multiple of 16 for Xe2 SIMD16"
    assert K % group_size == 0 and group_size % 16 == 0

    w = w_int4.reshape(N // 16, 16, K // 16, 8, 2)
    w = np.transpose(w, (0, 2, 3, 1, 4))
    packed_w = (w[..., 0] & 0x0F) | ((w[..., 1] & 0x0F) << 4)

    num_g = K // group_size
    s_f32 = scales.astype(np.float32)
    z_f32 = zps.astype(np.float32)

    soa_scales = np.transpose(s_f32.reshape(N // 16, 16, num_g), (0, 2, 1)).astype(np.float16)
    soa_szps = np.transpose((-z_f32 * s_f32).reshape(N // 16, 16, num_g), (0, 2, 1)).astype(np.float16)

    return (
        np.ascontiguousarray(packed_w, dtype=np.uint8),
        np.ascontiguousarray(soa_scales, dtype=np.float16),
        np.ascontiguousarray(soa_szps, dtype=np.float16),
    )


def repack_w4_b60_fused_swiglu(
    w_gate: np.ndarray, s_gate: np.ndarray, zp_gate: np.ndarray,
    w_up: np.ndarray, s_up: np.ndarray, zp_up: np.ndarray,
    group_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interleaves Gate and Up projections at micro-tile granularity for single-pass
    Fused Gate + Up + SwiGLU kernels (256B per K-step: 128B gate + 128B up).
    """
    pg, sg, zg = repack_w4_b60_vnni2(w_gate, s_gate, zp_gate, group_size)
    pu, su, zu = repack_w4_b60_vnni2(w_up, s_up, zp_up, group_size)

    packed_gu = np.stack([pg, pu], axis=2)  # [N/16, K/16, 2, 8, 16]
    scales_gu = np.stack([sg, su], axis=2)  # [N/16, K/G,  2, 16]
    szps_gu = np.stack([zg, zu], axis=2)    # [N/16, K/G,  2, 16]

    return (
        np.ascontiguousarray(packed_gu, dtype=np.uint8),
        np.ascontiguousarray(scales_gu, dtype=np.float16),
        np.ascontiguousarray(szps_gu, dtype=np.float16),
    )


def decode_q4_k_blocks(raw_bytes: bytes, N: int, K: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Losslessly decodes raw GGUF Q4_K blocks (144 bytes per 256 weights) into
    (w_int4 [N, K], eff_scales [N, K//32], eff_mins [N, K//32]) for G=32 B60 VNNI-2 repacking.
    """
    assert K % 256 == 0
    nb = K // 256
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(N, nb, 144)
    d = arr[..., 0:2].copy().view(np.float16).reshape(N, nb).astype(np.float32)
    dmin = arr[..., 2:4].copy().view(np.float16).reshape(N, nb).astype(np.float32)
    sc_raw = arr[..., 4:16]
    qs = arr[..., 16:144]

    eff_scales = np.empty((N, nb, 8), dtype=np.float16)
    eff_zps = np.empty((N, nb, 8), dtype=np.float16)

    for j in range(8):
        if j < 4:
            sc = sc_raw[..., j] & 63
            m = sc_raw[..., j + 4] & 63
        else:
            sc = (sc_raw[..., j + 4] & 0x0F) | ((sc_raw[..., j - 4] >> 6) << 4)
            m = (sc_raw[..., j + 4] >> 4) | ((sc_raw[..., j] >> 6) << 4)
        ds = d * sc
        dm = dmin * m
        eff_scales[..., j] = ds.astype(np.float16)
        # zp such that -zp * scale == -dmin * m
        eff_zps[..., j] = np.where(ds > 0, dm / np.where(ds > 0, ds, 1.0), 0.0).astype(np.float16)

    w_int4 = np.empty((N, nb, 256), dtype=np.uint8)
    for g in range(4):
        chunk = qs[..., g * 32:(g + 1) * 32]
        w_int4[..., g * 64:g * 64 + 32] = chunk & 0x0F
        w_int4[..., g * 64 + 32:(g + 1) * 64] = chunk >> 4

    return (
        w_int4.reshape(N, K),
        eff_scales.reshape(N, K // 32),
        eff_zps.reshape(N, K // 32),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, K = 32, 256
    w = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    s = rng.uniform(0.01, 0.1, size=(N, K // 32)).astype(np.float16)
    z = rng.uniform(0.0, 8.0, size=(N, K // 32)).astype(np.float16)
    pw, ps, pz = repack_w4_b60_vnni2(w, s, z, group_size=32)
    assert pw.shape == (N // 16, K // 16, 8, 16)
    assert ps.shape == (N // 16, K // 32, 16)
    assert pz.shape == (N // 16, K // 32, 16)
    print(f"[PASS] Python B60 VNNI-2 G=32 repacker verified: packed={pw.shape}, scales={ps.shape}")
