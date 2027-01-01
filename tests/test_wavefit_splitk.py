# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Unit and CUDA parity tests for WaveFit (arXiv:2612.48034) wave-aware Split-K selection."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

from l0xre_kv import L0xRELayerPool, L0xREPoolConfig, select_wavefit_splits


def test_wavefit_selector_scales_with_gpu_wave_capacity() -> None:
    # Low-SM GPU (e.g. RTX 3060: 28 SMs * 4 CTAs/SM = 112 wave cap) vs high-SM GPU (RTX 5090: 170 * 4 = 680)
    s_3060 = select_wavefit_splits(
        base_ctas=8, work_units=256, min_work_per_split=4, max_splits=64, wave_capacity_ctas=112
    )
    s_4090 = select_wavefit_splits(
        base_ctas=8, work_units=256, min_work_per_split=4, max_splits=64, wave_capacity_ctas=512
    )
    s_5090 = select_wavefit_splits(
        base_ctas=8, work_units=256, min_work_per_split=4, max_splits=64, wave_capacity_ctas=680
    )
    # RTX 3060 should fit cleanly into 1 wave (14*8=112) rather than over-splitting into 32 splits
    assert s_3060 <= 16
    assert s_4090 > s_3060
    assert s_5090 >= s_4090
    assert 1 <= s_3060 <= 64 and 1 <= s_5090 <= 64


def test_wavefit_selector_avoids_tail_wave_cliff_and_respects_bounds() -> None:
    # Exactly fills 1 wave at s=14 (8*14=112) with ceil(140/14)=10 vs ceil(140/13)=11,
    # whereas s=15 spills 1 CTA into wave 2!
    s_exact = select_wavefit_splits(
        base_ctas=8, work_units=140, min_work_per_split=4, max_splits=64, wave_capacity_ctas=112
    )
    assert s_exact == 14, f"Expected exact 1-wave fit s=14, got {s_exact}"

    # When base_ctas already saturates a full wave, should not pointlessly split
    s_sat = select_wavefit_splits(
        base_ctas=112, work_units=128, min_work_per_split=4, max_splits=64, wave_capacity_ctas=112
    )
    assert s_sat == 1

    # Edge cases: non-positive / tiny work / max_splits=1
    assert select_wavefit_splits(0, 128, wave_capacity_ctas=112) == 1
    assert select_wavefit_splits(8, 0, wave_capacity_ctas=112) == 1
    assert select_wavefit_splits(8, 3, min_work_per_split=4, wave_capacity_ctas=112) == 1
    assert select_wavefit_splits(8, 256, max_splits=1, wave_capacity_ctas=112) == 1
    assert select_wavefit_splits(8, 256, wave_capacity_ctas=0) == 1

    # Power-of-two constraint (required by spec_qtiled_splitk_kernel)
    for wcap in (56, 112, 256, 512, 680):
        s_pow2 = select_wavefit_splits(
            base_ctas=6, work_units=256, min_work_per_split=4, max_splits=64,
            wave_capacity_ctas=wcap, require_pow2=True,
        )
        assert s_pow2 >= 1 and (s_pow2 & (s_pow2 - 1)) == 0, f"Non-pow2 split {s_pow2} for wcap={wcap}"


@pytest.mark.parametrize("kv_format", ["bf16", "fp8", "q4_0", "nvfp4_scaled"])
@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_wavefit_auto_splitk_matches_explicit_split1_sparse_attn(kv_format: str, batch_size: int) -> None:
    torch.manual_seed(404 + batch_size)
    dev = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 4, 16, 128
    pages_per_seq = 128
    total_pages = batch_size * pages_per_seq

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=total_pages + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format=kv_format,
        hot_blocks=min(256, total_pages),
        pin_blocks=8,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k = torch.randn(total_pages * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        v = torch.randn_like(k)
        slots = torch.arange(total_pages * block_size, dtype=torch.int64, device=dev)
        pool.kv_write_and_index(k, v, slots)

        bt = torch.arange(total_pages, dtype=torch.int32, device=dev).view(batch_size, pages_per_seq)
        q = torch.randn(batch_size, num_q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        q_seq = torch.arange(batch_size, dtype=torch.int32, device=dev)
        q_pos = torch.full((batch_size,), pages_per_seq * block_size - 1, dtype=torch.int32, device=dev)
        scale = 1.0 / math.sqrt(head_dim)

        out_auto = torch.empty_like(q)
        out_s1 = torch.empty_like(q)
        pool.paged_sparse_attention(
            q, bt, q_seq, q_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out_auto, split_k=0, enable_promotion=False, max_query_len=1,
        )
        pool.paged_sparse_attention(
            q, bt, q_seq, q_pos,
            selected_logical_pages=None, selected_counts=None,
            softmax_scale=scale, output=out_s1, split_k=1, enable_promotion=False, max_query_len=1,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_auto).all()
        cos = F.cosine_similarity(out_auto.float().flatten(), out_s1.float().flatten(), dim=0).item()
        max_abs = (out_auto.float() - out_s1.float()).abs().max().item()
        assert cos > 0.99995 and max_abs < 2e-2, f"WaveFit auto vs split_k=1 mismatch ({kv_format} B={batch_size}): cos={cos:.6f} max_abs={max_abs:.4f}"
    finally:
        pool.close()


@pytest.mark.parametrize("num_queries,compress_ratio", [(1, 1), (8, 4), (32, 4)])
def test_wavefit_auto_splitk_matches_explicit_token_sparse_attn(num_queries: int, compress_ratio: int) -> None:
    torch.manual_seed(505 + num_queries)
    dev = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 2, 16, 128
    seq_len = 4096
    pages_per_seq = seq_len // block_size
    num_reqs = max(1, num_queries // (4 if compress_ratio > 1 else 1))
    total_pages = num_reqs * pages_per_seq

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=total_pages + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="q4_0",
        hot_blocks=128,
        pin_blocks=8,
        hot_ways=4,
        enable_landmarks=False,
        host_headroom_bytes=256 << 20,
    ))
    try:
        k = torch.randn(total_pages * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        v = torch.randn_like(k)
        pool.kv_write_and_index(k, v, torch.arange(total_pages * block_size, dtype=torch.int64, device=dev))
        bt = torch.arange(total_pages, dtype=torch.int32, device=dev).view(num_reqs, pages_per_seq)

        q = torch.randn(num_queries, num_q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        # Group queries per request (request-aligned spec-decode layout) with unique selected IDs per row
        q_per_req = 4 if compress_ratio > 1 else 1
        tok_to_req = torch.arange(num_reqs, dtype=torch.int32, device=dev).repeat_interleave(q_per_req)[:num_queries]
        topk_w = 256 if compress_ratio > 1 else 512
        max_id = (seq_len // compress_ratio) if compress_ratio > 1 else seq_len
        sel_rows = [torch.randperm(max_id, dtype=torch.int32, device=dev)[:topk_w] for _ in range(num_queries)]
        sel_toks = torch.stack(sel_rows, dim=0).contiguous()
        valid_counts = torch.full((num_queries,), seq_len - 1 if compress_ratio > 1 else topk_w, dtype=torch.int32, device=dev)
        scale = 1.0 / math.sqrt(head_dim)

        out_auto = torch.empty_like(q)
        out_ref = torch.empty_like(q)
        pool.paged_token_sparse_attention(
            q, sel_toks, valid_counts=valid_counts, block_tables=bt, token_to_req=tok_to_req,
            softmax_scale=scale, output=out_auto, split_k=0, enable_promotion=False,
            compress_ratio=compress_ratio,
        )
        pool.paged_token_sparse_attention(
            q, sel_toks, valid_counts=valid_counts, block_tables=bt, token_to_req=tok_to_req,
            softmax_scale=scale, output=out_ref, split_k=2 if compress_ratio > 1 else 1,
            enable_promotion=False, compress_ratio=compress_ratio,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_auto).all()
        cos = F.cosine_similarity(out_auto.float().flatten(), out_ref.float().flatten(), dim=0).item()
        max_abs = (out_auto.float() - out_ref.float()).abs().max().item()
        assert cos > 0.9999 and max_abs < 2e-2, f"Token-sparse WaveFit mismatch: cos={cos:.6f} max_abs={max_abs:.4f}"
    finally:
        pool.close()
