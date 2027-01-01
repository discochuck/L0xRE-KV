# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Unit, exact score parity, causal tail, and clustered-vs-contiguous recall tests for MappedAttention NVFP4 QSA."""

from __future__ import annotations

import pytest
import torch

from l0xre_kv import _C


@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("dq", [1, 4, 8])
@pytest.mark.parametrize("vp_size,window_vpages", [(16, 4), (32, 2)])
def test_mapped_vpages_exact_score_parity_and_full_coverage(
    num_heads: int, dq: int, vp_size: int, window_vpages: int
) -> None:
    """When top_m_vpages covers all built virtual pages, every visible column [0, vis) must be
    emitted exactly once with exact NVFP4 QSA score parity vs qsa_idx_nvfp4_score_decode."""
    torch.manual_seed(700 + num_heads * 100 + dq * 10 + vp_size)
    dev = torch.device("cuda")
    num_reqs = 3
    page_size = 64
    max_pages = 8
    num_blocks = 32
    cols = max_pages * page_size  # 512

    # Test overlaid non-contiguous k_cache stride as well
    slab = torch.zeros((num_blocks, 2, page_size, 1, 72), dtype=torch.uint8, device=dev)
    k_cache = slab[:, 1]

    all_keys = torch.randn((num_blocks * page_size, 1, 128), dtype=torch.bfloat16, device=dev)
    all_keys = all_keys / (all_keys.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)
    _C.qsa_idx_nvfp4_write(all_keys, torch.arange(num_blocks * page_size, dtype=torch.int64, device=dev), k_cache)

    pt = torch.randint(0, num_blocks, (num_reqs, max_pages), dtype=torch.int32, device=dev)
    q = torch.randn((num_reqs * dq, num_heads, 128), dtype=torch.bfloat16, device=dev)
    q = q / (q.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)

    # Include partial windows (non-multiples of vp_size * window_vpages) to exercise causal tail!
    num_cols_req = torch.tensor([cols, cols - 27, 293], dtype=torch.int32, device=dev)
    vis_vals = []
    for r in range(num_reqs):
        base = int(num_cols_req[r].item()) - dq - 11
        for i in range(dq):
            vis_vals.append(max(1, min(cols, base + i)))
    visible_blocks = torch.tensor(vis_vals, dtype=torch.int32, device=dev)

    max_vpages = cols // vp_size
    vp_k = torch.zeros((num_reqs, max_vpages, 1, 72), dtype=torch.uint8, device=dev)
    vp_members = torch.full((num_reqs, max_vpages, vp_size), -1, dtype=torch.int32, device=dev)
    vp_counts = torch.zeros((num_reqs,), dtype=torch.int32, device=dev)

    _C.qsa_idx_nvfp4_build_vpages(
        k_cache, pt, num_cols_req, vp_k, vp_members, vp_counts,
        vp_size=vp_size, window_vpages=window_vpages, adj_bonus=0.15,
    )

    # Reference full decode scoring
    full_logits = torch.full((num_reqs * dq, cols), -999.0, dtype=torch.float32, device=dev)
    _C.qsa_idx_nvfp4_score_decode(q, k_cache, pt, visible_blocks, full_logits, dq)

    # Mapped decode scoring with top_m = max_vpages (full coverage)
    coarse_scores = torch.empty((num_reqs * dq, max_vpages), dtype=torch.float32, device=dev)
    sel_vpages = torch.empty((num_reqs * dq, max_vpages), dtype=torch.int32, device=dev)
    out_cols = torch.full((num_reqs * dq, cols), -1, dtype=torch.int32, device=dev)
    out_logits = torch.full((num_reqs * dq, cols), -999.0, dtype=torch.float32, device=dev)
    out_counts = torch.zeros((num_reqs * dq,), dtype=torch.int32, device=dev)

    _C.qsa_idx_nvfp4_score_mapped_decode(
        q, k_cache, pt, vp_k, vp_members, vp_counts, visible_blocks,
        coarse_scores, sel_vpages, out_cols, out_logits, out_counts,
        decode_query_len=dq, window_vpages=window_vpages,
    )
    torch.cuda.synchronize()

    for row in range(num_reqs * dq):
        v = int(visible_blocks[row].item())
        cnt = int(out_counts[row].item())
        assert cnt == v, f"row={row}: expected {v} unique visible cols, got {cnt}"
        emitted_cols = out_cols[row, :cnt]
        assert emitted_cols.min().item() == 0 and emitted_cols.max().item() == v - 1
        assert emitted_cols.unique().numel() == v, f"Duplicate column emitted in row={row}"
        # Every emitted logit must match full NVFP4 decode scoring identically (same MMA kernel!)
        ref_for_cols = full_logits[row, emitted_cols.long()]
        got_for_cols = out_logits[row, :cnt]
        max_diff = (got_for_cols - ref_for_cols).abs().max().item()
        assert max_diff < 1e-4, f"row={row}: fine score mismatch vs full decode: {max_diff}"
        if cnt < cols:
            assert (out_cols[row, cnt:] == -1).all()


def test_mapped_vpages_scattered_cluster_recall_beats_contiguous_superpages() -> None:
    """When coherent target keys are scattered across a causal window among unrelated background keys,
    MappedAttention virtual-page grouping concentrates them into coherent virtual pages and achieves
    higher recall than naive contiguous super-pages of identical compression ratio."""
    torch.manual_seed(2026)
    dev = torch.device("cuda")
    page_size = 64
    max_pages = 64  # 4096 compressed columns
    cols = max_pages * page_size
    vp_size = 16
    window_vpages = 4  # 64-col span windows
    max_vpages = cols // vp_size  # 256 virtual pages

    k_cache = torch.zeros((max_pages, page_size, 1, 72), dtype=torch.uint8, device=dev)
    q = torch.randn((1, 8, 128), dtype=torch.bfloat16, device=dev)
    q = q / (q.float().pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6).to(torch.bfloat16)
    target_dir = q[0].float().mean(dim=0)
    target_dir = target_dir / (target_dir.norm() + 1e-6)

    # Background keys: orthogonal random noise across 8 distinct topics
    keys = torch.randn((cols, 1, 128), dtype=torch.float32, device=dev) * 0.6
    # Plant 8 scattered coherent needle clusters (12 keys spread across each 64-col window,
    # non-contiguous so contiguous 16-col chunks dilute each needle by 4x!)
    planted_cols: list[int] = []
    for w_idx in (3, 11, 19, 27, 35, 43, 51, 59):
        w_base = w_idx * 64
        for offset in (1, 5, 9, 17, 21, 25, 33, 37, 41, 49, 53, 57):
            c = w_base + offset
            keys[c, 0] = 0.25 * keys[c, 0] + 2.2 * target_dir
            planted_cols.append(c)
    keys = keys / (keys.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
    keys_bf16 = keys.to(torch.bfloat16)

    _C.qsa_idx_nvfp4_write(keys_bf16, torch.arange(cols, dtype=torch.int64, device=dev), k_cache)
    pt = torch.arange(max_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    vis = torch.tensor([cols], dtype=torch.int32, device=dev)

    # Build MappedAttention virtual pages (window_vpages=4) vs naive contiguous super-pages (window_vpages=1)
    def run_budget(wv: int, top_m: int) -> set[int]:
        vp_k = torch.zeros((1, max_vpages, 1, 72), dtype=torch.uint8, device=dev)
        vp_m = torch.empty((1, max_vpages, vp_size), dtype=torch.int32, device=dev)
        vp_c = torch.zeros((1,), dtype=torch.int32, device=dev)
        _C.qsa_idx_nvfp4_build_vpages(
            k_cache, pt, vis, vp_k, vp_m, vp_c,
            vp_size=vp_size, window_vpages=wv, adj_bonus=0.05 if wv > 1 else 0.0,
        )
        max_out = top_m * vp_size + vp_size * wv
        cs = torch.empty((1, max_vpages), dtype=torch.float32, device=dev)
        sv = torch.empty((1, top_m), dtype=torch.int32, device=dev)
        oc = torch.full((1, max_out), -1, dtype=torch.int32, device=dev)
        ol = torch.empty((1, max_out), dtype=torch.float32, device=dev)
        on = torch.zeros((1,), dtype=torch.int32, device=dev)
        _C.qsa_idx_nvfp4_score_mapped_decode(
            q, k_cache, pt, vp_k, vp_m, vp_c, vis, cs, sv, oc, ol, on,
            decode_query_len=1, window_vpages=wv,
        )
        torch.cuda.synchronize()
        cnt = int(on[0].item())
        return set(oc[0, :cnt].tolist())

    # Tight budget: only 12 virtual pages = 192 / 4096 columns (4.7% of keys!)
    mapped_set = run_budget(window_vpages, top_m=12)
    contig_set = run_budget(1, top_m=12)

    planted_set = set(planted_cols)
    mapped_recall = len(mapped_set & planted_set) / len(planted_set)
    contig_recall = len(contig_set & planted_set) / len(planted_set)

    assert mapped_recall >= 0.95, f"MappedAttention recall too low: {mapped_recall:.3f}"
    assert mapped_recall > contig_recall + 0.15, (
        f"Expected MappedAttention ({mapped_recall:.3f}) to beat contiguous super-pages ({contig_recall:.3f})"
    )
