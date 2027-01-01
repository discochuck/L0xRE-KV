# Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
"""Exactness, invalidation, append, spec-decode, and CUDA-graph tests for Rebase/Lease route reuse."""

from __future__ import annotations

import pytest
import torch

from l0xre_kv import (
    L0xRELayerPool,
    L0xREPoolConfig,
    L0xRERouteLeaseConfig,
)


def _extract_selected_sets(
    sel_pages: torch.Tensor, sel_counts: torch.Tensor
) -> list[list[set[int]]]:
    out: list[list[set[int]]] = []
    nq, nkv = sel_counts.shape
    for r in range(nq):
        row_sets: list[set[int]] = []
        for h in range(nkv):
            c = int(sel_counts[r, h].item())
            row_sets.append(set(sel_pages[r, h, :c].tolist()))
        out.append(row_sets)
    return out


def _assert_exact_route_match(
    pool: L0xRELayerPool,
    lease,
    query: torch.Tensor,
    block_tables: torch.Tensor,
    q_seq: torch.Tensor,
    q_pos: torch.Tensor,
    *,
    sink_pages: int,
    window_pages: int,
    top_k_pages: int,
    dense_threshold_pages: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    nq = query.shape[0]
    nkv = pool.cfg.num_kv_heads
    max_sel = sink_pages + window_pages + top_k_pages
    dev = query.device

    ref_pages = torch.full((nq, nkv, max_sel), -1, dtype=torch.int32, device=dev)
    ref_counts = torch.zeros((nq, nkv), dtype=torch.int32, device=dev)
    pool.select_pages_universal(
        query,
        block_tables,
        q_seq,
        q_pos,
        sink_pages=sink_pages,
        window_pages=window_pages,
        top_k_pages=top_k_pages,
        dense_threshold_pages=dense_threshold_pages,
        selected_logical_pages=ref_pages,
        selected_counts=ref_counts,
    )

    got_pages = torch.full((nq, nkv, max_sel), -1, dtype=torch.int32, device=dev)
    got_counts = torch.zeros((nq, nkv), dtype=torch.int32, device=dev)
    pool.select_pages_leased(
        lease,
        query,
        block_tables,
        q_seq,
        q_pos,
        sink_pages=sink_pages,
        window_pages=window_pages,
        top_k_pages=top_k_pages,
        dense_threshold_pages=dense_threshold_pages,
        selected_logical_pages=got_pages,
        selected_counts=got_counts,
    )
    torch.cuda.synchronize()

    assert torch.equal(got_counts, ref_counts)
    ref_sets = _extract_selected_sets(ref_pages, ref_counts)
    got_sets = _extract_selected_sets(got_pages, got_counts)
    for r in range(nq):
        for h in range(nkv):
            assert got_sets[r][h] == ref_sets[r][h], (
                f"Route mismatch at row={r}, h_kv={h}: "
                f"extra={got_sets[r][h] - ref_sets[r][h]}, "
                f"missing={ref_sets[r][h] - got_sets[r][h]}"
            )
    return got_pages, got_counts


@pytest.mark.parametrize("head_dim,num_q_heads,num_kv_heads", [
    (64, 8, 2),
    (128, 28, 4),   # non-power-of-two GQA=7
    (256, 16, 2),
])
def test_route_lease_exact_parity_slow_and_abrupt_drift(
    head_dim: int, num_q_heads: int, num_kv_heads: int
) -> None:
    torch.manual_seed(101 + head_dim)
    dev = torch.device("cuda:0")
    block_size = 16
    num_seqs = 3
    pages_per_seq = 256
    total_pages = num_seqs * pages_per_seq

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=total_pages + 32,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="q4_0",
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    ))
    lease = pool.create_route_lease(L0xRERouteLeaseConfig(
        max_seqs=num_seqs,
        max_q_heads=num_q_heads,
        max_top_k_pages=32,
        slack_pages=32,
        max_new_pages=16,
    ))
    try:
        # Build keys with clear topical structure + varied page norms so multi-bucket envelope is exercised
        k = torch.randn(total_pages * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
        v = torch.randn_like(k)
        # Plant high-signal clusters and high-norm outlier pages
        g_dir = torch.randn(num_kv_heads, head_dim, dtype=torch.float32, device=dev)
        g_dir = g_dir / (g_dir.norm(dim=-1, keepdim=True) + 1e-6)
        for s in range(num_seqs):
            base = s * pages_per_seq
            for hot_p in range(10, 46):
                t0 = (base + hot_p) * block_size
                k[t0 : t0 + block_size] = (k[t0 : t0 + block_size].float() + 1.4 * g_dir.unsqueeze(0)).to(torch.bfloat16)
            # High-norm outlier pages in omitted region (tests radius bucketing)
            for out_p in (120, 180):
                t0 = (base + out_p) * block_size
                k[t0 : t0 + block_size] = (k[t0 : t0 + block_size].float() * 3.0 - 0.5 * g_dir.unsqueeze(0)).to(torch.bfloat16)

        perm = torch.randperm(total_pages, device=dev)
        bt = perm.view(num_seqs, pages_per_seq).to(torch.int32).contiguous()
        slots = []
        for s in range(num_seqs):
            for lp in range(pages_per_seq):
                pb = int(bt[s, lp].item())
                slots.extend(range(pb * block_size, (pb + 1) * block_size))
        pool.kv_write_and_index(k, v, torch.tensor(slots, dtype=torch.int64, device=dev))

        q_base = (
            g_dir.repeat_interleave(num_q_heads // num_kv_heads, dim=0)
            .unsqueeze(0)
            .expand(num_seqs, -1, -1)
            .clone()
        )
        q_base = (q_base + 0.1 * torch.randn_like(q_base)).to(torch.bfloat16).contiguous()
        q_seq = torch.arange(num_seqs, dtype=torch.int32, device=dev)
        q_pos = torch.full((num_seqs,), pages_per_seq * block_size - 1, dtype=torch.int32, device=dev)

        # Step 0: cold anchor (all misses)
        _assert_exact_route_match(
            pool, lease, q_base, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=32, dense_threshold_pages=52,
        )
        st0 = lease.stats()
        assert st0["misses"] == num_seqs * num_kv_heads
        assert st0["hits"] == 0

        # Steps 1..10: small query drift -> must certify hits and stay 100% exact
        lease.reset_stats()
        q_cur = q_base.float()
        for _ in range(10):
            q_cur = q_cur + 0.004 * torch.randn_like(q_cur)
            _assert_exact_route_match(
                pool, lease, q_cur.to(torch.bfloat16).contiguous(), bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=32, dense_threshold_pages=52,
            )
        st_drift = lease.stats()
        assert st_drift["hits"] > 0, f"Expected certified hits under small drift, got {st_drift}"
        assert st_drift["pages_scored_leased"] < st_drift["hits"] * (pages_per_seq - 20)

        # Abrupt query rotation -> must automatically fall back, re-anchor, and remain 100% exact
        lease.reset_stats()
        q_flip = (-q_base.float() + 0.5 * torch.randn_like(q_base.float())).to(torch.bfloat16).contiguous()
        _assert_exact_route_match(
            pool, lease, q_flip, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=32, dense_threshold_pages=52,
        )
        st_flip = lease.stats()
        assert st_flip["misses"] == num_seqs * num_kv_heads
    finally:
        lease.close()
        pool.close()


def test_route_lease_incremental_page_growth_and_mutation_invalidation() -> None:
    """Verify:
    1) Decoding into tail pages and graduating new middle pages preserves certified hits & exact parity.
    2) Writing into an anchored middle block or copy_blocks() automatically invalidates the lease.
    3) Explicit lease.invalidate(seq_ids) clears only targeted sequences.
    """
    torch.manual_seed(2026)
    dev = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 2, 8, 128
    init_pages = 200
    extra_pages = 6
    max_pages = init_pages + extra_pages

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=max_pages * 2 + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="bf16",
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    ))
    lease = pool.create_route_lease(L0xRERouteLeaseConfig(
        max_seqs=2,
        max_q_heads=num_q_heads,
        max_top_k_pages=24,
        slack_pages=24,
        max_new_pages=8,
    ))
    try:
        g_dir = torch.randn(num_kv_heads, head_dim, device=dev)
        g_dir = g_dir / (g_dir.norm(dim=-1, keepdim=True) + 1e-6)
        bt = torch.full((2, max_pages), -1, dtype=torch.int32, device=dev)
        for s in range(2):
            blks = torch.arange(s * max_pages, s * max_pages + init_pages, dtype=torch.int32, device=dev)
            bt[s, :init_pages] = blks
            k = torch.randn(init_pages * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
            v = torch.randn_like(k)
            for p in range(12, 40):
                k[p * block_size : (p + 1) * block_size] = (
                    k[p * block_size : (p + 1) * block_size].float() + 1.5 * g_dir.unsqueeze(0)
                ).to(torch.bfloat16)
            slots = torch.arange(s * max_pages * block_size, (s * max_pages + init_pages) * block_size, dtype=torch.int64, device=dev)
            pool.kv_write_and_index(k, v, slots)

        q = (g_dir.repeat_interleave(4, dim=0).unsqueeze(0).expand(2, -1, -1).to(torch.bfloat16)).contiguous()
        q_seq = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        q_pos = torch.tensor([init_pages * block_size - 1, init_pages * block_size - 1], dtype=torch.int32, device=dev)

        # Anchor at init_pages
        _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )

        # Append 3 brand-new pages to BOTH sequences (writes only to brand-new blocks -> zero epoch bump!)
        lease.reset_stats()
        for step_p in range(3):
            lp = init_pages + step_p
            for s in range(2):
                pb = s * max_pages + lp
                bt[s, lp] = pb
                # Make one newly graduated page strongly match q!
                k_new = (torch.randn(block_size, num_kv_heads, head_dim, device=dev) * 0.2 + 2.5 * g_dir.unsqueeze(0)).to(torch.bfloat16)
                v_new = torch.randn_like(k_new)
                slots_new = torch.arange(pb * block_size, (pb + 1) * block_size, dtype=torch.int64, device=dev)
                pool.kv_write_and_index(k_new, v_new, slots_new)
            q_pos = torch.tensor([(lp + 1) * block_size - 1, (lp + 1) * block_size - 1], dtype=torch.int32, device=dev)
            q_step = (q.float() + 0.002 * torch.randn_like(q.float())).to(torch.bfloat16).contiguous()
            _assert_exact_route_match(
                pool, lease, q_step, bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
            )
        st_grow = lease.stats()
        assert st_grow["hits"] > 0, f"Expected certified hits across new-page appends, got {st_grow}"

        # Now mutate an ANCHORED OMITTED middle block directly -> must auto-invalidate via lm_epoch!
        lease.reset_stats()
        mutated_lp = 150
        mutated_pb = int(bt[0, mutated_lp].item())
        k_hot = (torch.ones(block_size, num_kv_heads, head_dim, device=dev) * 10.0 * g_dir.unsqueeze(0)).to(torch.bfloat16)
        v_hot = torch.randn_like(k_hot)
        pool.kv_write_and_index(
            k_hot,
            v_hot,
            torch.arange(mutated_pb * block_size, (mutated_pb + 1) * block_size, dtype=torch.int64, device=dev),
        )
        got_p, got_c = _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )
        st_mut = lease.stats()
        assert st_mut["misses"] == 2 * num_kv_heads, f"Expected auto-invalidation on middle mutation, got {st_mut}"
        for h in range(num_kv_heads):
            assert mutated_lp in set(got_p[0, h, : int(got_c[0, h].item())].tolist())

        # Re-establish hit, then mutate via copy_blocks into an anchored middle block -> must auto-invalidate!
        _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )
        assert lease.stats()["hits"] > 0

        lease.reset_stats()
        dst_pb = int(bt[1, 140].item())
        pool.copy_blocks(
            torch.tensor([mutated_pb], dtype=torch.int32, device=dev),
            torch.tensor([dst_pb], dtype=torch.int32, device=dev),
        )
        _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )
        assert lease.stats()["misses"] == 2 * num_kv_heads

        # Explicit selective invalidation of seq 0 only: seq 1 must still hit, seq 0 must miss
        lease.reset_stats()
        lease.invalidate(torch.tensor([0], dtype=torch.int32, device=dev))
        _assert_exact_route_match(
            pool, lease, q, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )
        st_sel = lease.stats()
        assert st_sel["misses"] == num_kv_heads
        assert st_sel["hits"] == num_kv_heads
    finally:
        lease.close()
        pool.close()


def test_route_lease_spec_decode_multi_query_and_cuda_graph() -> None:
    """Verify multi-query-per-seq (DFlash2 / spec-decode dq=8) race-free behavior & CUDA graph replay."""
    torch.manual_seed(3030)
    dev = torch.device("cuda:0")
    block_size = 16
    num_kv_heads, num_q_heads, head_dim = 2, 8, 128
    pages_per_seq = 192

    pool = L0xRELayerPool(L0xREPoolConfig(
        device_id=0,
        num_blocks=pages_per_seq + 16,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_format="fp8",
        hot_blocks=32,
        pin_blocks=4,
        hot_ways=4,
        host_headroom_bytes=256 << 20,
    ))
    lease = pool.create_route_lease(L0xRERouteLeaseConfig(
        max_seqs=2,
        max_q_heads=num_q_heads,
        max_top_k_pages=24,
        slack_pages=24,
        max_new_pages=8,
    ))
    try:
        g_dir = torch.randn(num_kv_heads, head_dim, device=dev)
        g_dir = g_dir / (g_dir.norm(dim=-1, keepdim=True) + 1e-6)
        k = torch.randn(pages_per_seq * block_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
        v = torch.randn_like(k)
        for p in range(10, 40):
            k[p * block_size : (p + 1) * block_size] = (
                k[p * block_size : (p + 1) * block_size].float() + 1.5 * g_dir.unsqueeze(0)
            ).to(torch.bfloat16)
        pool.kv_write_and_index(k, v, torch.arange(pages_per_seq * block_size, dtype=torch.int64, device=dev))
        bt = torch.arange(pages_per_seq, dtype=torch.int32, device=dev).unsqueeze(0)

        # 8 speculative queries all belonging to seq 0!
        dq = 8
        q_spec = (
            g_dir.repeat_interleave(4, dim=0).unsqueeze(0).expand(dq, -1, -1)
            + 0.003 * torch.randn(dq, num_q_heads, head_dim, device=dev)
        ).to(torch.bfloat16).contiguous()
        q_seq = torch.zeros(dq, dtype=torch.int32, device=dev)
        q_pos = torch.arange(pages_per_seq * block_size - dq, pages_per_seq * block_size, dtype=torch.int32, device=dev)

        # First call: all 8 queries miss, exactly one wins anchor without data race
        _assert_exact_route_match(
            pool, lease, q_spec, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )
        # Second call with small drift: all 8 queries read-only hit simultaneously!
        lease.reset_stats()
        q_spec2 = (q_spec.float() + 0.002 * torch.randn_like(q_spec.float())).to(torch.bfloat16).contiguous()
        _assert_exact_route_match(
            pool, lease, q_spec2, bt, q_seq, q_pos,
            sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
        )
        assert lease.stats()["hits"] == dq * num_kv_heads

        # CUDA graph capture and replay
        max_sel = 4 + 16 + 24
        sel_g = torch.full((dq, num_kv_heads, max_sel), -1, dtype=torch.int32, device=dev)
        cnt_g = torch.zeros((dq, num_kv_heads), dtype=torch.int32, device=dev)
        q_buf = q_spec2.clone()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            pool.select_pages_leased(
                lease, q_buf, bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
                selected_logical_pages=sel_g, selected_counts=cnt_g,
            )
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            pool.select_pages_leased(
                lease, q_buf, bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
                selected_logical_pages=sel_g, selected_counts=cnt_g,
            )

        for _ in range(5):
            q_buf.copy_((q_spec2.float() + 0.002 * torch.randn_like(q_spec2.float())).to(torch.bfloat16))
            g.replay()
            torch.cuda.synchronize()
            ref_p = torch.full_like(sel_g, -1)
            ref_c = torch.zeros_like(cnt_g)
            pool.select_pages_universal(
                q_buf, bt, q_seq, q_pos,
                sink_pages=4, window_pages=16, top_k_pages=24, dense_threshold_pages=44,
                selected_logical_pages=ref_p, selected_counts=ref_c,
            )
            torch.cuda.synchronize()
            assert _extract_selected_sets(sel_g, cnt_g) == _extract_selected_sets(ref_p, ref_c)
    finally:
        lease.close()
        pool.close()
