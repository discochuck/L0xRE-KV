// Copyright (c) 2026 L0xRE. SPDX-License-Identifier: MIT
// WaveFit (arXiv:2612.48034, Sec. 4.1) wave-aware Split-K selector for paged KV decode attention.
// Chooses the split count minimizing predicted wave execution + reduction latency for the
// target GPU's actual CTA wave capacity (sm_count * active_blocks_per_sm).

#pragma once

#include <algorithm>
#include <cfloat>
#include <cstdint>

inline int32_t l0xre_wavefit_select_splits_impl(
        int32_t base_ctas,
        int32_t work_units,
        int32_t min_work_per_split,
        int32_t max_splits,
        int32_t wave_capacity_ctas,
        int32_t require_pow2,
        float   work_unit_weight,
        float   t_red_launch,
        float   t_red_per_split) {
    if (base_ctas <= 0 || work_units <= 0 || max_splits <= 1 || wave_capacity_ctas <= 0) {
        return 1;
    }
    const int32_t min_w = std::max<int32_t>(1, min_work_per_split);
    const int32_t s_cap = std::min<int32_t>(max_splits, work_units / min_w);
    if (s_cap <= 1) {
        return 1;
    }

    const float unit_w = work_unit_weight > 0.0f ? work_unit_weight : 1.0f;
    const float red_launch = t_red_launch >= 0.0f ? t_red_launch : 0.0f;
    const float red_step = t_red_per_split >= 0.0f ? t_red_per_split : 0.0f;

    int32_t best_s = 1;
    float best_cost = FLT_MAX;

    auto eval_candidate = [&](int32_t s) {
        const int64_t total_ctas = int64_t(base_ctas) * int64_t(s);
        const int32_t work_per_cta = (work_units + s - 1) / s;
        const int64_t full_waves = total_ctas / int64_t(wave_capacity_ctas);
        const int64_t rem_ctas = total_ctas % int64_t(wave_capacity_ctas);

        // WaveFit Sec. 4.1 wave execution model:
        //   - Full waves execute at full throughput;
        //   - A partial tail wave still incurs memory/latency floor (tail_factor in [0.65, 1.0])
        //     determined by the slowest CTA in the wave, penalizing straggler tail cliffs.
        float eff_waves = float(full_waves);
        if (rem_ctas > 0) {
            const float fill = float(rem_ctas) / float(wave_capacity_ctas);
            const float tail_factor = 0.65f + 0.35f * fill;
            eff_waves += tail_factor;
        }
        const float t_run = eff_waves * float(work_per_cta) * unit_w;
        const float t_red = (s > 1) ? (red_launch + red_step * float(s)) : 0.0f;
        const float cost = t_run + t_red;

        // Break near-ties in favor of smaller s (lower scratch traffic & reduction error)
        if (cost + 1e-5f < best_cost) {
            best_cost = cost;
            best_s = s;
        }
    };

    if (require_pow2 != 0) {
        for (int32_t s = 1; s <= s_cap; s <<= 1) {
            eval_candidate(s);
            if (s > (s_cap >> 1)) {
                break;
            }
        }
    } else {
        for (int32_t s = 1; s <= s_cap; ++s) {
            eval_candidate(s);
        }
    }
    return best_s;
}
