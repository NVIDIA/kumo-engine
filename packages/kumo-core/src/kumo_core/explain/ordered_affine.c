// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdint.h>
/* No contraction/reassociation: match separate float64 Torch multiply/add. */
int ordered_sum(const double *weight, const double *scale, double *output,
                double *term, int64_t rows, int64_t cols, int transpose) {
    int64_t outer = transpose ? cols : rows;
    int64_t inner = transpose ? rows : cols;
    for (int64_t i = 0; i < inner; ++i) output[i] = 0.0;
    for (int64_t j = 0; j < outer; ++j) {
        for (int64_t i = 0; i < inner; ++i) {
            double w = transpose ? weight[i * cols + j] : weight[j * cols + i];
            term[i] = w * scale[j];
            if (!isfinite(term[i])) return 1;
        }
        for (int64_t i = 0; i < inner; ++i) {
            output[i] = output[i] + term[i];
            if (!isfinite(output[i])) return 2;
        }
    }
    return 0;
}
