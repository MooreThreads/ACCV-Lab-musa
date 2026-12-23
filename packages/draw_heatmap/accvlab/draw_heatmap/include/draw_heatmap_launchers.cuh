/*
 * Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "draw_heatmap_cuda_kernel.cuh"
#include "draw_heatmap_runtime.h"

namespace accvlab::draw_heatmap {

inline accvlab_error_t launch_flattened(accvlab_stream_t stream, float* heatmap, const int* centers,
                                        const int* radii, const int* heatmap_idxes, int height, int width,
                                        float diameter_to_sigma_factor, float k_scale, int num_targets,
                                        int num_heatmaps) {
    const int grid_dim = (num_targets + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    draw_heatmap_cuda_kernel<<<grid_dim, THREADS_PER_BLOCK, 0, stream>>>(
        heatmap, centers, radii, heatmap_idxes, height, width, diameter_to_sigma_factor, k_scale, num_targets,
        num_heatmaps);
    return ACCVLAB_RUNTIME_GET_LAST_ERROR();
}

inline accvlab_error_t launch_batched(accvlab_stream_t stream, float* heatmap, const int* centers,
                                      const int* radii, const int* nums_targets, int height, int width,
                                      int max_num_targets, float diameter_to_sigma_factor, float k_scale,
                                      int batch_size, int max_num_classes = 0, const int* labels = nullptr) {
    const dim3 grid_dim((batch_size + THREADS_PER_BLOCK_BATCHED.x - 1) / THREADS_PER_BLOCK_BATCHED.x,
                        (max_num_targets + THREADS_PER_BLOCK_BATCHED.y - 1) / THREADS_PER_BLOCK_BATCHED.y, 1);
    draw_heatmap_batched_cuda_kernel<<<grid_dim, THREADS_PER_BLOCK_BATCHED, 0, stream>>>(
        heatmap, centers, radii, nums_targets, height, width, max_num_targets, diameter_to_sigma_factor,
        k_scale, batch_size, max_num_classes, labels);
    return ACCVLAB_RUNTIME_GET_LAST_ERROR();
}

}  // namespace accvlab::draw_heatmap
