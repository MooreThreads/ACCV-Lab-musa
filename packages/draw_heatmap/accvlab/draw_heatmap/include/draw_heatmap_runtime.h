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

// MCC exposes the CUDA programming model for MUSA sources. Keep the kernel
// implementation shared while spelling the small host-runtime surface once.
#if defined(__MUSA__)
#include <musa_runtime.h>
using accvlab_stream_t = musaStream_t;
using accvlab_error_t = musaError_t;
#define ACCVLAB_RUNTIME_SUCCESS musaSuccess
#define ACCVLAB_RUNTIME_GET_LAST_ERROR musaGetLastError
#define ACCVLAB_RUNTIME_GET_ERROR_STRING musaGetErrorString
#else
#include <cuda_runtime.h>
using accvlab_stream_t = cudaStream_t;
using accvlab_error_t = cudaError_t;
#define ACCVLAB_RUNTIME_SUCCESS cudaSuccess
#define ACCVLAB_RUNTIME_GET_LAST_ERROR cudaGetLastError
#define ACCVLAB_RUNTIME_GET_ERROR_STRING cudaGetErrorString
#endif
