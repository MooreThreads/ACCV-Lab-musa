/* Deterministic direct GPU harness for the repository-owned draw-heatmap kernel. */

#include <musa_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "draw_heatmap_runtime.h"

extern "C" accvlab_error_t accvlab_draw_heatmap_musa(accvlab_stream_t stream, float* heatmap,
                                                     const int* centers, const int* radii,
                                                     const int* heatmap_idxes, int height, int width,
                                                     float diameter_to_sigma_factor, float k_scale,
                                                     int num_targets, int num_heatmaps);

namespace {

constexpr float kGuard = -12345.25f;
constexpr float kDiameterToSigma = 6.0f;
constexpr float kScale = 1.25f;
constexpr size_t kGuardElements = 19;
constexpr float kTolerance = 2.0e-5f;

struct TestCase {
    std::string name;
    int height;
    int width;
    int num_heatmaps;
    std::vector<int> centers;
    std::vector<int> radii;
    std::vector<int> heatmap_indices;
};

struct CaseResult {
    size_t payload_mismatches;
    size_t leading_guard_mismatches;
    size_t trailing_guard_mismatches;
    float max_abs_error;
};

void check_runtime(accvlab_error_t error, const char* operation) {
    if (error != ACCVLAB_RUNTIME_SUCCESS) {
        std::fprintf(stderr, "%s failed: %s\n", operation, ACCVLAB_RUNTIME_GET_ERROR_STRING(error));
        std::exit(EXIT_FAILURE);
    }
}

void require_device_pointer(const void* pointer, const char* label, const std::string& case_name) {
    musaPointerAttributes attributes{};
    check_runtime(musaPointerGetAttributes(&attributes, pointer), "musaPointerGetAttributes");
    if (attributes.type != musaMemoryTypeDevice || attributes.device != 0 ||
        attributes.devicePointer == nullptr) {
        std::fprintf(stderr,
                     "residency failure case=%s pointer=%s type=%d logical_device=%d device_alias=%s\n",
                     case_name.c_str(), label, static_cast<int>(attributes.type), attributes.device,
                     attributes.devicePointer == nullptr ? "null" : "present");
        std::exit(EXIT_FAILURE);
    }
    std::printf("residency case=%s pointer=%s type=device logical_device=0 device_alias=present\n",
                case_name.c_str(), label);
}

std::vector<float> cpu_oracle(const std::vector<int>& centers, const std::vector<int>& radii,
                              const std::vector<int>& heatmap_indices, int height, int width, int num_targets,
                              int num_heatmaps) {
    std::vector<float> expected(static_cast<size_t>(num_heatmaps) * height * width, 0.0f);
    for (int target = 0; target < num_targets; ++target) {
        const int x = centers[2 * target];
        const int y = centers[2 * target + 1];
        const int radius = radii[target];
        const int heatmap_index = heatmap_indices[target];
        const int diameter = 2 * radius + 1;
        const float sigma = static_cast<float>(diameter) / kDiameterToSigma;
        const float var = 2.0f * sigma * sigma;
        const int left = std::min(x, radius);
        const int right = std::min(width - x, radius + 1);
        const int top = std::min(y, radius);
        const int bottom = std::min(height - y, radius + 1);
        const size_t map_stride = static_cast<size_t>(heatmap_index) * height * width;
        for (int i = -top; i < bottom; ++i) {
            for (int j = -left; j < right; ++j) {
                const size_t position = map_stride + static_cast<size_t>(y + i) * width + x + j;
                const float value = std::exp(-(static_cast<float>(i * i + j * j)) / var) * kScale;
                expected[position] = std::max(expected[position], value);
            }
        }
    }
    return expected;
}

CaseResult run_flattened_case(const TestCase& test_case) {
    const int num_targets = static_cast<int>(test_case.radii.size());
    if (test_case.centers.size() != static_cast<size_t>(num_targets) * 2 ||
        test_case.heatmap_indices.size() != static_cast<size_t>(num_targets)) {
        std::fprintf(stderr, "invalid host test data for case=%s\n", test_case.name.c_str());
        std::exit(EXIT_FAILURE);
    }
    const size_t payload_elements =
        static_cast<size_t>(test_case.height) * test_case.width * test_case.num_heatmaps;

    std::vector<float> host(static_cast<size_t>(2) * kGuardElements + payload_elements, kGuard);
    std::fill(host.begin() + kGuardElements, host.begin() + kGuardElements + payload_elements, 0.0f);
    float* device_allocation = nullptr;
    check_runtime(musaMalloc(reinterpret_cast<void**>(&device_allocation), host.size() * sizeof(float)),
                  "musaMalloc heatmap");
    check_runtime(
        musaMemcpy(device_allocation, host.data(), host.size() * sizeof(float), musaMemcpyHostToDevice),
        "musaMemcpy heatmap H2D");

    float* device_heatmap = device_allocation + kGuardElements;
    int* device_centers = nullptr;
    int* device_radii = nullptr;
    int* device_heatmap_indices = nullptr;
    check_runtime(
        musaMalloc(reinterpret_cast<void**>(&device_centers), test_case.centers.size() * sizeof(int)),
                  "musaMalloc centers");
    check_runtime(musaMalloc(reinterpret_cast<void**>(&device_radii), test_case.radii.size() * sizeof(int)),
                  "musaMalloc radii");
    check_runtime(musaMalloc(reinterpret_cast<void**>(&device_heatmap_indices),
                             test_case.heatmap_indices.size() * sizeof(int)),
                  "musaMalloc heatmap indices");
    check_runtime(musaMemcpy(device_centers, test_case.centers.data(),
                             test_case.centers.size() * sizeof(int), musaMemcpyHostToDevice),
                  "musaMemcpy centers");
    check_runtime(musaMemcpy(device_radii, test_case.radii.data(), test_case.radii.size() * sizeof(int),
                             musaMemcpyHostToDevice),
                  "musaMemcpy radii");
    check_runtime(musaMemcpy(device_heatmap_indices, test_case.heatmap_indices.data(),
                             test_case.heatmap_indices.size() * sizeof(int), musaMemcpyHostToDevice),
                  "musaMemcpy heatmap indices");

    require_device_pointer(device_heatmap, "heatmap_output", test_case.name);
    require_device_pointer(device_centers, "centers_input", test_case.name);
    require_device_pointer(device_radii, "radii_input", test_case.name);
    require_device_pointer(device_heatmap_indices, "heatmap_indices_input", test_case.name);

    const accvlab_error_t launch_error = accvlab_draw_heatmap_musa(
        nullptr, device_heatmap, device_centers, device_radii, device_heatmap_indices, test_case.height,
        test_case.width, kDiameterToSigma, kScale, num_targets, test_case.num_heatmaps);
    check_runtime(launch_error, "accvlab_draw_heatmap_musa launch");
    check_runtime(musaDeviceSynchronize(), "musaDeviceSynchronize");
    check_runtime(
        musaMemcpy(host.data(), device_allocation, host.size() * sizeof(float), musaMemcpyDeviceToHost),
        "musaMemcpy heatmap D2H");

    const std::vector<float> expected = cpu_oracle(
        test_case.centers, test_case.radii, test_case.heatmap_indices, test_case.height, test_case.width,
        num_targets, test_case.num_heatmaps);
    size_t payload_mismatches = 0;
    size_t leading_guard_mismatches = 0;
    size_t trailing_guard_mismatches = 0;
    float max_error = 0.0f;
    for (size_t i = 0; i < payload_elements; ++i) {
        const float actual = host[kGuardElements + i];
        const float error = std::fabs(actual - expected[i]);
        if (std::isfinite(error)) {
            max_error = std::max(max_error, error);
        } else {
            max_error = std::numeric_limits<float>::infinity();
        }
        if (!std::isfinite(actual) || error > kTolerance) {
            if (payload_mismatches++ < 5) {
                std::fprintf(stderr, "payload mismatch case=%s index=%zu got=%.9g expected=%.9g\n",
                             test_case.name.c_str(), i, actual, expected[i]);
            }
        }
    }
    for (size_t i = 0; i < kGuardElements; ++i) {
        leading_guard_mismatches += host[i] == kGuard ? 0 : 1;
        trailing_guard_mismatches += host[kGuardElements + payload_elements + i] == kGuard ? 0 : 1;
    }

    check_runtime(musaFree(device_heatmap_indices), "musaFree heatmap indices");
    check_runtime(musaFree(device_radii), "musaFree radii");
    check_runtime(musaFree(device_centers), "musaFree centers");
    check_runtime(musaFree(device_allocation), "musaFree heatmap");

    std::printf(
        "case=%s targets=%d payload_elements=%zu payload_mismatches=%zu "
        "leading_guard_mismatches=%zu trailing_guard_mismatches=%zu max_abs_error=%.9g synchronized=true\n",
        test_case.name.c_str(), num_targets, payload_elements, payload_mismatches,
        leading_guard_mismatches, trailing_guard_mismatches, max_error);
    return {payload_mismatches, leading_guard_mismatches, trailing_guard_mismatches, max_error};
}

TestCase make_normal_case() {
    return {"normal",
            7,
            9,
            2,
            {4, 3, 3, 2, 5, 4},
            {2, 1, 2},
            {0, 1, 0}};
}

TestCase make_boundary_case() {
    return {"boundary",
            6,
            8,
            2,
            {0, 0, 7, 5, 0, 5, 7, 0, 4, 0},
            {3, 2, 2, 1, 3},
            {0, 1, 0, 1, 0}};
}

TestCase make_non_multiple_tail_case() {
    // 1,031 targets deliberately exercises the tail beyond one 1,024-thread block.
    constexpr int height = 9;
    constexpr int width = 11;
    constexpr int num_heatmaps = 2;
    constexpr int num_targets = 1031;
    TestCase test_case{"non_multiple_tail",
                       height,
                       width,
                       num_heatmaps,
                       std::vector<int>(static_cast<size_t>(num_targets) * 2),
                       std::vector<int>(num_targets),
                       std::vector<int>(num_targets)};
    for (int target = 0; target < num_targets; ++target) {
        test_case.centers[2 * target] = (target * 7) % width;
        test_case.centers[2 * target + 1] = (target * 5) % height;
        test_case.radii[target] = target % 3;
        test_case.heatmap_indices[target] = (target * 11) % num_heatmaps;
    }
    return test_case;
}

bool has_valid_inherited_mapping(const char* visible_devices) {
    if (visible_devices == nullptr) {
        return false;
    }
    const std::string mapping = visible_devices;
    if (mapping.empty() || mapping.find(',') != std::string::npos) {
        return false;
    }
    std::string normalized;
    for (const unsigned char character : mapping) {
        if (!std::isspace(character)) {
            normalized.push_back(static_cast<char>(std::tolower(character)));
        }
    }
    return !normalized.empty() && normalized != "all";
}

}  // namespace

int main() {
    const char* visible_devices = std::getenv("MTHREADS_VISIBLE_DEVICES");
    if (!has_valid_inherited_mapping(visible_devices)) {
        std::fprintf(stderr,
                     "refusing to run: inherited MTHREADS_VISIBLE_DEVICES must name exactly one device "
                     "and must not be empty or all\n");
        return EXIT_FAILURE;
    }

    int device_count = 0;
    check_runtime(musaGetDeviceCount(&device_count), "musaGetDeviceCount");
    if (device_count != 1) {
        std::fprintf(stderr, "expected exactly one scheduler-assigned MUSA GPU, got %d\n", device_count);
        return EXIT_FAILURE;
    }
    check_runtime(musaSetDevice(0), "musaSetDevice");
    int current_device = -1;
    check_runtime(musaGetDevice(&current_device), "musaGetDevice");
    if (current_device != 0) {
        std::fprintf(stderr, "expected current logical MUSA device 0, got %d\n", current_device);
        return EXIT_FAILURE;
    }
    musaDeviceProp properties{};
    check_runtime(musaGetDeviceProperties(&properties, 0), "musaGetDeviceProperties");
    int runtime_version = 0;
    int driver_version = 0;
    check_runtime(musaRuntimeGetVersion(&runtime_version), "musaRuntimeGetVersion");
    check_runtime(musaDriverGetVersion(&driver_version), "musaDriverGetVersion");
    std::printf(
        "MUSA device logical=0 visible_device_count=%d name=%s compute=%d.%d runtime=%d driver=%d "
        "compiled_runtime=%d\n",
        device_count, properties.name, properties.major, properties.minor, runtime_version, driver_version,
        MUSART_VERSION);
    if (std::string(properties.name) != "MTT S5000" || properties.major != 3 || properties.minor != 1) {
        std::fprintf(stderr, "expected MTT S5000 mp_31, got %s compute %d.%d\n", properties.name,
                     properties.major, properties.minor);
        return EXIT_FAILURE;
    }

    std::printf("execution_backend=MUSA production_launcher=true cpu_fallback=false\n");
    const std::vector<TestCase> cases{make_normal_case(), make_boundary_case(),
                                      make_non_multiple_tail_case()};
    size_t total_payload_mismatches = 0;
    size_t total_leading_guard_mismatches = 0;
    size_t total_trailing_guard_mismatches = 0;
    for (const TestCase& test_case : cases) {
        const CaseResult result = run_flattened_case(test_case);
        total_payload_mismatches += result.payload_mismatches;
        total_leading_guard_mismatches += result.leading_guard_mismatches;
        total_trailing_guard_mismatches += result.trailing_guard_mismatches;
    }
    std::printf(
        "suite=draw_heatmap_flattened cases=%zu payload_mismatches=%zu leading_guard_mismatches=%zu "
        "trailing_guard_mismatches=%zu cpu_oracle=independent result=%s\n",
        cases.size(), total_payload_mismatches, total_leading_guard_mismatches,
        total_trailing_guard_mismatches,
        (total_payload_mismatches + total_leading_guard_mismatches + total_trailing_guard_mismatches) == 0
            ? "PASS"
            : "FAIL");
    if (total_payload_mismatches != 0 || total_leading_guard_mismatches != 0 ||
        total_trailing_guard_mismatches != 0) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
