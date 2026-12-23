cmake_minimum_required(VERSION 3.18)

project(accvlab_draw_heatmap_musa LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH /usr/local/musa/cmake)
include(EnableMUSALanguage)
set(CMAKE_MUSA_COMPILER "/usr/local/musa/bin/mcc" CACHE FILEPATH "MUSA compiler")
set(CMAKE_MUSA_FLAGS "--offload-arch=mp_31 -std=c++17 -O2" CACHE STRING "MUSA compiler flags")
enable_language(MUSA)
find_package(MUSAToolkit REQUIRED)

set(DRAW_HEATMAP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../accvlab/draw_heatmap")

add_library(accvlab_draw_heatmap_musa STATIC
    "${DRAW_HEATMAP_ROOT}/csrc/draw_heatmap_musa.mu")
target_include_directories(accvlab_draw_heatmap_musa PUBLIC "${DRAW_HEATMAP_ROOT}/include")
target_link_libraries(accvlab_draw_heatmap_musa PUBLIC MUSA::musart)

add_executable(draw_heatmap_musa_harness tests/draw_heatmap_musa_harness.mu)
target_link_libraries(draw_heatmap_musa_harness PRIVATE accvlab_draw_heatmap_musa)
