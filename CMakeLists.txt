cmake_minimum_required(VERSION 3.20)
project(carbide LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CARBIDE_ENABLE_SYCL_B60 "Build Intel Arc Pro B60 (Xe2 / BMG-G21) SYCL + ESIMD backend" OFF)

# Auto-enable SYCL B60 backend when using Intel icpx
if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    set(CARBIDE_ENABLE_SYCL_B60 ON)
endif()

set(CARBIDE_CORE_SOURCES
    src/gguf/gguf_loader.cpp
    src/quant/repacker.cpp
    src/runtime/qwen_engine.cpp
    src/runtime/selftest.cpp
    src/runtime/tokenizer.cpp
    src/server/http_server.cpp
)

if(CARBIDE_ENABLE_SYCL_B60)
    message(STATUS "Carbide Backend: Intel Arc Pro B60 (SYCL / ESIMD / Level Zero, AOT bmg)")

    # 256-GRF Large Register File TU ONLY for XMX DPAS prefill / batched GEMMs
    add_library(carbide_esimd_prefill_b60 OBJECT src/kernels/esimd/qwen_esimd_b60.cpp)
    target_include_directories(carbide_esimd_prefill_b60 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(carbide_esimd_prefill_b60 PUBLIC CARBIDE_USE_SYCL)
    target_compile_options(carbide_esimd_prefill_b60 PRIVATE
        -fsycl -O3 -fPIC -fsycl-targets=spir64_gen
        -Xsycl-target-backend=spir64_gen "-device bmg -options \"-ze-opt-large-register-file -ze-intel-greater-than-4GB-buffer-required\""
    )

    # 128-GRF Default Register File TU for M=1 decode GEMVs, grouped MoE, and fused ops (2x thread occupancy)
    add_library(carbide_esimd_decode_b60 OBJECT
        src/kernels/esimd/qwen_decode_esimd_b60.cpp
        src/kernels/esimd/qwen_fused_ops_b60.cpp
    )
    target_include_directories(carbide_esimd_decode_b60 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(carbide_esimd_decode_b60 PUBLIC CARBIDE_USE_SYCL)
    target_compile_options(carbide_esimd_decode_b60 PRIVATE
        -fsycl -O3 -fPIC -fsycl-targets=spir64_gen
    )

    add_library(carbide_engine STATIC
        ${CARBIDE_CORE_SOURCES}
        $<TARGET_OBJECTS:carbide_esimd_prefill_b60>
        $<TARGET_OBJECTS:carbide_esimd_decode_b60>
    )
    target_compile_definitions(carbide_engine PUBLIC CARBIDE_USE_SYCL)
    target_compile_options(carbide_engine PUBLIC -fsycl -O3 -fPIC -fsycl-targets=spir64_gen)
    target_link_options(carbide_engine PUBLIC
        -fsycl -fsycl-targets=spir64_gen -fsycl-device-code-split=per_source
        -Xs "-device bmg -options -ze-intel-greater-than-4GB-buffer-required"
    )
    target_link_libraries(carbide_engine PUBLIC ze_loader)
else()
    message(STATUS "Carbide Backend: Portable C++20 Exact-Layout CPU Reference (Q4_K_M / Q4_K_L)")

    add_library(carbide_engine STATIC
        ${CARBIDE_CORE_SOURCES}
        src/kernels/cpu/cpu_kernels.cpp
    )
    target_compile_options(carbide_engine PRIVATE -O3 -Wall -Wextra)
endif()

target_include_directories(carbide_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(carbide src/main.cpp)
target_link_libraries(carbide PRIVATE carbide_engine)

enable_testing()
add_executable(carbide_tests tests/test_carbide.cpp)
target_link_libraries(carbide_tests PRIVATE carbide_engine)
add_test(NAME carbide_tests COMMAND carbide_tests)
