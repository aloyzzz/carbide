#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# Build Carbide Inference Engine for Intel Arc Pro B60 (Xe2-HPG / BMG-G21)
# Requires Intel oneAPI Base Toolkit (icpx) + Level Zero loader on Linux.
# ============================================================================

BUILD_DIR="${1:-build-b60}"

if ! command -v icpx >/dev/null 2>&1; then
    echo "Error: icpx not found. Source Intel oneAPI first: source /opt/intel/oneapi/setvars.sh"
    exit 1
fi

cmake -S . -B "${BUILD_DIR}" \
    -DCMAKE_CXX_COMPILER=icpx \
    -DCARBIDE_ENABLE_SYCL_B60=ON \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "${BUILD_DIR}" -j"$(nproc)"

cat <<'EOF'

Build complete! Recommended Arc Pro B60 runtime environment:
  export UR_L0_USE_IMMEDIATE_COMMANDLISTS=1
  export SYCL_CACHE_PERSISTENT=0
  export ONEAPI_DEVICE_SELECTOR="level_zero:0"

Run startup self-test (intel/llvm#21741 guard):
  ./build-b60/carbide --selftest
EOF
