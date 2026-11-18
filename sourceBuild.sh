#!/usr/bin/env bash
#
# Build the complete gBite stack from source, from scratch:
#
#   1. LLVM + MLIR (with Python bindings)
#   2. torch-mlir Python bindings (out-of-tree, against the LLVM built above)
#   3. gBite (editable install, against the same LLVM/MLIR)
#
# Usage:
#
#   source /path/to/venv/bin/activate
#   ./sourceBuild.sh
#
# Environment overrides (all optional):
#
#   LLVM_SRC=$HOME/work/contrib/llvm-project   LLVM source checkout
#   LLVM_PROJECT_DIR=$LLVM_SRC/build           LLVM build directory
#   BUILD_SHARED_LIBS=ON                       ON: one shared libMLIR in-process
#                                              (required for passing MLIR
#                                              objects between torch-mlir and
#                                              gBite); OFF: static libraries
#   CLEAN_BUILD=1                              remove previous build dirs
#   JOBS=$(nproc)                              parallel build jobs
#   LLVM_TARGETS_TO_BUILD=host
#   TORCH_MLIR_VERSION=YYYYMMDD                installed wheel version
#   RUN_SMOKE_TEST=1                           import-check the built packages
#
# The LLVM source tree is never modified; only its build directory is removed
# by CLEAN_BUILD.

set -euo pipefail

GBITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TORCH_MLIR_DIR="$GBITE_DIR/externals/torch-mlir"

LLVM_SRC="${LLVM_SRC:-$HOME/work/contrib/llvm-project}"
LLVM_BUILD="${LLVM_PROJECT_DIR:-$LLVM_SRC/build}"
TORCH_MLIR_BUILD_DIR="${TORCH_MLIR_CMAKE_BUILD_DIR:-$TORCH_MLIR_DIR/build}"

BUILD_SHARED_LIBS="${BUILD_SHARED_LIBS:-ON}"
CLEAN_BUILD="${CLEAN_BUILD:-0}"
JOBS="${JOBS:-$(nproc)}"
LLVM_TARGETS_TO_BUILD="${LLVM_TARGETS_TO_BUILD:-"host;AMDGPU"}"
TORCH_MLIR_VERSION="${TORCH_MLIR_VERSION:-$(date +%Y%m%d)}"
RUN_SMOKE_TEST="${RUN_SMOKE_TEST:-1}"

MLIR_DIR="$LLVM_BUILD/lib/cmake/mlir"
LLVM_DIR="$LLVM_BUILD/lib/cmake/llvm"

die() {
  echo "error: $*" >&2
  exit 1
}

step() {
  echo
  echo "==> $*"
}

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

[[ -d "$LLVM_SRC/llvm" ]] || die "LLVM source not found at $LLVM_SRC (set LLVM_SRC)"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  die "no virtualenv active; run 'source /path/to/venv/bin/activate' first"
fi
PYTHON="$VIRTUAL_ENV/bin/python"
[[ -x "$PYTHON" ]] || die "python not found at $PYTHON"

for tool in cmake ninja clang clang++; do
  command -v "$tool" >/dev/null 2>&1 || die "'$tool' not found in PATH"
done

# ---------------------------------------------------------------------------
# Clean previous builds
# ---------------------------------------------------------------------------

if [[ "$CLEAN_BUILD" == "1" ]]; then
  step "Removing previous build directories"
  rm -rf "$LLVM_BUILD"
  rm -rf "$TORCH_MLIR_BUILD_DIR"
  rm -rf "$TORCH_MLIR_DIR/setup_build"
  rm -rf "$GBITE_DIR/build"
fi

# ---------------------------------------------------------------------------
# Submodules
# ---------------------------------------------------------------------------

step "Initializing submodules"
git -C "$GBITE_DIR" submodule update --init externals/torch-mlir
git -C "$TORCH_MLIR_DIR" submodule update --init externals/stablehlo

# ---------------------------------------------------------------------------
# 1. LLVM + MLIR
# ---------------------------------------------------------------------------

step "Configuring LLVM + MLIR (BUILD_SHARED_LIBS=$BUILD_SHARED_LIBS)"
LLVM_CMAKE_ARGS=(
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_C_COMPILER=clang
  -DCMAKE_CXX_COMPILER=clang++
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  -DLLVM_ENABLE_PROJECTS=mlir
  -DLLVM_TARGETS_TO_BUILD="$LLVM_TARGETS_TO_BUILD"
  -DMLIR_ENABLE_BINDINGS_PYTHON=ON
  -DPython3_EXECUTABLE="$PYTHON"
  -DPython3_FIND_VIRTUALENV=ONLY
  -DLLVM_ENABLE_ASSERTIONS=ON
  -DBUILD_SHARED_LIBS="$BUILD_SHARED_LIBS"
  # LLVM rejects BUILD_SHARED_LIBS=ON together with LLVM_LINK_LLVM_DYLIB
  # (CMakeLists.txt: "Cannot enable BUILD_SHARED_LIBS with
  # LLVM_LINK_LLVM_DYLIB"). BUILD_SHARED_LIBS=ON already builds every
  # LLVM/MLIR component as a shared library, which is exactly what makes
  # torch-mlir and gBite share one in-process MLIR, so the monolithic dylibs
  # are unnecessary. Set them explicitly OFF to override any stale cache.
  -DLLVM_BUILD_LLVM_DYLIB=OFF
  -DLLVM_LINK_LLVM_DYLIB=OFF
  -DLLVM_INCLUDE_TESTS=OFF
  -DMLIR_INCLUDE_TESTS=OFF
  -DLLVM_INCLUDE_EXAMPLES=OFF
  -DLLVM_INCLUDE_BENCHMARKS=OFF
  -DMLIR_ENABLE_ROCM_RUNNER=ON
  -DLLVM_ENABLE_ZSTD=OFF
)

if command -v ccache >/dev/null 2>&1; then
  LLVM_CMAKE_ARGS+=(
    -DCMAKE_C_COMPILER_LAUNCHER=ccache
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
  )
fi

cmake -S "$LLVM_SRC/llvm" -B "$LLVM_BUILD" "${LLVM_CMAKE_ARGS[@]}"

step "Building LLVM + MLIR"
cmake --build "$LLVM_BUILD" \
  --target MLIRPythonModules \
           MLIROptLib \
           MLIRRegisterAllDialects \
           MLIRRegisterAllExtensions \
           MLIRRegisterAllPasses \
           mlir-rocm-runner
  -- -j"$JOBS"

[[ -f "$MLIR_DIR/MLIRConfig.cmake" ]] || die "MLIRConfig.cmake not found in $MLIR_DIR"
[[ -f "$LLVM_DIR/LLVMConfig.cmake" ]] || die "LLVMConfig.cmake not found in $LLVM_DIR"

# ---------------------------------------------------------------------------
# 2. torch-mlir Python bindings
# ---------------------------------------------------------------------------

step "Building and installing torch-mlir $TORCH_MLIR_VERSION"
export LLVM_INSTALL_DIR="$LLVM_BUILD"
export TORCH_MLIR_ENABLE_ONLY_MLIR_PYTHON_BINDINGS=1
export TORCH_MLIR_ENABLE_LTC=0
export TORCH_MLIR_ENABLE_STABLEHLO="${TORCH_MLIR_ENABLE_STABLEHLO:-1}"
export CMAKE_GENERATOR=Ninja
export CMAKE_BUILD_TYPE=Release
export CMAKE_C_COMPILER=clang
export CMAKE_CXX_COMPILER=clang++
export CMAKE_BUILD_PARALLEL_LEVEL="$JOBS"
export MAX_JOBS="$JOBS"
export TORCH_MLIR_CMAKE_BUILD_DIR="$TORCH_MLIR_BUILD_DIR"
export TORCH_MLIR_PYTHON_PACKAGE_VERSION="$TORCH_MLIR_VERSION"
unset TORCH_MLIR_CMAKE_ALREADY_BUILT

cd "$TORCH_MLIR_DIR"
"$PYTHON" -m pip install \
  --no-build-isolation \
  --no-deps \
  --force-reinstall \
  .

# ---------------------------------------------------------------------------
# 3. gBite
# ---------------------------------------------------------------------------

step "Building and installing gBite"
cd "$GBITE_DIR"
"$PYTHON" -m pip install \
  --no-build-isolation \
  -e . \
  -C cmake.define.MLIR_DIR="$MLIR_DIR" \
  -C cmake.define.LLVM_DIR="$LLVM_DIR" \
  -C cmake.define.CMAKE_INSTALL_RPATH="$LLVM_BUILD/lib" \
  -C cmake.define.CMAKE_BUILD_RPATH="$LLVM_BUILD/lib"

# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

step "Verifying installation"

TORCH_MLIR_PATH="$("$PYTHON" -c 'import torch_mlir; print(torch_mlir.__path__[0])')"
case "$TORCH_MLIR_PATH" in
  "$VIRTUAL_ENV"/*) echo "torch_mlir: $TORCH_MLIR_PATH" ;;
  *) die "torch_mlir is not installed into the active virtualenv: $TORCH_MLIR_PATH" ;;
esac

check_missing_libs() {
  local dir="$1"
  local missing
  while IFS= read -r -d '' so; do
    missing="$(ldd "$so" 2>/dev/null | grep 'not found' || true)"
    if [[ -n "$missing" ]]; then
      echo "missing shared libraries for $so:" >&2
      echo "$missing" >&2
      return 1
    fi
  done < <(find "$dir" -name '*.so' -print0)
}

if ! check_missing_libs "$TORCH_MLIR_PATH"; then
  echo "hint: export LD_LIBRARY_PATH=\"$LLVM_BUILD/lib:\$LD_LIBRARY_PATH\"" >&2
  die "torch-mlir was built against shared LLVM libraries it cannot locate"
fi

if [[ "$RUN_SMOKE_TEST" == "1" ]]; then
  "$PYTHON" - <<'PY'
import torch_mlir.fx  # noqa: F401
import gBite.gbite_runtime  # noqa: F401
print("imports OK: torch_mlir + gBite.gbite_runtime")
PY
fi

step "Done"
echo
echo "torch-mlir: $TORCH_MLIR_PATH"
echo "gBite:      $GBITE_DIR"
echo
echo "Try it with:"
echo "  cd $GBITE_DIR/examples/models/BERT && python run.py"
