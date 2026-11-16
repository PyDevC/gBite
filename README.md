# gBite

gBite is a PyTorch compile backend, designed to optimize and generate Trtion kernels for performance with dynamic shapes.

> [!NOTE] Project is under development

## Building the C++ tools

torch-mlir is vendored as a pinned git submodule. Its own `externals/llvm-project`
submodule is not needed (MLIR is located through `MLIR_DIR`), so initialize only
torch-mlir and StableHLO:

```bash
git submodule update --init externals/torch-mlir
git -C externals/torch-mlir submodule update --init externals/stablehlo
```

Then configure and build `gbite-opt` against a prebuilt MLIR:

```bash
cmake -S . -B build -GNinja \
  -DMLIR_DIR=/path/to/llvm-project/build/lib/cmake/mlir
cmake --build build --target gbite-opt
```
