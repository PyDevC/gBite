#!/usr/bin/env bash

# build/tools/gbite-opt/gbite-opt sample_dialect.mlir \
#    --mlir-disable-threading \
#    --mlir-print-ir-after-change \
#    --pass-pipeline="builtin.module( \
#      canonicalize, \
#      one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map}, \
#      canonicalize, \
#      convert-linalg-to-affine-loops, \
#      func.func(affine-loop-invariant-code-motion), \
#      func.func(convert-affine-for-to-gpu), \
#      gpu-kernel-outlining, \
#      lower-affine, \
#      gpu-decompose-memrefs, \
#      expand-strided-metadata, \
#      normalize-memrefs, \
#      gpu.module(convert-scf-to-cf, convert-gpu-to-nvvm{index-bitwidth=0 use-bare-ptr-memref-call-conv}), \
#      nvvm-attach-target{chip=sm_80 features=+ptx80 O=3}, \
#      convert-scf-to-cf, \
#      convert-nvvm-to-llvm, \
#      reconcile-unrealized-casts, \
#      gpu-to-llvm{use-bare-pointers-for-host use-bare-pointers-for-kernels} \
#    )"

sed '/cf\.assert/d' sample_dialect.mlir | build/tools/gbite-opt/gbite-opt \
  --mlir-disable-threading \
  --mlir-print-ir-after-change \
  --pass-pipeline="builtin.module( \
    canonicalize, \
    one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map}, \
    canonicalize, \
    convert-linalg-to-affine-loops, \
    func.func(affine-loop-invariant-code-motion), \
    func.func(convert-affine-for-to-gpu), \
    gpu-kernel-outlining, \
    lower-affine, \
    gpu-decompose-memrefs, \
    expand-strided-metadata, \
    normalize-memrefs, \
    rocdl-attach-target{chip=gfx90a O=3}, \
    gpu.module(convert-scf-to-cf, convert-gpu-to-rocdl{chipset=gfx90a index-bitwidth=0 use-bare-ptr-memref-call-conv}), \
    convert-scf-to-cf, \
    reconcile-unrealized-casts, \
    gpu-to-llvm{use-bare-pointers-for-host use-bare-pointers-for-kernels} \
  )"
