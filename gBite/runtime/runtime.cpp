#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "torch-mlir/InitAll.h"
#include "llvm/Support/SourceMgr.h"

#include <string>

namespace nb = nanobind;

void registerPasses() {
  mlir::torch::registerAllPasses();
  mlir::registerAllPasses();
}

mlir::LogicalResult lowerToGPUBinary(mlir::ModuleOp module,
                                     std::string device_runtime,
                                     std::string chipType) {
  // lowering passes
  mlir::PassManager pm(module.getContext());
  std::string pipeline =
      "builtin.module("
      "canonicalize,"
      "one-shot-bufferize{bufferize-function-boundaries "
      "function-boundary-type-conversion=identity-layout-map},"
      "canonicalize,"
      "convert-linalg-to-affine-loops,"
      "func.func(affine-loop-invariant-code-motion),"
      "func.func(convert-affine-for-to-gpu),"
      "gpu-kernel-outlining,"
      "lower-affine,"
      "gpu-decompose-memrefs,"
      "expand-strided-metadata,"
      "normalize-memrefs,";

  if (device_runtime == "cuda") {
    pipeline += "gpu.module(convert-gpu-to-nvvm{index-bitwidth=0 "
                "use-bare-ptr-memref-call-conv}),"
                "nvvm-attach-target{chip=" +
                chipType +
                " features=+ptx80 O=3},"
                "convert-nvvm-to-llvm,";

  } else if (device_runtime == "rocm") {
    pipeline += "rocdl-attach-target{arch=" + chipType +
                " O=3},"
                "gpu.module(convert-gpu-to-rocdl{arch=" +
                chipType + " index-bitwidth=0 use-bare-ptr-memref-call-conv}),";
  } else {
    return mlir::failure();
  }

  pipeline += "reconcile-unrealized-casts,"
              "gpu-to-llvm{use-bare-pointers-for-host "
              "use-bare-pointers-for-kernels}"
              ")";

  if (mlir::failed(mlir::parsePassPipeline(pipeline, pm, llvm::errs()))) {
    return mlir::failure();
  }

  if (mlir::failed(pm.run(module))) {
    return mlir::failure();
  }

  return mlir::success();
}

NB_MODULE(gBiteRuntime, m) {
  m.doc() = "";
  m.def("register_passes", &registerPasses);
  m.def("compile", &lowerToGPUBinary, nb::arg("module"),
        nb::arg("device_runtime") = "cuda", nb::arg("chiptype") = "sm_89");
  // m.def("execute", &executeGPUBinary, nb::arg("module"),
  //      nb::arg("device_runtime") = "cuda", nb::arg("chiptype") = "sm_89");
}
