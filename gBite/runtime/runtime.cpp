#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/SourceMgr.h"

#include <string>

namespace nb = nanobind;

void registerPasses() {
  if (mlir::PassInfo::lookup("canonicalize"))
    return;
  mlir::registerAllPasses();
}

mlir::LogicalResult lowerToGPUBinary(mlir::ModuleOp module,
                                     std::string device_runtime,
                                     std::string chipType) {
  // Register passes lazily, right before parsing the pipeline, so importing
  // this module does not force registration ahead of torch-mlir's.
  registerPasses();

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
    pipeline += "rocdl-attach-target{chip=" + chipType +
                " O=3},"
                "gpu.module(convert-gpu-to-rocdl{chipset=" +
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

namespace {
MlirModule unwrapPythonModule(nb::handle module) {
  nb::object capsule = nb::getattr(module, "_CAPIPtr");
  void *ptr =
      PyCapsule_GetPointer(capsule.ptr(), PyCapsule_GetName(capsule.ptr()));
  if (!ptr)
    throw nb::type_error("expected an MLIR module object");
  return MlirModule{ptr};
}
} // namespace

NB_MODULE(gbite_runtime, m) {
  m.doc() = "";
  m.def("register_passes", &registerPasses);
  m.def(
      "compile",
      [](nb::object module, std::string device_runtime, std::string chipType) {
        return mlir::succeeded(
            lowerToGPUBinary(unwrap(unwrapPythonModule(module)),
                             std::move(device_runtime), std::move(chipType)));
      },
      nb::arg("module"), nb::arg("device_runtime") = "cuda",
      nb::arg("chiptype") = "sm_89");
  // m.def("execute", &executeGPUBinary, nb::arg("module"),
  //      nb::arg("device_runtime") = "cuda", nb::arg("chiptype") = "sm_89");
}
