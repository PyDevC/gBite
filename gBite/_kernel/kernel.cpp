#include "kernel.hpp"

#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/Transforms/RequestCWrappers.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/GPU/GPUToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "torch-mlir/InitAll.h"

#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"


#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"

namespace nb = nanobind;

RocmKernel::RocmKernel(const std::string &mlirText, const std::string &target,
                       const std::string &chip,
                       const std::string &runtimeLibPath) {
  static bool initialized = []() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
    mlir::registerAllPasses();
    mlir::torch::registerAllPasses();
    return true;
  }();
  (void)initialized;

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  mlir::torch::registerAllDialects(registry);
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerGPUDialectTranslation(registry);
  mlir::gpu::registerOffloadingLLVMTranslationInterfaceExternalModels(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::registerNVVMDialectTranslation(registry);
  mlir::registerROCDLDialectTranslation(registry);


  context_ = std::make_unique<mlir::MLIRContext>(registry);
  module_ = mlir::parseSourceString<mlir::ModuleOp>(mlirText, context_.get());
  if (!module_) {
    throw std::runtime_error("Failed to parse MLIR module string");
  }

  mlir::PassManager pm(context_.get());

  // 1. Torch -> Linalg-on-tensors
  if (mlir::failed(mlir::parsePassPipeline(
          "torch-backend-to-linalg-on-tensors-backend-pipeline", pm))) {
    throw std::runtime_error("Failed to parse Torch-to-Linalg pipeline");
  }

  // 2. Bufferize tensors -> memrefs (with out-params for return tensors)
  mlir::bufferization::OneShotBufferizePassOptions bufOpts;
  bufOpts.bufferizeFunctionBoundaries = true;
  pm.addPass(mlir::bufferization::createOneShotBufferizePass(bufOpts));

  // `@main` is public, and the out-params pass skips public functions by
  // default. Without these options the returned memref stays a local host
  // allocation and the GPU kernel dereferences host memory.
  mlir::bufferization::BufferResultsToOutParamsPassOptions outParamOpts;
  outParamOpts.modifyPublicFunctions = true;
  outParamOpts.hoistStaticAllocs = true;
  pm.addPass(
      mlir::bufferization::createBufferResultsToOutParamsPass(outParamOpts));

  // 3. Linalg -> Parallel Loops -> GPU Kernels
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::createConvertLinalgToParallelLoopsPass());
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createGpuMapParallelLoopsPass());
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::createConvertParallelLoopToGpuPass());
  pm.addPass(mlir::createGpuKernelOutliningPass());

  // 4. Request C-interface wrappers (_mlir_ciface_main) before LLVM lowering
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::LLVM::createLLVMRequestCWrappersPass());

  // 5. Lower GPU kernels & host code to ROCDL/NVVM + LLVM dialect
  if (target == "cuda") {
    std::string pipeline =
        "gpu-lower-to-nvvm-pipeline{cubin-chip=" + chip + "}";
    if (mlir::failed(mlir::parsePassPipeline(pipeline, pm))) {
      throw std::runtime_error("Failed to parse NVVM pipeline");
    }
  } else if (target == "rocm") {
    std::string pipeline = "gpu-lower-to-rocdl-pipeline{chip=" + chip + "}";
    if (mlir::failed(mlir::parsePassPipeline(pipeline, pm))) {
      throw std::runtime_error("Failed to parse ROCDL pipeline");
    }
  } else {
    throw std::invalid_argument("Unsupported target: must be 'cuda' or 'rocm'");
  }

  pm.addPass(mlir::createSCFToControlFlowPass());
  pm.addPass(mlir::createArithToLLVMConversionPass());
  pm.addPass(mlir::createConvertIndexToLLVMPass());
  pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass());
  pm.addPass(mlir::createConvertControlFlowToLLVMPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());

  if (mlir::failed(pm.run(*module_))) {
    throw std::runtime_error("GPU lowering pipeline failed");
  }

  // 6. JIT-compile lowered LLVM dialect (keep backing storage alive for ArrayRef/function_ref)
  auto transformer = mlir::makeOptimizingTransformer(3, 0, nullptr);
  std::vector<llvm::StringRef> sharedLibs;
  if (!runtimeLibPath.empty()) {
    sharedLibs.emplace_back(runtimeLibPath);
  }

  mlir::ExecutionEngineOptions options;
  options.transformer = transformer;
  options.sharedLibPaths = sharedLibs;

  auto maybeEngine = mlir::ExecutionEngine::create(*module_, options);
  if (!maybeEngine) {
    throw std::runtime_error("Failed to create MLIR ExecutionEngine: " +
                             llvm::toString(maybeEngine.takeError()));
  }
  engine_ = std::move(*maybeEngine);
}

void RocmKernel::run2D(const std::string &funcName,
                       nb::ndarray<float, nb::ndim<2>, nb::c_contig> lhs,
                       nb::ndarray<float, nb::ndim<2>, nb::c_contig> rhs,
                       nb::ndarray<float, nb::ndim<2>, nb::c_contig> out) {
  if (lhs.device_type() != rhs.device_type() ||
      lhs.device_type() != out.device_type()) {
    throw std::invalid_argument(
        "All PyTorch tensors must be on the same device");
  }

  auto makeMemRef2D = [](nb::ndarray<float, nb::ndim<2>, nb::c_contig> &arr) {
    StridedMemRefType<float, 2> desc;
    desc.basePtr = arr.data();
    desc.data = arr.data();
    desc.offset = 0;
    desc.sizes[0] = arr.shape(0);
    desc.sizes[1] = arr.shape(1);
    desc.strides[0] = arr.stride(0);
    desc.strides[1] = arr.stride(1);
    return desc;
  };

  auto lhsDesc = makeMemRef2D(lhs);
  auto rhsDesc = makeMemRef2D(rhs);
  auto outDesc = makeMemRef2D(out);

  void *lhsPtr = &lhsDesc;
  void *rhsPtr = &rhsDesc;
  void *outPtr = &outDesc;
  void *args[] = {&lhsPtr, &rhsPtr, &outPtr};

  // invokePacked -> lookupPacked -> makePackedFunctionName("_mlir_ciface_X")
  // resolves "_mlir__mlir_ciface_X", the packed adapter around the C wrapper.
  const std::string adapterName = "_mlir_ciface_" + funcName;
  if (auto err = engine_->invokePacked(
          adapterName, llvm::MutableArrayRef<void *>(args, 3))) {
    throw std::runtime_error("MLIR GPU kernel invocation failed: " +
                             llvm::toString(std::move(err)));
  }
}

