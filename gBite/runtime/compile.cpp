#include "mlir-c/IR.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMPass.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "mlir/Target/LLVMIR/Export.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"

#include "Conversion/ConvertMatmulToBlas.h"
#include "Conversion/RegisterGpuHostMemory.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace nb = nanobind;

#if !defined(GBITE_CUDA_RUNTIME) && !defined(GBITE_ROCM_RUNTIME)
#error "define exactly one of GBITE_CUDA_RUNTIME or GBITE_ROCM_RUNTIME"
#endif

namespace {

void registerPassesOnce() {
  static std::once_flag flag;
  std::call_once(flag, [] {
    if (!mlir::PassInfo::lookup("canonicalize"))
      mlir::registerAllPasses();
    if (!mlir::PassInfo::lookup("convert-matmul-to-blas")) {
      mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return std::make_unique<
            mlir::gbite::ConvertMatmulToBlasLibraryCallPass>();
      });
    }
    if (!mlir::PassInfo::lookup("convert-matmul-to-rocblas")) {
      mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return std::make_unique<
            mlir::gbite::ConvertMatmulToRocBlasLibraryCallPass>();
      });
    }
    if (!mlir::PassInfo::lookup("register-gpu-host-memory")) {
      mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return std::make_unique<mlir::gbite::RegisterGpuHostMemoryPass>();
      });
    }
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmPrinter();
  });
}

void prepareContext(mlir::MLIRContext *ctx) {
  mlir::DialectRegistry registry;
  mlir::registerAllExtensions(registry);
  mlir::registerAllToLLVMIRTranslations(registry);
  mlir::registerAllGPUToLLVMIRTranslations(registry);
  mlir::registerConvertToLLVMDependentDialectLoading(registry);
  ctx->appendDialectRegistry(registry);
  ctx->loadAllAvailableDialects();
}

using TensorSig = std::tuple<int, std::string>; // (rank, element type)
using FuncSig =
    std::tuple<std::string, std::vector<TensorSig>, std::vector<TensorSig>>;

static std::string elementTypeName(mlir::Type type) {
  if (type.isF32())
    return "f32";
  if (type.isF64())
    return "f64";
  if (type.isInteger(64))
    return "i64";
  if (type.isInteger(32))
    return "i32";
  if (type.isInteger(16))
    return "i16";
  if (type.isInteger(8))
    return "i8";
  if (type.isInteger(1))
    return "i1";
  return "unknown";
}

} // namespace

class CompileToLLVM {
private:
  mlir::ModuleOp module;
  mlir::PassManager pm;
  std::string pipeline;
  std::vector<FuncSig> signatures;
  void register_passes() {}

public:
  const std::vector<FuncSig> &getSignatures() const { return signatures; }

  CompileToLLVM(const CompileToLLVM &) = delete;
  CompileToLLVM &operator=(const CompileToLLVM &) = delete;

  CompileToLLVM(mlir::ModuleOp module)
      : module(module), pm(module.getContext()) {
    registerPassesOnce();
    // module.getContext()->disableMultithreading();
    prepareContext(module.getContext());
  }

  mlir::LogicalResult lowerToGPU(const std::string &device_runtime,
                                 const std::string &chipType,
                                 const std::string &blasBackend) {

    auto backend = mlir::gbite::parseBlasBackend(blasBackend);
    if (mlir::failed(backend)) {
      throw std::runtime_error("unsupported BLAS backend '" + blasBackend +
                               "'; expected 'cblas' or 'rocblas'");
    }

    std::string supportedDevice = "cpu";
#ifdef GBITE_CUDA_RUNTIME
    supportedDevice = "cuda";
#elif defined(GBITE_ROCM_RUNTIME)
    supportedDevice = "rocm";
#endif // GBITE_CUDA_RUNTIME

    if (device_runtime != supportedDevice) {
      throw std::runtime_error(
          "device not supported, compile with, correct device.");
    }

    module.walk([](mlir::Operation *op) {
      if (op->getName().getStringRef() == "cf.assert") {
        op->erase();
      }
    });

    signatures.clear();
    module.walk([&](mlir::func::FuncOp func) {
      if (!func.isPublic())
        return;
      auto fnType = func.getFunctionType();
      std::vector<TensorSig> inputs, outputs;
      for (mlir::Type type : fnType.getInputs()) {
        if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type))
          inputs.emplace_back(tensorType.getRank(),
                              elementTypeName(tensorType.getElementType()));
      }
      for (mlir::Type type : fnType.getResults()) {
        if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type))
          outputs.emplace_back(tensorType.getRank(),
                               elementTypeName(tensorType.getElementType()));
      }
      if (!inputs.empty() || !outputs.empty())
        signatures.emplace_back(func.getName().str(), std::move(inputs),
                                std::move(outputs));
      func->setAttr("llvm.emit_c_interface",
                    mlir::UnitAttr::get(func.getContext()));
    });

    std::string matmulPass =
        *backend == mlir::gbite::BlasBackend::RocBlas
            ? "convert-matmul-to-rocblas"
            : "convert-matmul-to-blas";
    pipeline = "canonicalize,"
               "one-shot-bufferize{bufferize-function-boundaries "
               "function-boundary-type-conversion=identity-layout-map},"
               + matmulPass + ","
               "buffer-results-to-out-params,"
               "buffer-deallocation-pipeline,"
               "canonicalize,"
               "convert-linalg-to-affine-loops,"
               "func.func(affine-loop-invariant-code-motion),"
               "func.func(affine-loop-tile{tile-sizes=16,16}),"
               "func.func(convert-affine-for-to-gpu),"
               "gpu-kernel-outlining,"
               "lower-affine,"
               "gpu-decompose-memrefs,"
               "expand-strided-metadata,"
               "normalize-memrefs,"
               "register-gpu-host-memory,"
#ifdef GBITE_CUDA_RUNTIME
               "gpu.module(convert-scf-to-cf,"
               "convert-gpu-to-nvvm{index-bitwidth=0 "
               "use-bare-ptr-memref-call-conv}),"
               "nvvm-attach-target{chip=" +
               chipType +
               " features=+ptx80 O=3},"
               "gpu-module-to-binary{format=bin},"
               "convert-scf-to-cf,"
               "convert-nvvm-to-llvm,"
               "gpu-to-llvm{use-bare-pointers-for-kernels},"
               "finalize-memref-to-llvm{use-generic-functions=1},"
               "convert-to-llvm,"
               "reconcile-unrealized-casts";
#elif defined(GBITE_ROCM_RUNTIME)
               "rocdl-attach-target{chip=" +
               chipType +
               " O=3},"
               "gpu.module(convert-scf-to-cf,"
               "math-expand-ops,"
               "convert-gpu-to-rocdl{chipset=" +
               chipType +
               " index-bitwidth=0 use-bare-ptr-memref-call-conv}),"
               "gpu-module-to-binary{format=bin},"
               "convert-scf-to-cf,"
               "gpu-to-llvm{use-bare-pointers-for-kernels},"
               "finalize-memref-to-llvm{use-generic-functions=1},"
               "convert-to-llvm,"
               "reconcile-unrealized-casts";
#endif

    if (mlir::failed(mlir::parsePassPipeline(pipeline, pm, llvm::errs()))) {
      throw std::runtime_error("failed to parse pass pipeline: " + pipeline);
    }

    return pm.run(module);
  }

  std::string buildObjectCode() {
    llvm::LLVMContext llvmCtx;
    std::unique_ptr<llvm::Module> llvmModule =
        mlir::translateModuleToLLVMIR(module, llvmCtx);
    if (!llvmModule)
      throw std::runtime_error("translateModuleToLLVMIR failed");

    if (auto *dtors = llvmModule->getGlobalVariable("llvm.global_dtors")) {
      dtors->setInitializer(
          llvm::ConstantAggregateZero::get(dtors->getValueType()));
    }

    llvm::Triple triple(llvm::sys::getDefaultTargetTriple());
    std::string terror = "";

    auto target = llvm::TargetRegistry::lookupTarget(triple, terror);
    if (!target)
      throw std::runtime_error(terror);

    llvm::TargetOptions opts;
    std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(
        triple, llvm::sys::getHostCPUName(), "", opts, llvm::Reloc::PIC_,
        std::nullopt, llvm::CodeGenOptLevel::Aggressive));
    if (!tm)
      throw std::runtime_error("createTargetMachine failed");

    llvmModule->setTargetTriple(triple);
    llvmModule->setDataLayout(tm->createDataLayout());

    llvm::SmallVector<char, 0> buf;
    llvm::raw_svector_ostream os(buf);
    llvm::legacy::PassManager codegen;
    if (tm->addPassesToEmitFile(codegen, os, nullptr,
                                llvm::CodeGenFileType::ObjectFile)) {
      throw std::runtime_error("target cannot emit object files");
    }

    codegen.run(*llvmModule);
    return std::string(buf.data(), buf.size());
  }
};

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
  nb::class_<CompileToLLVM>(m, "CompileToLLVM")
      .def(
          "__init__",
          [](CompileToLLVM *self, nb::object module) {
            new (self) CompileToLLVM(unwrap(unwrapPythonModule(module)));
          },
          nb::arg("module"), nb::keep_alive<1, 2>())
      .def(
          "lower_to_gpu",
          [](CompileToLLVM &self, const std::string &device,
             const std::string &chip, const std::string &blasBackend) {
            return mlir::succeeded(self.lowerToGPU(device, chip, blasBackend));
          },
          nb::arg("device"), nb::arg("chip"),
          nb::arg("blas_backend") = "rocblas")
      .def("signature", [](CompileToLLVM &self) { return self.getSignatures(); })
      .def("build_obj_code", [](CompileToLLVM &self) {
        std::string obj = self.buildObjectCode();
        return nb::bytes(obj.data(), obj.size());
      });
};
