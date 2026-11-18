#include "mlir-c/IR.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMPass.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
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
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"

#include "Conversion/ConvertMatmulToBlas.h"
#include "Conversion/RegisterGpuHostMemory.h"
#include "runtime.hpp"

#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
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
    if (!mlir::PassInfo::lookup("convert-matmul-to-cublas")) {
      mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
        return std::make_unique<
            mlir::gbite::ConvertMatmulToCuBlasLibraryCallPass>();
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
#ifdef GBITE_CUDA_RUNTIME
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
#else
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmPrinter();
#endif
  });
}

// The Python-created context only knows what the Python package registered.
// Add the extensions/translations this pipeline needs (target attributes for
// nvvm/rocdl, LLVM IR translation interfaces) and load the dialects.
void prepareContext(mlir::MLIRContext *ctx) {
  mlir::DialectRegistry registry;
  mlir::registerAllExtensions(registry);
  mlir::registerAllToLLVMIRTranslations(registry);
  mlir::registerAllGPUToLLVMIRTranslations(registry);
  mlir::registerConvertToLLVMDependentDialectLoading(registry);
  ctx->appendDialectRegistry(registry);
  ctx->loadAllAvailableDialects();
}

static gbite::runtime::GbiteTensor
makeTensorSig(mlir::RankedTensorType tensor) {
  using C = nb::dlpack::dtype_code;
  mlir::Type t = tensor.getElementType();
  gbite::runtime::GbiteTensor sig{(int)tensor.getRank(), 0, 0};

  if (auto f = mlir::dyn_cast<mlir::FloatType>(t)) {
    sig.code = (uint8_t)(f.isBF16() ? C::Bfloat : C::Float);
    sig.bits = (uint8_t)f.getWidth();
  } else if (auto i = mlir::dyn_cast<mlir::IntegerType>(t)) {
    if (i.getWidth() == 1) {
      sig.code = (uint8_t)C::Bool; // memref<i1> is one byte per element
      sig.bits = 8;
    } else {
      sig.code = (uint8_t)(i.isUnsigned() ? C::UInt : C::Int);
      sig.bits = (uint8_t)i.getWidth();
    }
  } else if (mlir::isa<mlir::IndexType>(t)) {
    sig.code = (uint8_t)C::Int;
    sig.bits = 64;
  }

  bool ok = sig.bits != 0 && sig.bits % 8 == 0 &&
            (sig.code != (uint8_t)C::Float || sig.bits >= 16);
  if (!ok) {
    std::string msg;
    llvm::raw_string_ostream os(msg);
    os << "unsupported tensor element type: " << t;
    throw std::runtime_error(os.str());
  }
  return sig;
}

} // namespace

class CompileToLLVM {
private:
  mlir::ModuleOp module;
  mlir::PassManager pm;
  std::string pipeline;
  std::vector<gbite::runtime::FuncSignature> signatures;
  void register_passes() {}

public:
  const std::vector<gbite::runtime::FuncSignature> &getSignatures() const {
    return signatures;
  }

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

    // "none": keep linalg.matmul and lower it to GPU kernels (no library).
    mlir::FailureOr<mlir::gbite::BlasBackend> backend =
        mlir::gbite::BlasBackend::CBlas;
    if (blasBackend != "none") {
      backend = mlir::gbite::parseBlasBackend(blasBackend);
      if (mlir::failed(backend))
        throw std::runtime_error(
            "unsupported BLAS backend '" + blasBackend +
            "'; expected 'cblas', 'rocblas', 'cublas' or 'none'");
    }
#ifdef GBITE_CUDA_RUNTIME
    if (blasBackend != "none" && blasBackend != "cublas")
      throw std::runtime_error(
          "unsupported BLAS backend for CUDA '" + blasBackend +
          "'; use blas_backend='cublas' or 'none'");
#elif defined(GBITE_ROCM_RUNTIME)
    if (blasBackend == "cublas")
      throw std::runtime_error(
          "unsupported BLAS backend for ROCm 'cublas'; use 'rocblas' or 'none'");
#endif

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
      std::vector<gbite::runtime::GbiteTensor> inputs, outputs;
      for (mlir::Type type : fnType.getInputs()) {
        if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type))
          inputs.push_back(makeTensorSig(tensorType));
      }
      for (mlir::Type type : fnType.getResults()) {
        if (auto tensorType = mlir::dyn_cast<mlir::RankedTensorType>(type))
          outputs.push_back(makeTensorSig(tensorType));
      }
      if (!inputs.empty() || !outputs.empty())
        signatures.emplace_back(func.getName().str(), std::move(inputs),
                                std::move(outputs));
      func->setAttr("llvm.emit_c_interface",
                    mlir::UnitAttr::get(func.getContext()));
    });

    std::string matmulPass = "canonicalize";
    if (blasBackend != "none") {
      if (*backend == mlir::gbite::BlasBackend::RocBlas)
        matmulPass = "convert-matmul-to-rocblas";
      else if (*backend == mlir::gbite::BlasBackend::CuBlas)
        matmulPass = "convert-matmul-to-cublas";
      else
        matmulPass = "convert-matmul-to-blas";
    }
    pipeline = "canonicalize,"
               "one-shot-bufferize{bufferize-function-boundaries "
               "function-boundary-type-conversion=identity-layout-map}," +
               matmulPass +
               ","
               "buffer-results-to-out-params,"
               "buffer-deallocation-pipeline,"
               "canonicalize,"
               "convert-linalg-to-parallel-loops,"
               "scf-parallel-loop-tiling{parallel-loop-tile-sizes=16,32 "
               "no-min-max-bounds=true},"
               "func.func(gpu-map-parallel-loops),"
               "convert-parallel-loops-to-gpu,"
               "gpu-kernel-outlining,"
               "lower-affine,"
               "gpu-decompose-memrefs,"
               "expand-strided-metadata,"
               "normalize-memrefs,"
               "register-gpu-host-memory,"
#ifdef GBITE_CUDA_RUNTIME
               "gpu.module(convert-scf-to-cf,"
               "math-expand-ops,"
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

  std::unique_ptr<gbite::runtime::RuntimeEngine>
  createRunner(const std::string &funcName, const std::string &blasBackend) {
    const gbite::runtime::FuncSignature *sig = nullptr;
    for (const auto &s : signatures)
      if (std::get<0>(s) == funcName)
        sig = &s;
    if (!sig && !signatures.empty())
      sig = &signatures.front();
    if (!sig)
      throw std::runtime_error("no tensor signature was captured");
    const std::string name = std::get<0>(*sig);

    size_t cifaceArgs = 0;
    bool found = false;
    module.walk([&](mlir::LLVM::LLVMFuncOp f) {
      if (f.getName() == "_mlir_ciface_" + name) {
        cifaceArgs = f.getNumArguments();
        found = true;
      }
    });
    size_t expected =
        std::get<1>(*sig).size() + (std::get<2>(*sig).empty() ? 0 : 1);
    if (!found || cifaceArgs != expected)
      throw std::runtime_error("unexpected _mlir_ciface_" + name +
                               " signature (" + std::to_string(cifaceArgs) +
                               " args, expected " + std::to_string(expected) +
                               ")");

    std::vector<std::string> libStrs = runtimeLibs(blasBackend);
    llvm::SmallVector<llvm::StringRef> libs(libStrs.begin(), libStrs.end());

    auto dropDtors = [](llvm::Module *m) -> llvm::Error {
      if (auto *dtors = m->getGlobalVariable("llvm.global_dtors"))
        dtors->setInitializer(
            llvm::ConstantAggregateZero::get(dtors->getValueType()));
      return llvm::Error::success();
    };

    mlir::ExecutionEngineOptions opts;
    opts.jitCodeGenOptLevel = llvm::CodeGenOptLevel::Aggressive;
    opts.sharedLibPaths = libs;
    opts.transformer = dropDtors;
    auto engine = mlir::ExecutionEngine::create(module, opts);
    if (!engine)
      throw std::runtime_error("ExecutionEngine::create failed: " +
                               llvm::toString(engine.takeError()));

    (*engine)->registerSymbols([](llvm::orc::MangleAndInterner interner) {
      llvm::orc::SymbolMap m;
      m[interner("__gbite_register_once")] = {
          llvm::orc::ExecutorAddr::fromPtr(&gbite::runtime::registerOnce),
          llvm::JITSymbolFlags::Exported};
      return m;
    });
    (*engine)->initialize(); // runs global ctors (GPU module load)

    return std::make_unique<gbite::runtime::RuntimeEngine>(
        std::move(*engine), name, std::get<1>(*sig), std::get<2>(*sig));
  }

private:
  static std::vector<std::string> runtimeLibs(const std::string &blas) {
    std::vector<std::string> libs;
    const char *override_ = std::getenv("GBITE_RUNTIME_LIB");
    libs.push_back(override_ ? override_ : GBITE_MLIR_RUNTIME_LIB);
#ifdef GBITE_DEVICE_LIB
    libs.push_back(GBITE_DEVICE_LIB); // libamdhip64 / libcudart
#endif
    if (blas == "rocblas")
      libs.push_back(GBITE_ROCBLAS_LIB);
    else if (blas == "cublas")
      libs.push_back(GBITE_CUBLAS_LIB);
    else if (blas == "cblas")
      libs.push_back("libopenblas.so.0");
    return libs;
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
  nb::class_<gbite::runtime::RuntimeEngine>(m, "runtime")
      .def("__call__", &gbite::runtime::RuntimeEngine::run);

  // module (MLIR python Module, linalg-on-tensors) -> callable
  // runtime::RuntimeEngine
  m.def(
      "compile",
      [](nb::object module, const std::string &funcName,
         const std::string &device, const std::string &chip,
         const std::string &blasBackend) {
        CompileToLLVM compiler(unwrap(unwrapPythonModule(module)));
        if (!mlir::succeeded(compiler.lowerToGPU(device, chip, blasBackend)))
          throw std::runtime_error("lowering pipeline failed");
        return compiler.createRunner(funcName, blasBackend);
      },
      nb::arg("module"), nb::arg("func_name"), nb::arg("device"),
      nb::arg("chip"), nb::arg("blas_backend") = "rocblas");
};
