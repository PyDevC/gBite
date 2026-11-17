#include "mlir-c/IR.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMPass.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "mlir/Target/LLVMIR/Export.h"

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/SmallVectorMemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"

#include "Conversion/ConvertMatmulToBlas.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

#define GBITE_ROCM_RUNTIME
#ifdef GBITE_CUDA_RUNTIME
#define GBITE
#elif defined(GBITE_ROCM_RUNTIME)
#define GBITE
#endif // GBITE_CUDA_RUNTIME / GBITE_ROCM_RUNTIME

namespace {

// Process-wide, once: pass names must be in the registry before
// parsePassPipeline, and LLVM targets before TargetRegistry lookups.
void registerPassesOnce() {
  static std::once_flag flag;
  std::call_once(flag, [] {
    if (!mlir::PassInfo::lookup("canonicalize")) {
      mlir::registerAllPasses();
      mlir::gbite::ConvertMatmulToBlasLibraryCallPass();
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

// For every defined external function f emit
//   void _myrt_packed_f(void **args)   // args[i] = i-th pointer argument
// Bare-pointer ABI means every argument is a pointer. A scalar argument is an
// error rather than a silent miscompile.
void addPackedWrappers(llvm::Module &m) {
  llvm::LLVMContext &c = m.getContext();
  llvm::Type *ptrTy = llvm::PointerType::get(c, 0);

  llvm::SmallVector<llvm::Function *> targets;
  for (llvm::Function &f : m) {
    if (f.isDeclaration() || f.hasLocalLinkage())
      continue;
    llvm::StringRef n = f.getName();
    if (n.starts_with("_mlir_") || n.starts_with("_myrt_") ||
        n.starts_with("mgpu") || n.starts_with("llvm."))
      continue;
    targets.push_back(&f);
  }

  for (llvm::Function *f : targets) {
    for (llvm::Argument &a : f->args())
      if (!a.getType()->isPointerTy())
        throw std::runtime_error(
            "function '" + f->getName().str() +
            "' has a non-pointer argument; pass scalars as "
            "rank-0 tensors");
    auto *ft =
        llvm::FunctionType::get(llvm::Type::getVoidTy(c), {ptrTy}, false);
    auto *w = llvm::Function::Create(ft, llvm::GlobalValue::ExternalLinkage,
                                     "_myrt_packed_" + f->getName().str(), &m);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(c, "entry", w));
    llvm::SmallVector<llvm::Value *> args;
    for (unsigned i = 0; i < f->arg_size(); ++i) {
      llvm::Value *slot = b.CreateConstGEP1_64(ptrTy, w->getArg(0), i);
      args.push_back(b.CreateLoad(ptrTy, slot));
    }
    b.CreateCall(f, args);
    b.CreateRetVoid();
  }
}

} // namespace

class CompileToLLVM {
private:
  // Declaration order is initialization order: module first, then pm.
  mlir::ModuleOp module;
  mlir::PassManager pm;
  std::string pipeline;
  void register_passes() {}

public:
  // PassManager is not copyable; nanobind must not try to copy/move this class.
  CompileToLLVM(const CompileToLLVM &) = delete;
  CompileToLLVM &operator=(const CompileToLLVM &) = delete;

  CompileToLLVM(mlir::ModuleOp module)
      : module(module), pm(module.getContext()) {
    registerPassesOnce();
    // module.getContext()->disableMultithreading();
    prepareContext(module.getContext());
  }

  mlir::LogicalResult lowerToGPU(const std::string &device_runtime,
                                 const std::string &chipType) {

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

    // Built here (not in the constructor) because chipType is only known here.
    pipeline = "convert-matmul-to-blas,"
               "canonicalize,"
               "one-shot-bufferize{bufferize-function-boundaries "
               "function-boundary-type-conversion=identity-layout-map},"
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
               "gpu-to-llvm{use-bare-pointers-for-host "
               "use-bare-pointers-for-kernels},"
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
               "gpu-to-llvm{use-bare-pointers-for-host "
               "use-bare-pointers-for-kernels},"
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

    addPackedWrappers(*llvmModule);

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
             const std::string &chip) {
            return mlir::succeeded(self.lowerToGPU(device, chip));
          },
          nb::arg("device"), nb::arg("chip"))
      .def("build_obj_code", [](CompileToLLVM &self) {
        std::string obj = self.buildObjectCode();
        return nb::bytes(obj.data(), obj.size());
      });
};
