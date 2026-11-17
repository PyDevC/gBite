#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Matchers.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nb = nanobind;

void registerPasses() {
  if (!mlir::PassInfo::lookup("canonicalize")) {
    mlir::registerAllPasses();
  }
  static bool targetsInitialized = false;
  if (!targetsInitialized) {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmPrinter();
    targetsInitialized = true;
  }
}

mlir::LogicalResult lowerToGPUBinary(mlir::ModuleOp module,
                                     const std::string &device_runtime,
                                     const std::string &chipType) {
  registerPasses();
  module.getContext()->disableMultithreading();

  module.walk([](mlir::Operation *op) {
    if (op->getName().getStringRef() == "cf.assert") {
      op->erase();
    }
  });

  mlir::PassManager pm(module.getContext());

  std::string pipeline =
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

  if (device_runtime == "rocm") {
    pipeline += "rocdl-attach-target{chip=" + chipType +
                " O=3},"
                "gpu.module(convert-scf-to-cf,"
                "math-expand-ops,"
                "convert-gpu-to-rocdl{chipset=" +
                chipType +
                " index-bitwidth=0 use-bare-ptr-memref-call-conv}),"
                "gpu-module-to-binary{format=bin},"
                "convert-scf-to-cf,"
                "reconcile-unrealized-casts";
  } else {
    return mlir::failure();
  }

  if (mlir::failed(mlir::parsePassPipeline(pipeline, pm, llvm::errs()))) {
    return mlir::failure();
  }
  return pm.run(module);
}

// Describes where each kernel pointer argument comes from:
// kind: "input" (idx = arg index), "weight" (name = global sym), "alloc" (idx =
// buffer index)
struct ArgSource {
  std::string kind;
  std::string name;
  int64_t index = 0;
};

struct LaunchStep {
  std::string moduleName;
  std::string kernelName;
  std::vector<int64_t> grid;  // [gx, gy, gz]
  std::vector<int64_t> block; // [bx, by, bz]
  std::vector<ArgSource> args;
};

struct CompiledPlan {
  std::unordered_map<std::string, nb::bytes> binaries;
  std::unordered_map<std::string, nb::bytes> weights;
  std::vector<int64_t> allocBytes;
  std::vector<LaunchStep> steps;
  int64_t outputAllocIndex = -1;
};

// Trace a memref value back through casts/reinterpret_cast/subview to its root
static mlir::Value traceRootMemref(mlir::Value val) {
  while (mlir::Operation *defOp = val.getDefiningOp()) {
    if (auto castOp = llvm::dyn_cast<mlir::memref::CastOp>(defOp)) {
      val = castOp.getSource();
    } else if (auto reintOp =
                   llvm::dyn_cast<mlir::memref::ReinterpretCastOp>(defOp)) {
      val = reintOp.getSource();
    } else if (auto collapseOp =
                   llvm::dyn_cast<mlir::memref::CollapseShapeOp>(defOp)) {
      val = collapseOp.getSrc();
    } else if (auto expandOp =
                   llvm::dyn_cast<mlir::memref::ExpandShapeOp>(defOp)) {
      val = expandOp.getSrc();
    } else if (auto extractOp =
                   llvm::dyn_cast<mlir::memref::ExtractStridedMetadataOp>(
                       defOp)) {
      val = extractOp.getSource();
    } else {
      break;
    }
  }
  return val;
}

static int64_t getConstIndex(mlir::Value val) {
  mlir::IntegerAttr attr;
  if (mlir::matchPattern(val, mlir::m_Constant(&attr))) {
    return attr.getInt();
  }
  throw std::runtime_error("Expected constant grid/block dimension");
}

CompiledPlan extractExecutionPlan(mlir::ModuleOp module) {
  CompiledPlan plan;

  // 1. Extract compiled HSACO binaries
  module.walk([&](mlir::gpu::BinaryOp binOp) {
    std::string symName = binOp.getName().str();
    for (mlir::Attribute attr : binOp.getObjects()) {
      if (auto objAttr = llvm::dyn_cast<mlir::gpu::ObjectAttr>(attr)) {
        llvm::StringRef blob = objAttr.getObject().getValue();
        plan.binaries.emplace(symName, nb::bytes(blob.data(), blob.size()));
      }
    }
  });

  // 2. Extract dense_resource BERT weights
  module.walk([&](mlir::memref::GlobalOp globalOp) {
    auto initAttr = globalOp.getInitialValueAttr();
    if (!initAttr)
      return;
    if (auto resAttr =
            llvm::dyn_cast<mlir::DenseResourceElementsAttr>(initAttr)) {
      if (auto *blob = resAttr.getRawHandle().getBlob()) {
        llvm::ArrayRef<char> data = blob->getData();
        plan.weights.emplace(globalOp.getSymName().str(),
                             nb::bytes(data.data(), data.size()));
      }
    }
  });

  // 3. Extract static allocation & kernel launch plan from @main
  auto mainFunc = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!mainFunc) {
    throw std::runtime_error("Could not find '@main' function");
  }

  llvm::DenseMap<mlir::Value, int64_t> allocIdMap;

  mainFunc.walk([&](mlir::Operation *op) {
    if (auto allocOp = llvm::dyn_cast<mlir::memref::AllocOp>(op)) {
      auto memrefType = allocOp.getType();
      int64_t elemBytes = memrefType.getElementTypeBitWidth() / 8;
      int64_t numElems = memrefType.getNumElements();
      int64_t idx = static_cast<int64_t>(plan.allocBytes.size());
      plan.allocBytes.push_back(numElems * elemBytes);
      allocIdMap[allocOp.getResult()] = idx;
    } else if (auto launchOp = llvm::dyn_cast<mlir::gpu::LaunchFuncOp>(op)) {
      LaunchStep step;
      step.moduleName = launchOp.getKernelModuleName().getValue().str();
      step.kernelName = launchOp.getKernelName().getValue().str();

      auto grid = launchOp.getGridSizeOperandValues();
      auto block = launchOp.getBlockSizeOperandValues();
      step.grid = {getConstIndex(grid.x), getConstIndex(grid.y),
                   getConstIndex(grid.z)};
      step.block = {getConstIndex(block.x), getConstIndex(block.y),
                    getConstIndex(block.z)};

      for (mlir::Value operand : launchOp.getKernelOperands()) {
        if (!llvm::isa<mlir::MemRefType>(operand.getType())) {
          continue; // Skip scalar index args if any
        }
        mlir::Value root = traceRootMemref(operand);
        ArgSource src;
        if (auto blockArg = llvm::dyn_cast<mlir::BlockArgument>(root)) {
          src.kind = "input";
          src.index = blockArg.getArgNumber();
        } else if (auto getGlobal =
                       root.getDefiningOp<mlir::memref::GetGlobalOp>()) {
          src.kind = "weight";
          src.name = getGlobal.getName().str();
        } else if (allocIdMap.count(root)) {
          src.kind = "alloc";
          src.index = allocIdMap[root];
        } else {
          throw std::runtime_error("Unrecognized memref source in launch_func");
        }
        step.args.push_back(std::move(src));
      }
      plan.steps.push_back(std::move(step));
    } else if (auto retOp = llvm::dyn_cast<mlir::func::ReturnOp>(op)) {
      if (retOp.getNumOperands() > 0) {
        mlir::Value root = traceRootMemref(retOp.getOperand(0));
        if (allocIdMap.count(root)) {
          plan.outputAllocIndex = allocIdMap[root];
        }
      }
    }
  });

  return plan;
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
  nb::class_<ArgSource>(m, "ArgSource")
      .def_ro("kind", &ArgSource::kind)
      .def_ro("name", &ArgSource::name)
      .def_ro("index", &ArgSource::index);

  nb::class_<LaunchStep>(m, "LaunchStep")
      .def_ro("module_name", &LaunchStep::moduleName)
      .def_ro("kernel_name", &LaunchStep::kernelName)
      .def_ro("grid", &LaunchStep::grid)
      .def_ro("block", &LaunchStep::block)
      .def_ro("args", &LaunchStep::args);

  nb::class_<CompiledPlan>(m, "CompiledPlan")
      .def_ro("binaries", &CompiledPlan::binaries)
      .def_ro("weights", &CompiledPlan::weights)
      .def_ro("alloc_bytes", &CompiledPlan::allocBytes)
      .def_ro("steps", &CompiledPlan::steps)
      .def_ro("output_alloc_index", &CompiledPlan::outputAllocIndex);

  m.def(
      "compile",
      [](nb::object module, std::string device_runtime,
         std::string chipType) -> CompiledPlan {
        mlir::ModuleOp modOp = unwrap(unwrapPythonModule(module));
        if (mlir::failed(lowerToGPUBinary(modOp, device_runtime, chipType))) {
          throw std::runtime_error("Failed to lower MLIR module to GPU binary");
        }
        return extractExecutionPlan(modOp);
      },
      nb::arg("module"), nb::arg("device_runtime") = "rocm",
      nb::arg("chiptype") = "gfx1101");
}
