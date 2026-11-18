#include "Conversion/RegisterGpuHostMemory.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace gbite {

void RegisterGpuHostMemoryPass::getDependentDialects(
    DialectRegistry &registry) const {
  registry.insert<arith::ArithDialect, func::FuncDialect, gpu::GPUDialect,
                  LLVM::LLVMDialect, memref::MemRefDialect>();
}

namespace {

/// Walk through view/cast ops to find the underlying allocation or global.
static Value getRootMemref(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (isa<memref::CastOp, memref::ReinterpretCastOp, memref::SubViewOp,
            memref::ExpandShapeOp, memref::CollapseShapeOp,
            memref::TransposeOp>(def)) {
      value = def->getOperand(0);
      continue;
    }
    break;
  }
  return value;
}

/// Only host allocations and globals need registration; function block
/// arguments are already device pointers (e.g. PyTorch tensors).
static bool isHostResident(Value value) {
  Operation *def = value.getDefiningOp();
  return def && (isa<memref::AllocOp, memref::GetGlobalOp>(def));
}

static unsigned getElementByteWidth(Type type) {
  if (auto intType = dyn_cast<IntegerType>(type))
    return std::max(1u, intType.getWidth() / 8);
  if (auto floatType = dyn_cast<FloatType>(type))
    return std::max(1u, floatType.getWidth() / 8);
  if (isa<IndexType>(type))
    return 8;
  return 4;
}

/// Declare (once) and return an external `mgpu*` runtime function.
static LLVM::LLVMFuncOp getOrCreateRuntimeFunc(ModuleOp module,
                                               OpBuilder &builder,
                                               StringRef name,
                                               TypeRange argTypes) {
  if (auto existing = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return existing;

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto voidType = LLVM::LLVMVoidType::get(builder.getContext());
  SmallVector<Type> args(argTypes.begin(), argTypes.end());
  auto funcType = LLVM::LLVMFunctionType::get(voidType, args);
  return LLVM::LLVMFuncOp::create(builder, builder.getUnknownLoc(), name,
                                  funcType);
}

/// Emit the data pointer and byte size of `memref` as LLVM values.
static std::pair<Value, Value> getPointerAndSize(OpBuilder &builder,
                                                 Location loc, Value memref) {
  auto type = cast<MemRefType>(memref.getType());
  auto i64Type = builder.getI64Type();
  auto ptrType = LLVM::LLVMPointerType::get(builder.getContext());

  Value ptrIndex =
      memref::ExtractAlignedPointerAsIndexOp::create(builder, loc, memref);
  Value ptrI64 = arith::IndexCastOp::create(builder, loc, i64Type, ptrIndex);
  Value ptr = LLVM::IntToPtrOp::create(builder, loc, ptrType, ptrI64);

  Value size = arith::ConstantOp::create(builder, loc, builder.getIndexAttr(1));
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    Value dimSize;
    if (type.isDynamicDim(dim)) {
      dimSize = memref::DimOp::create(builder, loc, memref, dim);
    } else {
      dimSize = arith::ConstantOp::create(builder, loc,
                                          builder.getIndexAttr(type.getDimSize(dim)));
    }
    size = arith::MulIOp::create(builder, loc, size, dimSize);
  }
  size = arith::MulIOp::create(
      builder, loc, size,
      arith::ConstantOp::create(
          builder, loc,
          builder.getIndexAttr(getElementByteWidth(type.getElementType()))));
  Value sizeI64 = arith::IndexCastOp::create(builder, loc, i64Type, size);
  return {ptr, sizeI64};
}

} // namespace

void RegisterGpuHostMemoryPass::runOnOperation() {
  ModuleOp module = getOperation();
  auto i64Type = IntegerType::get(module.getContext(), 64);
  auto ptrType = LLVM::LLVMPointerType::get(module.getContext());
  OpBuilder moduleBuilder(module.getContext());
  // Every host buffer used by a kernel is registered through the shim's
  // pointer-keyed cache, so repeated calls do not pin the same memory again.
  LLVM::LLVMFuncOp registerOnceFn = getOrCreateRuntimeFunc(
      module, moduleBuilder, "__gbite_register_once",
      TypeRange{ptrType, i64Type});

  module.walk([&](func::FuncOp func) {
    SmallVector<Value, 16> roots;
    SmallPtrSet<Value, 16> seen;
    auto collectRoots = [&](ValueRange operands) {
      for (Value operand : operands) {
        if (!isa<MemRefType>(operand.getType()))
          continue;
        Value root = getRootMemref(operand);
        if (!isHostResident(root))
          continue;
        if (seen.insert(root).second)
          roots.push_back(root);
      }
    };
    func.walk([&](Operation *op) {
      if (auto launch = dyn_cast<gpu::LaunchFuncOp>(op)) {
        collectRoots(launch.getKernelOperands());
      } else if (auto memcpy = dyn_cast<gpu::MemcpyOp>(op)) {
        collectRoots(memcpy->getOperands());
      }
    });

    if (roots.empty())
      return;

    OpBuilder builder(func.getContext());
    for (Value root : roots) {
      builder.setInsertionPointAfter(root.getDefiningOp());
      auto [ptr, size] = getPointerAndSize(builder, root.getLoc(), root);
      LLVM::CallOp::create(builder, root.getLoc(), TypeRange{},
                           registerOnceFn.getSymName(), ValueRange{ptr, size});
    }
  });
}

} // namespace gbite
} // namespace mlir
