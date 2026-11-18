#ifndef LIB_REGISTER_GPU_HOST_MEMORY_H
#define LIB_REGISTER_GPU_HOST_MEMORY_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace gbite {

/// Map host-resident memrefs used as GPU kernel arguments into the device
/// address space by inserting `gpu.host_register` operations. MLIR's
/// `gpu-to-llvm` lowering turns these into `mgpuMemHostRegisterMemRef` calls.
struct RegisterGpuHostMemoryPass
    : public PassWrapper<RegisterGpuHostMemoryPass,
                         OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RegisterGpuHostMemoryPass)

  void getDependentDialects(DialectRegistry &registry) const override;

private:
  void runOnOperation() override;

  StringRef getArgument() const final { return "register-gpu-host-memory"; }

  StringRef getDescription() const final {
    return "Register host-resident GPU kernel arguments for device access";
  }
};

} // namespace gbite
} // namespace mlir

#endif // LIB_REGISTER_GPU_HOST_MEMORY_H
