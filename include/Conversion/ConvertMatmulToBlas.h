#ifndef LIB_CONVERT_MATMUL_TO_BLAS_H
#define LIB_CONVERT_MATMUL_TO_BLAS_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace gbite {

/// The BLAS library used for the generated GEMM calls.
enum class BlasBackend {
  CBlas,   // CBLAS / OpenBLAS (host, cblas_sgemm)
  RocBlas, // AMD GPU ROCm (rocblas_sgemm)
};

/// Parse a backend name. Returns failure for unknown names.
FailureOr<BlasBackend> parseBlasBackend(StringRef name);

/// Convert linalg.matmul to cblas_sgemm calls.
struct ConvertMatmulToBlasLibraryCallPass
    : public PassWrapper<ConvertMatmulToBlasLibraryCallPass,
                         OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      ConvertMatmulToBlasLibraryCallPass)

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, func::FuncDialect, memref::MemRefDialect,
                    arith::ArithDialect>();
  }

private:
  void runOnOperation() override;

  StringRef getArgument() const final { return "convert-matmul-to-blas"; }

  StringRef getDescription() const final {
    return "Convert linalg.matmul operations to cblas_sgemm calls";
  }
};

/// Convert linalg.matmul to rocblas_sgemm calls.
struct ConvertMatmulToRocBlasLibraryCallPass
    : public PassWrapper<ConvertMatmulToRocBlasLibraryCallPass,
                         OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      ConvertMatmulToRocBlasLibraryCallPass)

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, func::FuncDialect, memref::MemRefDialect,
                    arith::ArithDialect>();
  }

private:
  void runOnOperation() override;

  StringRef getArgument() const final { return "convert-matmul-to-rocblas"; }

  StringRef getDescription() const final {
    return "Convert linalg.matmul operations to rocblas_sgemm calls";
  }
};

} // namespace gbite
} // namespace mlir

#endif // LIB_CONVERT_MATMUL_TO_BLAS_H
