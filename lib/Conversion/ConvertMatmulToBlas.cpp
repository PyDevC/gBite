#include "Conversion/ConvertMatmulToBlas.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace gbite {

FailureOr<BlasBackend> parseBlasBackend(StringRef name) {
  if (name == "cblas")
    return BlasBackend::CBlas;
  if (name == "rocblas")
    return BlasBackend::RocBlas;
  if (name == "cublas")
    return BlasBackend::CuBlas;
  return failure();
}

namespace {

/// Return the external declaration for `name`, creating it at the top of the
/// module if it does not exist yet. Declarations must keep external linkage so
/// that the generated object file can be linked against the BLAS library.
LLVM::LLVMFuncOp getOrCreateFunc(ModuleOp module, PatternRewriter &rewriter,
                                 StringRef name, TypeRange argTypes,
                                 Type resultType) {
  if (auto existing = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return existing;

  SmallVector<Type> args(argTypes.begin(), argTypes.end());
  auto funcType = LLVM::LLVMFunctionType::get(resultType, args);
  PatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());
  return LLVM::LLVMFuncOp::create(rewriter, rewriter.getUnknownLoc(), name,
                                  funcType);
}

struct MatmulOpToBlasLibraryCall : public ConversionPattern {
  explicit MatmulOpToBlasLibraryCall(MLIRContext *context,
                                     TypeConverter &converter,
                                     BlasBackend backend)
      : ConversionPattern(converter, linalg::MatmulOp::getOperationName(), 1,
                          context),
        backend(backend) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto matmulOp = cast<linalg::MatmulOp>(op);
    Location loc = matmulOp.getLoc();

    auto inputs = matmulOp.getDpsInputs();
    auto outputs = matmulOp.getDpsInits();
    if (inputs.size() != 2 || outputs.size() != 1) {
      llvm::errs() << "Unexpected number of inputs/outputs\n";
      return failure();
    }

    // Inspect the original (unconverted) operands for shapes and element type.
    Value originalLhs = inputs[0];
    Value originalRhs = inputs[1];
    Value originalOutput = outputs[0];

    auto lhsType = dyn_cast<MemRefType>(originalLhs.getType());
    auto rhsType = dyn_cast<MemRefType>(originalRhs.getType());
    auto outputType = dyn_cast<MemRefType>(originalOutput.getType());

    if (!lhsType || !rhsType || !outputType || lhsType.getRank() != 2 ||
        rhsType.getRank() != 2 || outputType.getRank() != 2 ||
        !lhsType.getElementType().isF32()) {
      llvm::errs() << "Type check failed\n";
      return failure();
    }

    // The converted operands are LLVM structs; extract the data pointers.
    Value lhs = operands[0];
    Value rhs = operands[1];
    Value output = operands[2];

    auto lhsShape = lhsType.getShape();
    auto rhsShape = rhsType.getShape();
    auto outputShape = outputType.getShape();

    MLIRContext *ctx = rewriter.getContext();
    auto i32Type = IntegerType::get(ctx, 32);
    auto f32Type = Float32Type::get(ctx);
    auto ptrType = LLVM::LLVMPointerType::get(ctx);

    auto constI32 = [&](int64_t value) {
      return LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                      rewriter.getI32IntegerAttr(value));
    };

    // CBLAS/rocBLAS use the same enum values for row-major and no-transpose.
    Value order = constI32(101); // CblasRowMajor
    Value transA = constI32(backend == BlasBackend::CuBlas ? 0 : 111);
    Value transB = constI32(backend == BlasBackend::CuBlas ? 0 : 111);

    Value M;
    if (lhsShape[0] != ShapedType::kDynamic) {
      M = constI32(lhsShape[0]);
    } else {
      M = arith::IndexCastOp::create(
              rewriter, loc, i32Type,
              memref::DimOp::create(rewriter, loc, originalLhs, 0))
              .getResult();
    }
    Value N;
    if (rhsShape[1] != ShapedType::kDynamic) {
      N = constI32(rhsShape[1]);
    } else {
      N = arith::IndexCastOp::create(
              rewriter, loc, i32Type,
              memref::DimOp::create(rewriter, loc, originalRhs, 1))
              .getResult();
    }

    Value K, ldA;
    if (lhsShape[1] != ShapedType::kDynamic) {
      K = constI32(lhsShape[1]);
      ldA = constI32(lhsShape[1]);
    } else {
      K = arith::IndexCastOp::create(
              rewriter, loc, i32Type,
              memref::DimOp::create(rewriter, loc, originalLhs, 1))
              .getResult();
      ldA = K;
    }

    Value ldB;
    if (rhsShape[1] != ShapedType::kDynamic) {
      ldB = constI32(rhsShape[1]);
    } else {
      ldB = arith::IndexCastOp::create(
                rewriter, loc, i32Type,
                memref::DimOp::create(rewriter, loc, originalRhs, 1))
                .getResult();
    }
    Value ldC;
    if (outputShape[1] != ShapedType::kDynamic) {
      ldC = constI32(outputShape[1]);
    } else {
      ldC = arith::IndexCastOp::create(
                rewriter, loc, i32Type,
                memref::DimOp::create(rewriter, loc, originalOutput, 1))
                .getResult();
    }

    Value alphaVal = LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                              rewriter.getF32FloatAttr(1.0));
    Value betaVal = LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                             rewriter.getF32FloatAttr(0.0));
    Value alphaPtr, betaPtr;
    if (backend == BlasBackend::RocBlas || backend == BlasBackend::CuBlas) {
      // rocBLAS/cuBLAS take alpha/beta by pointer rather than by value. Stack
      // (host) addresses are supported and are copied by the library.
      Value one = constI32(1);
      alphaPtr = LLVM::AllocaOp::create(rewriter, loc, ptrType, f32Type, one);
      betaPtr = LLVM::AllocaOp::create(rewriter, loc, ptrType, f32Type, one);
      LLVM::StoreOp::create(rewriter, loc, alphaVal, alphaPtr);
      LLVM::StoreOp::create(rewriter, loc, betaVal, betaPtr);
    } else {
      alphaPtr = alphaVal;
      betaPtr = betaVal;
    }

    Value lhsPtr =
        LLVM::ExtractValueOp::create(rewriter, loc, lhs, ArrayRef<int64_t>{1});
    Value rhsPtr =
        LLVM::ExtractValueOp::create(rewriter, loc, rhs, ArrayRef<int64_t>{1});
    Value outputPtr = LLVM::ExtractValueOp::create(rewriter, loc, output,
                                                   ArrayRef<int64_t>{1});

    ModuleOp module = matmulOp->getParentOfType<ModuleOp>();

    if (backend == BlasBackend::RocBlas) {
      emitRocBlasCall(module, rewriter, loc, i32Type, ptrType, transA, transB,
                      M, N, K, alphaPtr, lhsPtr, ldA, rhsPtr, ldB, betaPtr,
                      outputPtr, ldC);
    } else if (backend == BlasBackend::CuBlas) {
      emitCuBlasCall(module, rewriter, loc, i32Type, ptrType, transA, transB,
                     M, N, K, alphaPtr, lhsPtr, ldA, rhsPtr, ldB, betaPtr,
                     outputPtr, ldC);
    } else {
      emitCBlasCall(module, rewriter, loc, i32Type, f32Type, ptrType, order,
                    transA, transB, M, N, K, alphaPtr, lhsPtr, ldA, rhsPtr,
                    ldB, betaPtr, outputPtr, ldC);
    }

    rewriter.eraseOp(matmulOp);
    return success();
  }

private:
  void emitCBlasCall(ModuleOp module, PatternRewriter &rewriter, Location loc,
                     Type i32Type, Type f32Type, Type ptrType, Value order,
                     Value transA,
                     Value transB, Value M, Value N, Value K, Value alpha,
                     Value lhsPtr, Value ldA, Value rhsPtr, Value ldB,
                     Value beta, Value outputPtr, Value ldC) const {
    // void cblas_sgemm(CBLAS_ORDER, CBLAS_TRANSPOSE, CBLAS_TRANSPOSE,
    //                  int M, int N, int K, float alpha, const float *A,
    //                  int lda, const float *B, int ldb, float beta,
    //                  float *C, int ldc);
    LLVM::LLVMFuncOp sgemm = getOrCreateFunc(
        module, rewriter, "cblas_sgemm",
        TypeRange{i32Type, i32Type, i32Type, i32Type, i32Type, i32Type, f32Type,
                  ptrType, i32Type, ptrType, i32Type, f32Type, ptrType,
                  i32Type},
        LLVM::LLVMVoidType::get(rewriter.getContext()));

    SmallVector<Value, 14> args = {order,   transA, transB, M,      N,
                                   K,       alpha,  lhsPtr, ldA,    rhsPtr,
                                   ldB,     beta,   outputPtr, ldC};
    LLVM::CallOp::create(rewriter, loc, sgemm, args);
  }

  void emitRocBlasCall(ModuleOp module, PatternRewriter &rewriter, Location loc,
                       Type i32Type, Type ptrType, Value transA, Value transB,
                       Value M, Value N, Value K, Value alphaPtr, Value lhsPtr,
                       Value ldA, Value rhsPtr, Value ldB, Value betaPtr,
                       Value outputPtr, Value ldC) const {
    // rocblas_handle is an opaque pointer; rocblas_operation and rocblas_int
    // are 32-bit enums/integers; rocblas_status is a 32-bit enum.
    // rocblas_create_handle writes the handle through an out-parameter and
    // returns a rocblas_status.
    LLVM::LLVMFuncOp createHandle =
        getOrCreateFunc(module, rewriter, "rocblas_create_handle",
                        TypeRange{ptrType}, i32Type);
    LLVM::LLVMFuncOp sgemm = getOrCreateFunc(
        module, rewriter, "rocblas_sgemm",
        TypeRange{ptrType, i32Type, i32Type, i32Type, i32Type, i32Type, ptrType,
                  ptrType, i32Type, ptrType, i32Type, ptrType, ptrType, i32Type},
        i32Type);
    LLVM::LLVMFuncOp destroyHandle =
        getOrCreateFunc(module, rewriter, "rocblas_destroy_handle",
                        TypeRange{ptrType}, i32Type);

    // A handle is created per GEMM and destroyed right after it. The default
    // stream of a fresh rocBLAS handle is the legacy default HIP stream, which
    // is ordered with the blocking streams used by the MLIR GPU runtime.
    Value oneForHandle = LLVM::ConstantOp::create(
        rewriter, loc, i32Type, rewriter.getI32IntegerAttr(1));
    Value handleSlot =
        LLVM::AllocaOp::create(rewriter, loc, ptrType, ptrType, oneForHandle);
    LLVM::CallOp::create(rewriter, loc, TypeRange{i32Type},
                         createHandle.getSymName(), ValueRange{handleSlot});
    Value handle = LLVM::LoadOp::create(rewriter, loc, ptrType, handleSlot);

    // Run rocBLAS on an explicit stream and wait for it before returning. Each
    // MLIR GPU kernel uses its own stream, so without this the following bias
    // kernel can read the GEMM output before rocBLAS has written it.
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    LLVM::LLVMFuncOp streamCreate =
        getOrCreateFunc(module, rewriter, "mgpuStreamCreate", {}, ptrType);
    LLVM::LLVMFuncOp setStream =
        getOrCreateFunc(module, rewriter, "rocblas_set_stream",
                        TypeRange{ptrType, ptrType}, i32Type);
    LLVM::LLVMFuncOp streamSync =
        getOrCreateFunc(module, rewriter, "mgpuStreamSynchronize",
                        TypeRange{ptrType}, voidType);
    LLVM::LLVMFuncOp streamDestroy =
        getOrCreateFunc(module, rewriter, "mgpuStreamDestroy",
                        TypeRange{ptrType}, voidType);
    Value stream = LLVM::CallOp::create(rewriter, loc, TypeRange{ptrType},
                                        streamCreate.getSymName())
                       .getResult();
    LLVM::CallOp::create(rewriter, loc, TypeRange{i32Type},
                         setStream.getSymName(), ValueRange{handle, stream});

    // torch-mlir produces row-major matrices; rocBLAS is column-major.
    // Computing C_row = A_row * B_row is equivalent to
    // C_col = B_col * A_col, so swap M/N and A/B (the leading dimensions
    // move with their matrices).
    SmallVector<Value, 14> args = {handle, transA, transB, N,      M,
                                   K,      alphaPtr, rhsPtr, ldB,   lhsPtr,
                                   ldA,    betaPtr, outputPtr, ldC};
    LLVM::CallOp::create(rewriter, loc, TypeRange{i32Type}, sgemm.getSymName(),
                         args);
    // Wait for the GEMM before the generated code launches the next kernel,
    // then release the handle and stream.
    LLVM::CallOp::create(rewriter, loc, TypeRange{}, streamSync.getSymName(),
                         ValueRange{stream});
    LLVM::CallOp::create(rewriter, loc, TypeRange{}, streamDestroy.getSymName(),
                         ValueRange{stream});
    LLVM::CallOp::create(rewriter, loc, TypeRange{i32Type},
                         destroyHandle.getSymName(), ValueRange{handle});
  }

  void emitCuBlasCall(ModuleOp module, PatternRewriter &rewriter, Location loc,
                      Type i32Type, Type ptrType, Value transA, Value transB,
                      Value M, Value N, Value K, Value alphaPtr, Value lhsPtr,
                      Value ldA, Value rhsPtr, Value ldB, Value betaPtr,
                      Value outputPtr, Value ldC) const {
    // cublasHandle_t is an opaque pointer; cublasOperation_t and int are 32-bit;
    // cublasStatus_t is a 32-bit enum.
    LLVM::LLVMFuncOp createHandle =
        getOrCreateFunc(module, rewriter, "cublasCreate_v2",
                        TypeRange{ptrType}, i32Type);
    LLVM::LLVMFuncOp sgemm = getOrCreateFunc(
        module, rewriter, "cublasSgemm_v2",
        TypeRange{ptrType, i32Type, i32Type, i32Type, i32Type, i32Type, ptrType,
                  ptrType, i32Type, ptrType, i32Type, ptrType, ptrType, i32Type},
        i32Type);
    LLVM::LLVMFuncOp destroyHandle =
        getOrCreateFunc(module, rewriter, "cublasDestroy_v2",
                        TypeRange{ptrType}, i32Type);

    Value oneForHandle = LLVM::ConstantOp::create(
        rewriter, loc, i32Type, rewriter.getI32IntegerAttr(1));
    Value handleSlot =
        LLVM::AllocaOp::create(rewriter, loc, ptrType, ptrType, oneForHandle);
    LLVM::CallOp::create(rewriter, loc, TypeRange{i32Type},
                         createHandle.getSymName(), ValueRange{handleSlot});
    Value handle = LLVM::LoadOp::create(rewriter, loc, ptrType, handleSlot);

    // Run cuBLAS on an explicit stream and wait for it before returning. Each
    // MLIR GPU kernel may use its own stream, so synchronize to preserve
    // ordering with subsequent kernels reading the GEMM output.
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    LLVM::LLVMFuncOp streamCreate =
        getOrCreateFunc(module, rewriter, "mgpuStreamCreate", {}, ptrType);
    LLVM::LLVMFuncOp setStream =
        getOrCreateFunc(module, rewriter, "cublasSetStream_v2",
                        TypeRange{ptrType, ptrType}, i32Type);
    LLVM::LLVMFuncOp streamSync =
        getOrCreateFunc(module, rewriter, "mgpuStreamSynchronize",
                        TypeRange{ptrType}, voidType);
    LLVM::LLVMFuncOp streamDestroy =
        getOrCreateFunc(module, rewriter, "mgpuStreamDestroy",
                        TypeRange{ptrType}, voidType);
    Value stream = LLVM::CallOp::create(rewriter, loc, TypeRange{ptrType},
                                        streamCreate.getSymName())
                       .getResult();
    LLVM::CallOp::create(rewriter, loc, TypeRange{i32Type},
                         setStream.getSymName(), ValueRange{handle, stream});

    // torch-mlir produces row-major matrices; cuBLAS is column-major.
    // Computing C_row = A_row * B_row is equivalent to
    // C_col = B_col * A_col, so swap M/N and A/B (leading dimensions move
    // with their matrices).
    SmallVector<Value, 14> args = {handle, transA, transB, N,      M,
                                   K,      alphaPtr, rhsPtr, ldB,   lhsPtr,
                                   ldA,    betaPtr, outputPtr, ldC};
    LLVM::CallOp::create(rewriter, loc, TypeRange{i32Type}, sgemm.getSymName(),
                         args);
    LLVM::CallOp::create(rewriter, loc, TypeRange{}, streamSync.getSymName(),
                         ValueRange{stream});
    LLVM::CallOp::create(rewriter, loc, TypeRange{}, streamDestroy.getSymName(),
                         ValueRange{stream});
    LLVM::CallOp::create(rewriter, loc, TypeRange{i32Type},
                         destroyHandle.getSymName(), ValueRange{handle});
  }

  BlasBackend backend;
};

} // namespace

static LogicalResult runConvertMatmulToBlas(Operation *op,
                                            BlasBackend backend) {
  auto &context = *op->getContext();
  ConversionTarget target(context);

  target.addLegalDialect<func::FuncDialect, LLVM::LLVMDialect,
                         memref::MemRefDialect, arith::ArithDialect>();
  target.addIllegalOp<linalg::MatmulOp>();

  RewritePatternSet patterns(&context);
  LLVMTypeConverter typeConverter(&context);
  patterns.add<MatmulOpToBlasLibraryCall>(patterns.getContext(), typeConverter,
                                          backend);

  if (failed(applyPartialConversion(op, target, std::move(patterns)))) {
    op->emitError() << "matmul to BLAS library call conversion failed";
    return failure();
  }
  return success();
}

void ConvertMatmulToBlasLibraryCallPass::runOnOperation() {
  if (failed(runConvertMatmulToBlas(getOperation(), BlasBackend::CBlas)))
    signalPassFailure();
}

void ConvertMatmulToRocBlasLibraryCallPass::runOnOperation() {
  if (failed(runConvertMatmulToBlas(getOperation(), BlasBackend::RocBlas)))
    signalPassFailure();
}

void ConvertMatmulToCuBlasLibraryCallPass::runOnOperation() {
  if (failed(runConvertMatmulToBlas(getOperation(), BlasBackend::CuBlas)))
    signalPassFailure();
}

} // namespace gbite
} // namespace mlir
