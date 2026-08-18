add_llvm_executable(gbite-opt gbite-opt.cpp)
llvm_update_compile_flags(gbite-opt)

target_link_libraries(gbite-opt PRIVATE
    ${MLIR_DIALECT_LIBS}
    ${MLIR_CONVERSION_LIBS}

    MLIRIR
    MLIRPass
    MLIROptLib
    MLIRTransforms

    # registered dialects and passes
    MLIRRegisterAllDialects
    MLIRRegisterAllExtensions
    MLIRRegisterAllPasses

    # register all torch-mlir dialects and passes
    TorchMLIRInitAll
    TorchMLIRTorchDialect
    TorchMLIRTorchPasses
    StablehloRegister
)

mlir_check_all_link_libraries(gbite-opt)
