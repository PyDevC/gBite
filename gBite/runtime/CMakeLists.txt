find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(gbite_runtime runtime.cpp)

target_link_libraries(gbite_runtime PRIVATE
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

mlir_check_all_link_libraries(gbite_runtime)
install(TARGETS gbite_runtime LIBRARY DESTINATION gBite)
