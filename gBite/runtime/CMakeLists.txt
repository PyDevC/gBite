find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

get_property(dialect_libs     GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs  GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs   GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
get_property(translation_libs GLOBAL PROPERTY MLIR_TRANSLATION_LIBS)


nanobind_add_module(gbite_runtime compile.cpp)
llvm_map_components_to_libnames(llvm_libs
  support
  core
  native
  codegen
  target
  mc
  passes
  asmparser
  AMDGPUCodeGen
)

target_link_libraries(gbite_runtime PRIVATE
    ${dialect_libs}
    ${conversion_libs}
    ${extension_libs}
    ${translation_libs}
    ${llvm_libs}

    MLIRIR
    MLIRPass
    MLIRTransforms
    MLIRParser
    MLIRExecutionEngine
    MLIRExecutionEngineUtils
    MLIRTargetLLVMIRExport
    MLIRROCDLTarget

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
