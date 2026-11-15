cmake_minimum_required(VERSION 3.20)
project(gBite LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

get_property(MLIR_DIALECT_LIBS GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(MLIR_CONVERSION_LIBS GLOBAL PROPERTY MLIR_CONVERSION_LIBS)

set(TORCH_MLIR_DIR "/home/pydevc/work/contrib/torch-mlir" CACHE PATH "Path to torch-mlir source")
set(TORCH_MLIR_BUILD_DIR "${TORCH_MLIR_DIR}/build" CACHE PATH "Path to torch-mlir build")

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS} ${TORCH_MLIR_BUILD_DIR}/include ${TORCH_MLIR_DIR}/include)
link_directories({LLVM_LIBRARY_DIRS} ${TORCH_MLIR_BUILD_DIR}/lib)
add_definitions(${LLVM_DEFINITIONS})

nanobind_add_module(gbite_mlir 
    gBite/bindings.cpp
    gBite/_kernel/kernel.cpp
)

llvm_map_components_to_libnames(LLVM_JIT_LIBS
    native
    orcjit
    executionengine
    support
    core
)

file(GLOB TORCH_MLIR_LIBS "${TORCH_MLIR_BUILD_DIR}/lib/*.a")

target_link_libraries(gbite_mlir PRIVATE
    -Wl,--start-group
    ${TORCH_MLIR_LIBS}
    ${MLIR_DIALECT_LIBS}
    ${MLIR_CONVERSION_LIBS}
    MLIRRegisterAllPasses
    MLIRRegisterAllDialects
    MLIRRegisterAllExtensions
    MLIRMathTransforms
    MLIRGPUTransforms
    MLIRNVVMTarget
    MLIRROCDLTarget
    MLIRExecutionEngine
    MLIRToLLVMIRTranslationRegistration
    MLIRGPUToLLVMIRTranslation
    MLIRBuiltinToLLVMIRTranslation
    MLIRLLVMToLLVMIRTranslation
    MLIRNVVMToLLVMIRTranslation
    MLIRROCDLToLLVMIRTranslation
    MLIRCAPIIR
    MLIRIR
    MLIRParser
    MLIRBytecodeWriter
    MLIRPass
    MLIRTransforms
    MLIRSupport
    -Wl,--end-group

    ${LLVM_JIT_LIBS}
)

install(TARGETS gbite_mlir LIBRARY DESTINATION gBite)
