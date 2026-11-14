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

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})

nanobind_add_module(gbite_mlir gBite/bindings.cpp)

target_link_libraries(gbite_mlir PRIVATE
    MLIRIR
    MLIRParser
    MLIRBytecodeWriter
    MLIRPass
    MLIRTransforms
    MLIRSupport
    MLIRFuncDialect
    MLIRLinalgDialect
    MLIRLinalgTransforms
    MLIRTensorDialect
    MLIRArithDialect
    MLIRMathDialect
    MLIRSCFDialect
)

install(TARGETS gbite_mlir LIBRARY DESTINATION gBite)
