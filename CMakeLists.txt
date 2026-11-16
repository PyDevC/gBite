cmake_minimum_required(VERSION 3.20)

project(gBiteRunner LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)

find_package(MLIR REQUIRED CONFIG)

set(TORCH_MLIR_DIR "${PROJECT_SOURCE_DIR}/externals/torch-mlir"
    CACHE PATH "Path to the vendored torch-mlir checkout")

set(TORCH_MLIR_OUT_OF_TREE_BUILD ON)

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
message(STATUS "Using TorchMLIR from: ${TORCH_MLIR_DIR}")

set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")

include(AddLLVM)
include(TableGen)
include(AddMLIR)
include(AddMLIRPython)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)

add_subdirectory(${TORCH_MLIR_DIR} ${CMAKE_BINARY_DIR}/externals/torch-mlir EXCLUDE_FROM_ALL)

add_subdirectory(tools)
# add_subdirectory(lib)
add_subdirectory(gBite/runtime)  # needed for bindings
