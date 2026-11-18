find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

get_property(dialect_libs     GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs  GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(extension_libs   GLOBAL PROPERTY MLIR_EXTENSION_LIBS)
get_property(translation_libs GLOBAL PROPERTY MLIR_TRANSLATION_LIBS)


set(GBITE_GPU_RUNTIME "rocm" CACHE STRING "GPU runtime used by gbite_runtime (rocm or cuda)")
set_property(CACHE GBITE_GPU_RUNTIME PROPERTY STRINGS rocm cuda)
if(GBITE_GPU_RUNTIME STREQUAL "cuda")
  set(_gbite_codegen_lib NVPTXCodeGen)
  set(_gbite_target_lib MLIRNVVMTarget)
else()
  set(_gbite_codegen_lib AMDGPUCodeGen)
  set(_gbite_target_lib MLIRROCDLTarget)
endif()

set(GBITE_ROCM_ROOT "$ENV{ROCM_PATH}" CACHE PATH "ROCm install root")
if(NOT GBITE_ROCM_ROOT)
  set(GBITE_ROCM_ROOT "$ENV{ROCM_PATH}" CACHE PATH "ROCm install root" FORCE)
endif()
if(NOT GBITE_ROCM_ROOT)
  set(GBITE_ROCM_ROOT /opt/rocm)
endif()
get_filename_component(_gbite_llvm_lib "${MLIR_DIR}/../.." ABSOLUTE)

if(GBITE_GPU_RUNTIME STREQUAL "cuda")
  find_library(GBITE_MLIR_RUNTIME_LIB mlir_cuda_runtime
    HINTS "${_gbite_llvm_lib}" "${LLVM_LIBRARY_DIR}" REQUIRED)
  find_package(CUDAToolkit REQUIRED)
  if(NOT TARGET CUDA::cublas)
    message(FATAL_ERROR "CUDA::cublas not found; cuBLAS is required for CUDA BLAS support")
  endif()
  set(GBITE_DEVICE_LIB_PATH "")
  set(GBITE_ROCBLAS_LIB_PATH "")
  if(NOT GBITE_CUBLAS_LIB_PATH)
    get_target_property(_gbite_cublas_loc CUDA::cublas IMPORTED_LOCATION)
    if(NOT _gbite_cublas_loc)
      get_target_property(_gbite_cublas_loc CUDA::cublas IMPORTED_LOCATION_RELEASE)
    endif()
    if(NOT _gbite_cublas_loc)
      get_target_property(_gbite_cublas_loc CUDA::cublas IMPORTED_LOCATION_RELWITHDEBINFO)
    endif()
    if(NOT _gbite_cublas_loc)
      find_library(_gbite_cublas_loc cublas HINTS ${CUDAToolkit_LIBRARY_DIR})
    endif()
    if(_gbite_cublas_loc)
      set(GBITE_CUBLAS_LIB_PATH "${_gbite_cublas_loc}" CACHE FILEPATH "Path to libcublas")
    endif()
  endif()
  if(NOT GBITE_CUBLAS_LIB_PATH)
    set(GBITE_CUBLAS_LIB_PATH "libcublas.so")
  endif()
else()
  find_library(GBITE_MLIR_RUNTIME_LIB mlir_rocm_runtime
    HINTS "${_gbite_llvm_lib}" "${LLVM_LIBRARY_DIR}" REQUIRED)
  find_package(hip CONFIG REQUIRED HINTS "${GBITE_ROCM_ROOT}")
  get_filename_component(GBITE_ROCM_ROOT "${hip_DIR}/../../.." ABSOLUTE)
  if(GBITE_ROCBLAS_LIB_PATH AND
     NOT GBITE_ROCBLAS_LIB_PATH MATCHES "^${GBITE_ROCM_ROOT}/")
    unset(GBITE_ROCBLAS_LIB_PATH CACHE)
  endif()
  find_library(GBITE_ROCBLAS_LIB_PATH rocblas
    HINTS "${GBITE_ROCM_ROOT}/lib" REQUIRED)
  set(GBITE_CUBLAS_LIB_PATH "")
endif()

nanobind_add_module(gbite_runtime compile.cpp runtime.cpp)
target_compile_definitions(gbite_runtime PRIVATE
  GBITE_MLIR_RUNTIME_LIB="${GBITE_MLIR_RUNTIME_LIB}"
  GBITE_ROCBLAS_LIB="${GBITE_ROCBLAS_LIB_PATH}"
  GBITE_CUBLAS_LIB="${GBITE_CUBLAS_LIB_PATH}")
if(GBITE_GPU_RUNTIME STREQUAL "cuda")
  target_compile_definitions(gbite_runtime PRIVATE GBITE_CUDA_RUNTIME)
  target_link_libraries(gbite_runtime PRIVATE CUDA::cudart)
else()
  target_compile_definitions(gbite_runtime PRIVATE
    GBITE_ROCM_RUNTIME GBITE_DEVICE_LIB="$<TARGET_FILE:hip::amdhip64>")
  target_link_libraries(gbite_runtime PRIVATE hip::host)
endif()
llvm_map_components_to_libnames(llvm_libs
  support
  core
  native
  codegen
  target
  mc
  passes
  asmparser
  ${_gbite_codegen_lib}
)

target_link_libraries(gbite_runtime PRIVATE
    ConvertMatMulToBlas
    GpuHostMemory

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
    ${_gbite_target_lib}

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
