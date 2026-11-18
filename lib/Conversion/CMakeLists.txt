add_mlir_library(ConvertMatMulToBlas
    PARTIAL_SOURCES_INTENDED
    ConvertMatmulToBlas.cpp

    ADDITIONAL_HEADER_DIRS
    ${PROJECT_SOURCE_DIR}/lib/Conversion/

    LINK_LIBS PUBLIC
    MLIRIR
    MLIRFuncDialect
    MLIRLinalgDialect
    MLIRPass
)

# Linked into the nanobind extension (a shared object), so the archive must
# contain position-independent code. add_mlir_library also creates an object
# library that holds the actual .o files.
set_target_properties(ConvertMatMulToBlas PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(TARGET obj.ConvertMatMulToBlas)
  set_target_properties(obj.ConvertMatMulToBlas PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

add_mlir_library(GpuHostMemory
    PARTIAL_SOURCES_INTENDED
    RegisterGpuHostMemory.cpp

    ADDITIONAL_HEADER_DIRS
    ${PROJECT_SOURCE_DIR}/lib/Conversion/

    LINK_LIBS PUBLIC
    MLIRIR
    MLIRArithDialect
    MLIRFuncDialect
    MLIRGPUDialect
    MLIRLLVMDialect
    MLIRMemRefDialect
    MLIRPass
)

set_target_properties(GpuHostMemory PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(TARGET obj.GpuHostMemory)
  set_target_properties(obj.GpuHostMemory PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
