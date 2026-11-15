#pragma once

#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

class RocmKernel {
private:
  std::unique_ptr<mlir::MLIRContext> context_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  std::unique_ptr<mlir::ExecutionEngine> engine_;

public:
  RocmKernel(const std::string &mlirText, const std::string &target,
             const std::string &chip, const std::string &runtimeLibPath);

  void run2D(const std::string &funcName,
             nb::ndarray<float, nb::ndim<2>, nb::c_contig> lhs,
             nb::ndarray<float, nb::ndim<2>, nb::c_contig> rhs,
             nb::ndarray<float, nb::ndim<2>, nb::c_contig> out);
};
