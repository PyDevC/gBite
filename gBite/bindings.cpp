#include "_kernel/kernel.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;

NB_MODULE(gbite_mlir, m) {
  m.doc() = "gBite lowering and compilation.";

  nb::class_<RocmKernel>(m, "RocmKernel")
      .def(nb::init<const std::string &, const std::string &,
                    const std::string &, const std::string &>(),
           nb::arg("mlir_text"), nb::arg("target") = "rocm",
           nb::arg("chip") = "gfx1101", nb::arg("runtime_lib") = "")
      .def("run_2d", &RocmKernel::run2D, nb::arg("func_name"), nb::arg("lhs"),
           nb::arg("rhs"), nb::arg("out"));
}
