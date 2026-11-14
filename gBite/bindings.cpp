#include "mlir/Bindings/Python/NanobindAdaptors.h"

namespace nb = nanobind;

NB_MODULE(gbite_mlir, m) {
    m.doc() = "Kero Engine for compilation and optimization of db IR";
}

