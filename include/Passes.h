#ifndef CONVERSION_PASSES_H_
#define CONVERSION_PASSES_H_

#include "Conversion/ConvertMatmulToBlas.h"

namespace mlir {
namespace gbite {

void registerLinalgOptimPasses();

} // namespace gbite
} // namespace mlir

#endif // CONVERSION_PASSES_H_
