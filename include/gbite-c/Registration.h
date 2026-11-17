#ifndef GBITE_C_REGISTRATION_H_
#define GBITE_C_REGISTRATION_H_

#include "mlir-c/IR.h"
#include "mlir-c/Support.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_CAPI_EXPORTED void GbiteRegisterAllPasses(void);

#ifdef __cplusplus
}
#endif

#endif // GBITE_C_REGISTRATION_H_
