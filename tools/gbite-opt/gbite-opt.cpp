#include "mlir/IR/Dialect.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

// void registerTorchMLIRDialects(DialectRegistry &registry) {
// }

void registerTorchToLLVMDialects(mlir::DialectRegistry &registry) {
    mlir::registerAllDialects(registry);
}

// void registerTorchMLIRPasses() {}
void registerTorchToLLVMPasses() { mlir::registerAllPasses(); }

// void registerOptimizationPasses() {}

int main(int argc, char** argv) {
    mlir::DialectRegistry registry;

    // Dialects required by all levels of IRs
    // registerTorchMLIRDialects(registry);
    registerTorchToLLVMDialects(registry);

    // Passes used by MLIR and Torch-mlir
    // registerTorchMLIRPasses();
    registerTorchToLLVMPasses();
    // registerOptimizationPasses(registry);

    mlir::registerAllExtensions(registry);

    return mlir::asMainReturnCode(mlir::MlirOptMain(
        argc, argv, "gBite modular optimizer driver\n", registry
    ));
}
