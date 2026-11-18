#pragma once

#include "mlir/Bindings/Python/NanobindAdaptors.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"

#include <unordered_set>

namespace nb = nanobind;

#ifdef GBITE_CUDA_RUNTIME
#include <cuda_runtime_api.h>
#define GBITE_DEV(name) cuda##name
#define GBITE_DEVICE_TYPE nb::device::cuda::value
#elif defined(GBITE_ROCM_RUNTIME)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime_api.h>
#define GBITE_DEV(name) hip##name
#define GBITE_DEVICE_TYPE nb::device::rocm::value
#endif

#ifdef GBITE_CUDA_RUNTIME
#define GBITE_MEMCPY_KIND cudaMemcpyDefault
#else
#define GBITE_MEMCPY_KIND hipMemcpyDefault
#endif

namespace gbite {
namespace runtime {

struct GbiteTensor {
  int rank = 0;
  uint8_t code = 0; // nb::dlpack::dtype_code
  uint8_t bits = 0; // storage bits per element

  GbiteTensor() = default;
  GbiteTensor(int rank, uint8_t code, uint8_t bits)
      : rank(rank), code(code), bits(bits) {}

  size_t elemBytes() const { return bits / 8; }
  nb::dlpack::dtype dlpack() const { return {code, bits, 1}; }
};

// (name, ins, outs)
using FuncSignature =
    std::tuple<std::string, std::vector<GbiteTensor>, std::vector<GbiteTensor>>;

inline void devCheck(int rc, const char *what) {
  if (rc != 0)
    throw std::runtime_error(std::string(what) + " failed, device error " +
                             std::to_string(rc));
}

// Target of `call @__gbite_register_once` emitted by register-gpu-host-memory.
// Model globals keep a fixed address, so pin each range exactly once.
inline void registerOnce(void *ptr, uint64_t bytes) {
  static std::mutex mu;
  static std::unordered_set<void *> seen;
  std::lock_guard<std::mutex> g(mu);
  if (seen.insert(ptr).second)
    GBITE_DEV(HostRegister)(ptr, static_cast<size_t>(bytes), 0);
}

inline std::string dtypeString(const GbiteTensor &t) {
  using Code = nb::dlpack::dtype_code;
  switch ((Code)t.code) {
  case Code::Bool:
    return "bool";
  case Code::Int:
    return "int" + std::to_string(t.bits);
  case Code::UInt:
    return "uint" + std::to_string(t.bits);
  case Code::Bfloat:
    return "bfloat" + std::to_string(t.bits);
  case Code::Float:
    return "float" + std::to_string(t.bits);
  default:
    return "dtype(" + std::to_string(t.code) + ")";
  }
}

struct DeviceScratch {
  std::vector<void *> bufs;
  ~DeviceScratch() {
    for (void *p : bufs)
      GBITE_DEV(Free)(p);
  }
};

class RuntimeEngine {
private:
  std::unique_ptr<mlir::ExecutionEngine> m_Engine;
  void (*fn_)(void **) = nullptr; // taken from BladeDISC RAL Layer
  std::vector<GbiteTensor> m_Ins, m_Outs;
  size_t m_ResultWords = 0;

private:
public:
  RuntimeEngine(std::unique_ptr<mlir::ExecutionEngine> engine,
                const std::string &funcName, std::vector<GbiteTensor> ins,
                std::vector<GbiteTensor> outs);

  nb::object run(nb::args args);
};

} // namespace runtime
} // namespace gbite
