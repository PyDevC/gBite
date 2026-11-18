from __future__ import annotations

_DTYPES: dict[str, tuple[str, int, int]] = {
    "f32": ("float", 4, 0),
    "f64": ("double", 8, 1),
    "i64": ("int64_t", 8, 2),
    "i32": ("int32_t", 4, 3),
    "i16": ("int16_t", 2, 4),
    "i8": ("int8_t", 1, 5),
    "i1": ("int8_t", 1, 6),
}

MAX_RANK = 4

_PRELUDE = r"""
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

// Device runtime APIs. The enum values for memcpy kinds are identical for
// CUDA and HIP: 1 = HostToDevice, 2 = DeviceToHost, 4 = Default (auto).
#ifdef GBITE_CUDA_RUNTIME
extern "C" int cudaMalloc(void **ptr, size_t size);
extern "C" int cudaMemcpy(void *dst, const void *src, size_t size, int kind);
extern "C" int cudaFree(void *ptr);
extern "C" int cudaHostRegister(void *ptr, size_t size, unsigned int flags);
#define GBITE_DEV_MALLOC cudaMalloc
#define GBITE_DEV_MEMCPY cudaMemcpy
#define GBITE_DEV_FREE cudaFree
#else
extern "C" int hipMalloc(void **ptr, size_t size);
extern "C" int hipMemcpy(void *dst, const void *src, size_t size, int kind);
extern "C" int hipFree(void *ptr);
extern "C" int hipHostRegister(void *ptr, size_t size, unsigned int flags);
#define GBITE_DEV_MALLOC hipMalloc
#define GBITE_DEV_MEMCPY hipMemcpy
#define GBITE_DEV_FREE hipFree
#endif
#define GBITE_MEMCPY_DEFAULT 4

// Model globals stay at a fixed address for the lifetime of this shared
// library. Register each one once instead of on every compiled-function call.
extern "C" void __gbite_register_once(void *ptr, uint64_t sizeBytes) {
  static std::unordered_set<void *> registered;
  if (!registered.insert(ptr).second)
    return;
#ifdef GBITE_CUDA_RUNTIME
  cudaHostRegister(ptr, static_cast<size_t>(sizeBytes), 0);
#else
  hipHostRegister(ptr, static_cast<size_t>(sizeBytes), 0);
#endif
}

// Mirrors mlir::MemRefDescriptor: {allocated, aligned, offset, sizes, strides}.
template <typename T, int N> struct GBiteMemRef {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[N];
  int64_t strides[N];
};

// Fixed, simple ABI between Python and the shim. Rank <= 4 is enough for the
// BERT-style models we target; no dynamic descriptor format is needed.
extern "C" struct GBiteTensor {
  void *data;                 // host pointer
  int64_t sizes[MAX_RANK];
  int64_t strides[MAX_RANK];
  int32_t rank;
  int32_t dtype;
  int32_t element_size;
};
""".replace("MAX_RANK", str(MAX_RANK))


def dtype_code(dtype: str) -> int:
    """Numeric dtype tag used by the generated GBiteTensor struct."""
    return _dtype(dtype)[2]


def _dtype(dtype: str) -> tuple[str, int, int]:
    if dtype not in _DTYPES:
        raise ValueError(f"unsupported element type in generated shim: {dtype!r}")
    return _DTYPES[dtype]


def _memref_type(rank: int, dtype: str) -> str:
    ctype, _, _ = _dtype(dtype)
    if rank < 1 or rank > MAX_RANK:
        raise ValueError(f"unsupported rank {rank} in generated shim")
    return f"GBiteMemRef<{ctype}, {rank}>"


def generate_shim_source(
    func_name: str,
    inputs: list[tuple[int, str]],
    outputs: list[tuple[int, str]],
) -> str:
    """Return C++ source for the runtime shim of one model function."""
    lines = [_PRELUDE]

    lines.append(f"struct GBiteResult_{func_name} {{")
    for idx, (rank, dtype) in enumerate(outputs):
        lines.append(f"  {_memref_type(rank, dtype)} result{idx};")
    lines.append("};")

    ciface_args = []
    if outputs:
        ciface_args.append(f"GBiteResult_{func_name} *result")
    for idx, (rank, dtype) in enumerate(inputs):
        ciface_args.append(f"{_memref_type(rank, dtype)} *in{idx}")
    lines.append(
        "extern \"C\" void _mlir_ciface_"
        + func_name
        + "("
        + ", ".join(ciface_args)
        + ");"
    )

    lines.append(
        f"extern \"C\" void gbite_run_{func_name}("
        "GBiteTensor *inputs, int32_t ninputs, "
        "GBiteTensor *outputs, int32_t noutputs) {"
    )
    lines.append("  (void)ninputs;")
    lines.append("  (void)noutputs;")
    lines.append("  auto gb_t0 = std::chrono::steady_clock::now();")

    for idx, (rank, dtype) in enumerate(inputs):
        ctype, elem_size, code = _dtype(dtype)
        lines.append(f"  // input {idx}: {dtype}, rank {rank}")
        lines.append(f"  void *dev_in{idx} = nullptr;")
        lines.append(f"  uint64_t bytes_in{idx} = {elem_size};")
        lines.append(f"  for (int d = 0; d < inputs[{idx}].rank; ++d)")
        lines.append(
            f"    bytes_in{idx} *= static_cast<uint64_t>(inputs[{idx}].sizes[d]);"
        )
        lines.append(
            f"  GBITE_DEV_MALLOC(&dev_in{idx}, bytes_in{idx});"
        )
        lines.append(
            f"  GBITE_DEV_MEMCPY(dev_in{idx}, inputs[{idx}].data, "
            f"bytes_in{idx}, GBITE_MEMCPY_DEFAULT);"
        )
        lines.append(f"  {_memref_type(rank, dtype)} desc_in{idx};")
        lines.append(f"  desc_in{idx}.allocated = ({ctype} *)dev_in{idx};")
        lines.append(f"  desc_in{idx}.aligned = ({ctype} *)dev_in{idx};")
        lines.append(f"  desc_in{idx}.offset = 0;")
        lines.append(f"  for (int d = 0; d < {rank}; ++d) {{")
        lines.append(f"    desc_in{idx}.sizes[d] = inputs[{idx}].sizes[d];")
        lines.append(f"    desc_in{idx}.strides[d] = inputs[{idx}].strides[d];")
        lines.append("  }")

    lines.append("  auto gb_t1 = std::chrono::steady_clock::now();")
    call_args = []
    if outputs:
        call_args.append("&result")
    call_args += [f"&desc_in{i}" for i in range(len(inputs))]
    if outputs:
        lines.append(f"  GBiteResult_{func_name} result;")
        lines.append(f"  std::memset(&result, 0, sizeof(result));")
    lines.append(f"  _mlir_ciface_{func_name}({', '.join(call_args)});")

    lines.append("  auto gb_t2 = std::chrono::steady_clock::now();")
    for idx, (rank, dtype) in enumerate(outputs):
        ctype, elem_size, code = _dtype(dtype)
        lines.append(f"  // output {idx}: {dtype}, rank {rank}")
        lines.append(f"  uint64_t bytes_out{idx} = {elem_size};")
        lines.append(f"  for (int d = 0; d < outputs[{idx}].rank; ++d)")
        lines.append(
            f"    bytes_out{idx} *= static_cast<uint64_t>(outputs[{idx}].sizes[d]);"
        )
        lines.append(
            f"  {ctype} *src{idx} = result.result{idx}.aligned "
            f"+ result.result{idx}.offset;"
        )
        lines.append(
            f"  GBITE_DEV_MEMCPY(outputs[{idx}].data, src{idx}, "
            f"bytes_out{idx}, GBITE_MEMCPY_DEFAULT);"
        )

    for idx in range(len(inputs)):
        lines.append(f"  GBITE_DEV_FREE(dev_in{idx});")

    lines.append("  auto gb_t3 = std::chrono::steady_clock::now();")
    lines.append('  if (std::getenv("GBITE_TIMING")) {')
    lines.append('    auto us = [](auto a, auto b) {')
    lines.append(
        "      return std::chrono::duration<double, std::micro>(b - a).count();"
    )
    lines.append("    };")
    lines.append(
        '    std::fprintf(stderr, "GBITE_TIME h2d=%.0f model=%.0f d2h=%.0f free=%.0f us\\n",'
    )
    lines.append(
        "                 us(gb_t0, gb_t1), us(gb_t1, gb_t2), us(gb_t2, gb_t3), 0.0);"
    )
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"
