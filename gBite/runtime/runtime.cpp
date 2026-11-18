#include "runtime.hpp"

namespace gbite {
namespace runtime {

RuntimeEngine::RuntimeEngine(std::unique_ptr<mlir::ExecutionEngine> engine,
                             const std::string &funcName,
                             std::vector<GbiteTensor> ins,
                             std::vector<GbiteTensor> outs)
    : m_Engine(std::move(engine)), m_Ins(std::move(ins)),
      m_Outs(std::move(outs)) {

  auto func = m_Engine->lookupPacked("_mlir_ciface_" + funcName);
  if (!func) {
    throw std::runtime_error("entry point not found: " +
                             llvm::toString(func.takeError()));
  }

  fn_ = *func;

  for (const auto &o : m_Outs) {
    // Memref struct
    // { ptr allocated, ptr aligned, i64 offset, [rank x i64] sizes, [rank x
    // i64] strides } 1 + 1 + 1 + rank + rank
    m_ResultWords += 3 + (2 * o.rank);
  }
}

nb::object RuntimeEngine::run(nb::args args) {
  if (args.size() != m_Ins.size())
    throw nb::value_error(("expected " + std::to_string(m_Ins.size()) +
                           " inputs, got " + std::to_string(args.size())).c_str());

  std::vector<nb::ndarray<>> keep; // hold DLPack Refs until after call
  std::vector<std::vector<int64_t>> descs(m_Ins.size());
  DeviceScratch scratch;
  int deviceId = 0;

  for (size_t i = 0; i < m_Ins.size(); ++i) {
    keep.push_back(nb::cast<nb::ndarray<>>(args[i]));
    const auto &a = keep.back();
    const GbiteTensor &tensor = m_Ins[i];
    const int rank = tensor.rank;

    if ((int)a.ndim() != rank) {
      throw nb::value_error(("input " + std::to_string(i) + ": expected rank " +
                             std::to_string(rank)).c_str());
    }

    if (a.dtype().code != tensor.code || a.dtype().bits != tensor.bits)
      throw nb::value_error(("input " + std::to_string(i) +
                             ": expected dtype " + dtypeString(tensor)).c_str());

    std::vector<int64_t> strides(rank);
    int64_t acc = 1;
    for (int d = rank - 1; d >= 0; --d) {
      strides[d] = acc;
      if (a.shape(d) != 1 && a.stride(d) != acc)
        throw nb::value_error(("input " + std::to_string(i) +
                               " must be contiguous (call .contiguous())").c_str());
      acc *= (int64_t)a.shape(d);
    }

    void *ptr = a.data();
    if (a.device_type() == nb::device::cpu::value) {
      void *dev = nullptr;
      size_t bytes = (size_t)acc * tensor.elemBytes();
      devCheck(GBITE_DEV(Malloc)(&dev, bytes ? bytes : 1), "device malloc");
      scratch.bufs.push_back(dev);
      devCheck(GBITE_DEV(Memcpy)(dev, ptr, bytes, GBITE_MEMCPY_KIND),
               "H2D copy");
      ptr = dev;
    } else if (a.device_type() == GBITE_DEVICE_TYPE) {
      deviceId = a.device_id();
    } else {
      throw nb::value_error("inputs found on different devices.");
    }

    // Build memref
    auto &memref = descs[i];
    memref.push_back(reinterpret_cast<int64_t>(ptr)); // allocated
    memref.push_back(reinterpret_cast<int64_t>(ptr)); // aligned
    memref.push_back(0);                              // offset
    for (int d = 0; d < rank; ++d)
      memref.push_back((int64_t)a.shape(d));
    for (int d = 0; d < rank; ++d)
      memref.push_back(strides[d]);
  }

  // Result struct = outputs descriptors back to back (all 8-byte fields,
  // so layout is just the concatenation).
  std::vector<int64_t> result(m_ResultWords, 0);
  void *resultPtr = result.data();
  std::vector<void *> descPtrs(descs.size());
  std::vector<void *> argv;
  if (!m_Outs.empty())
    argv.push_back(&resultPtr);
  for (size_t i = 0; i < descs.size(); ++i) {
    descPtrs[i] = descs[i].data();
    argv.push_back(&descPtrs[i]);
  }

  devCheck(GBITE_DEV(DeviceSynchronize)(), "pre-run sync");
  {
    nb::gil_scoped_release release;
    fn_(argv.data());
    devCheck(GBITE_DEV(DeviceSynchronize)(), "post-run sync");
  }

  std::vector<nb::object> outObjs;
  size_t word = 0;
  for (const auto &o : m_Outs) {
    const int rank = o.rank;
    const int64_t *w = result.data() + word;
    word += 3 + 2 * rank;

    std::vector<size_t> shape(rank);
    std::vector<int64_t> strides(rank);
    int64_t numel = 1;
    for (int d = 0; d < rank; ++d) {
      shape[d] = (size_t)w[3 + d];
      numel *= w[3 + d];
    }
    int64_t acc = 1;
    for (int d = rank - 1; d >= 0; --d) {
      strides[d] = acc;
      acc *= (int64_t)shape[d];
    }

    const size_t esize = o.elemBytes();
    const size_t bytes = (size_t)numel * esize;
    const char *src = reinterpret_cast<const char *>(w[1]) + w[2] * esize;

    void *dev = nullptr;
    devCheck(GBITE_DEV(Malloc)(&dev, bytes ? bytes : 1), "output malloc");
    if (bytes)
      devCheck(GBITE_DEV(Memcpy)(dev, src, bytes, GBITE_MEMCPY_KIND),
               "D2D copy");

    nb::capsule owner(dev, [](void *p) noexcept { GBITE_DEV(Free)(p); });
    nb::ndarray<nb::pytorch> arr(dev, (size_t)rank, shape.data(), owner,
                                 strides.data(), o.dlpack(), GBITE_DEVICE_TYPE,
                                 deviceId);
    outObjs.push_back(nb::cast(std::move(arr)));
  }

  if (outObjs.size() == 1)
    return outObjs[0];
  nb::list l;
  for (auto &o : outObjs)
    l.append(o);
  return nb::steal<nb::object>(PyList_AsTuple(l.ptr()));
}

} // namespace runtime
} // namespace gbite
