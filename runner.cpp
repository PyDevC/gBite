#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <hip/hip_runtime.h>
#include <link.h>
#include <string_view>
#include <unordered_map>

#define HIP_CHECK(expr)                                                        \
  do {                                                                         \
    hipError_t err = (expr);                                                   \
    if (err != hipSuccess) {                                                   \
      fprintf(stderr, "[gBite] HIP error %d (%s) at %s:%d\n", err,             \
              hipGetErrorString(err), __FILE__, __LINE__);                     \
      abort();                                                                 \
    }                                                                          \
  } while (0)

// 1. Back MLIR host allocations (malloc/free) with GPU-accessible pinned memory
extern "C" void *malloc(size_t size) {
  if (size == 0)
    size = 1;
  void *ptr = nullptr;
  hipError_t err = hipHostMalloc(&ptr, size, hipHostMallocDefault);
  if (err != hipSuccess) {
    fprintf(stderr, "[gBite] hipHostMalloc(%zu) failed: %s\n", size,
            hipGetErrorString(err));
    return nullptr;
  }
  return ptr;
}

extern "C" void free(void *ptr) {
  if (ptr) {
    (void)hipHostFree(ptr);
  }
}

// 2. Pin bert_model.so's non-executable PT_LOAD segments (.rodata/.data/.bss)
static int register_rodata_cb(struct dl_phdr_info *info, size_t /*size*/,
                              void *target_addr) {
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr) &phdr = info->dlpi_phdr[i];
    if (phdr.p_type != PT_LOAD)
      continue;
    uintptr_t seg_start = info->dlpi_addr + phdr.p_vaddr;
    uintptr_t seg_end = seg_start + phdr.p_memsz;
    if (reinterpret_cast<uintptr_t>(target_addr) >= seg_start &&
        reinterpret_cast<uintptr_t>(target_addr) < seg_end) {
      for (int j = 0; j < info->dlpi_phnum; ++j) {
        const ElfW(Phdr) &seg = info->dlpi_phdr[j];
        if (seg.p_type == PT_LOAD && seg.p_memsz > 0 && !(seg.p_flags & PF_X)) {
          void *addr = reinterpret_cast<void *>(info->dlpi_addr + seg.p_vaddr);
          (void)hipHostRegister(addr, seg.p_memsz, hipHostRegisterDefault);
        }
      }
      return 1;
    }
  }
  return 0;
}

__attribute__((constructor)) static void init_gbite_gpu_memory() {
  dl_iterate_phdr(register_rodata_cb,
                  reinterpret_cast<void *>(&init_gbite_gpu_memory));
}

// Plain C ring buffer in .bss — safe to use inside ELF .init_array
// constructors!
static constexpr size_t kMaxLoadedModules = 64;
static hipModule_t g_loaded_modules[kMaxLoadedModules] = {nullptr};
static size_t g_module_slot = 0;

extern "C" {

void *mgpuModuleLoad(void *data, size_t /*size*/) {
  // Evict oldest module in ring buffer so HIP never exceeds max code objects
  if (g_loaded_modules[g_module_slot] != nullptr) {
    (void)hipDeviceSynchronize();
    HIP_CHECK(hipModuleUnload(g_loaded_modules[g_module_slot]));
    g_loaded_modules[g_module_slot] = nullptr;
  }

  hipModule_t module = nullptr;
  HIP_CHECK(hipModuleLoadData(&module, data));
  g_loaded_modules[g_module_slot] = module;
  g_module_slot = (g_module_slot + 1) % kMaxLoadedModules;
  return reinterpret_cast<void *>(module);
}

void mgpuModuleUnload(void * /*module*/) {
  // Managed by g_loaded_modules ring buffer
}

void *mgpuModuleGetFunction(void *module, const char *name) {
  hipFunction_t func = nullptr;
  HIP_CHECK(
      hipModuleGetFunction(&func, reinterpret_cast<hipModule_t>(module), name));
  return reinterpret_cast<void *>(func);
}

void *mgpuStreamCreate() {
  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  return reinterpret_cast<void *>(stream);
}

void mgpuStreamDestroy(void *stream) {
  if (stream)
    HIP_CHECK(hipStreamDestroy(reinterpret_cast<hipStream_t>(stream)));
}

void mgpuStreamSynchronize(void *stream) {
  HIP_CHECK(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream)));
}

void mgpuLaunchKernel(void *func, size_t gridX, size_t gridY, size_t gridZ,
                      size_t blockX, size_t blockY, size_t blockZ,
                      size_t smemBytes, void *stream, void **params,
                      void **extra) {
  HIP_CHECK(hipModuleLaunchKernel(
      reinterpret_cast<hipFunction_t>(func), static_cast<unsigned int>(gridX),
      static_cast<unsigned int>(gridY), static_cast<unsigned int>(gridZ),
      static_cast<unsigned int>(blockX), static_cast<unsigned int>(blockY),
      static_cast<unsigned int>(blockZ), static_cast<unsigned int>(smemBytes),
      reinterpret_cast<hipStream_t>(stream), params, extra));
}

void *mgpuMemAlloc(uint64_t sizeBytes, void *stream, bool /*isHostShared*/) {
  void *ptr = nullptr;
  HIP_CHECK(
      hipMallocAsync(&ptr, sizeBytes, reinterpret_cast<hipStream_t>(stream)));
  return ptr;
}

void mgpuMemFree(void *ptr, void *stream) {
  if (ptr)
    HIP_CHECK(hipFreeAsync(ptr, reinterpret_cast<hipStream_t>(stream)));
}

void mgpuMemcpy(void *dst, void *src, uint64_t sizeBytes, void *stream) {
  HIP_CHECK(hipMemcpyAsync(dst, src, sizeBytes, hipMemcpyDefault,
                           reinterpret_cast<hipStream_t>(stream)));
}

} // extern "C"
