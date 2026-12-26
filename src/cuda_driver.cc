/**
 * @file cuda_driver.cc
 * @brief Implements the dlopen-based CUDA driver API wrapper and AOT cubin kernel launching.
 */

#include "dli/cuda_driver.h"

#include <dlfcn.h>

#include <limits>
#include <stdexcept>

namespace dli {
namespace {

// Minimal re-declarations of the CUDA driver API types, so the CUDA toolkit headers are not
// required at build time. Functions are resolved from libcuda at run time with dlsym.
using CUresult = int;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
constexpr CUresult kCudaSuccess = 0;

using CuInitFn = CUresult (*)(unsigned int);
using CuModuleLoadDataFn = CUresult (*)(CUmodule*, const void*);
using CuModuleGetFunctionFn = CUresult (*)(CUfunction*, CUmodule, const char*);
using CuModuleUnloadFn = CUresult (*)(CUmodule);
using CuFuncSetAttributeFn = CUresult (*)(CUfunction, int, int);
using CuLaunchKernelFn = CUresult (*)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned,
                                      unsigned, unsigned, CUstream, void**, void**);
using CuGetErrorStringFn = CUresult (*)(CUresult, const char**);

/// CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES. CUfunction_attribute is represented as int so
/// the runtime keeps loading libcuda dynamically without a CUDA SDK header dependency.
constexpr int kFuncAttributeMaxDynamicSharedSizeBytes = 8;
/// Dynamic shared memory a kernel may use without raising its limit through cuFuncSetAttribute.
constexpr unsigned kDefaultDynamicSharedMemoryLimit = 48 * 1024;

/// Process-wide handle to libcuda and the driver entry points this file uses.
///
/// If anything fails, `handle` stays null and `load_error` explains why.
struct Driver {
  void* handle = nullptr;
  CuInitFn init = nullptr;
  CuModuleLoadDataFn module_load_data = nullptr;
  CuModuleGetFunctionFn module_get_function = nullptr;
  CuModuleUnloadFn module_unload = nullptr;
  CuFuncSetAttributeFn func_set_attribute = nullptr;
  CuLaunchKernelFn launch_kernel = nullptr;
  CuGetErrorStringFn get_error_string = nullptr;
  std::string load_error;

  Driver() {
    const char* names[] = {"libcuda.so.1", "libcuda.so"};
    for (const char* name : names) {
      handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
      if (handle != nullptr) break;
      if (const char* error = dlerror()) load_error = error;
    }
    if (handle == nullptr) return;
    init = reinterpret_cast<CuInitFn>(dlsym(handle, "cuInit"));
    module_load_data = reinterpret_cast<CuModuleLoadDataFn>(dlsym(handle, "cuModuleLoadData"));
    module_get_function =
        reinterpret_cast<CuModuleGetFunctionFn>(dlsym(handle, "cuModuleGetFunction"));
    module_unload = reinterpret_cast<CuModuleUnloadFn>(dlsym(handle, "cuModuleUnload"));
    func_set_attribute =
        reinterpret_cast<CuFuncSetAttributeFn>(dlsym(handle, "cuFuncSetAttribute"));
    launch_kernel = reinterpret_cast<CuLaunchKernelFn>(dlsym(handle, "cuLaunchKernel"));
    get_error_string = reinterpret_cast<CuGetErrorStringFn>(dlsym(handle, "cuGetErrorString"));
    if (init == nullptr || module_load_data == nullptr || module_get_function == nullptr ||
        module_unload == nullptr || func_set_attribute == nullptr || launch_kernel == nullptr ||
        get_error_string == nullptr) {
      load_error = "libcuda is missing required driver API symbols";
      dlclose(handle);
      handle = nullptr;
      return;
    }
    const auto init_result = init(0);
    if (init_result != kCudaSuccess) {
      const char* text = nullptr;
      get_error_string(init_result, &text);
      load_error = std::string("cuInit failed: ") + (text == nullptr ? "unknown error" : text);
      dlclose(handle);
      handle = nullptr;
    }
  }

  ~Driver() {
    if (handle != nullptr) dlclose(handle);
  }
};

/// Returns the lazily created driver singleton, intentionally leaked so that no dlclose runs
/// during static destruction.
Driver& driver() {
  static auto* instance = new Driver;
  return *instance;
}

std::string errorString(CUresult result) {
  const char* text = nullptr;
  if (driver().get_error_string != nullptr) driver().get_error_string(result, &text);
  return text == nullptr ? "CUDA driver error " + std::to_string(result) : text;
}

void requireDriver() {
  if (!cudaDriverAvailable())
    throw std::runtime_error("CUDA driver is unavailable: " + cudaDriverError());
}

void requireSuccess(CUresult result, const std::string& operation) {
  if (result != kCudaSuccess)
    throw std::runtime_error(operation + " failed: " + errorString(result));
}

}  // namespace

bool cudaDriverAvailable() { return driver().handle != nullptr; }

std::string cudaDriverError() { return driver().load_error; }

CudaAotKernel::CudaAotKernel(const char* kernel_name, const unsigned char* cubin,
                             std::size_t cubin_size, unsigned shared_memory_bytes)
    : kernel_name_(kernel_name),
      cubin_(cubin),
      cubin_size_(cubin_size),
      shared_memory_bytes_(shared_memory_bytes) {}

CudaAotKernel::~CudaAotKernel() = default;

void CudaAotKernel::load() {
  std::call_once(load_once_, [this] {
    requireDriver();
    if (cubin_ == nullptr || cubin_size_ == 0) {
      throw std::runtime_error(std::string("AOT kernel has no cubin: ") + kernel_name_);
    }
    if (shared_memory_bytes_ > static_cast<unsigned>(std::numeric_limits<int>::max())) {
      throw std::runtime_error(std::string("AOT kernel shared-memory request is too large: ") +
                               kernel_name_);
    }

    auto& drv = driver();
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    requireSuccess(drv.module_load_data(&module, cubin_),
                   std::string("cuModuleLoadData(") + kernel_name_ + ")");
    try {
      requireSuccess(drv.module_get_function(&function, module, kernel_name_),
                     std::string("cuModuleGetFunction(") + kernel_name_ + ")");
      if (shared_memory_bytes_ > kDefaultDynamicSharedMemoryLimit) {
        requireSuccess(
            drv.func_set_attribute(function, kFuncAttributeMaxDynamicSharedSizeBytes,
                                   static_cast<int>(shared_memory_bytes_)),
            std::string("cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES, ") + kernel_name_ + ")");
      }
    } catch (...) {
      drv.module_unload(module);
      throw;
    }
    module_ = module;
    function_ = function;
  });
}

void CudaAotKernel::launch(void** args, unsigned grid_x, unsigned grid_y, unsigned grid_z,
                           unsigned threads_per_block, void* stream) {
  if (grid_x == 0 || grid_y == 0 || grid_z == 0) return;
  load();
  requireSuccess(driver().launch_kernel(static_cast<CUfunction>(function_), grid_x, grid_y, grid_z,
                                        threads_per_block, 1, 1, shared_memory_bytes_,
                                        static_cast<CUstream>(stream), args, nullptr),
                 std::string("cuLaunchKernel(") + kernel_name_ + ")");
}

}  // namespace dli
