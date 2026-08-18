import torch
from torch._C._autograd import DeviceType
from torch.autograd.profiler_util import EventList
from torch.profiler import profiler, ProfilerActivity
from triton.testing import do_bench

def _is_rocm():
    return torch.version.hip is not None

def _clear_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    try:
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _is_out_of_memory_error(e):
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    err_str = str(e)
    oom_indicators = [
        "out of memory",
        "OOM",
        "insufficient memory",
        "cuda runtime error",
        "hipErrorOutOfMemory",
        "rocblas_status_memory_error",
    ]
    return any(ind in err_str for ind in oom_indicators)



def _get_rocml_benchmark(fn, *args, device_id=0):
    import pyrsmi.rocml as rocml

    rocml.smi_initialize()
    try:
        name = rocml.smi_get_device_name(device_id)
    except Exception as e:
        name = f"rocm_device_{device_id}"

    try:
        result = fn(*args)
    except Exception as e:
        rocml.smi_shutdown()
        raise

    try:
        power = rocml.smi_get_device_average_power(device_id)
        memory = rocml.smi_get_device_memory_used(device_id)
        memory_total = rocml.smi_get_device_memory_total(device_id)
        utilization = rocml.smi_get_device_utilization(device_id)
    except Exception:
        power = memory = memory_total = utilization = 0

    rocml.smi_shutdown()

    device = {
        "device_name": name,
        "power": power,
        "memory_used": memory,
        "memory_total": memory_total,
        "gpu_utilization": utilization,
    }

    return device, result

def _get_nvml_benchmark(fn, *args, device_id=0):
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode()
    except Exception as e:
        name = f"cuda_device_{device_id}"

    try:
        result = fn(*args)
    except Exception as e:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
        raise

    try:
        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
        memory = meminfo.used
        memory_total = meminfo.total
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        utilization = util.gpu
    except Exception:
        power = memory = memory_total = utilization = 0

    try:
        pynvml.nvmlShutdown()
    except Exception:
        pass

    device = {
        "device_name": name,
        "power": power,
        "memory_used": memory,
        "memory_total": memory_total,
        "gpu_utilization": utilization,
    }

    return device, result

def _run_profiler(fn, num_warmup, num_iter):
    skip_first = 2
    wait = 2
    tracing_schedule = profiler.schedule(
        skip_first=skip_first, wait=wait, warmup=num_warmup, active=num_iter
    )

    with profiler.profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=tracing_schedule,
        profile_memory=True,
        record_shapes=True,
        with_stack=True
    ) as prof:
        total_steps = skip_first + wait + num_warmup + num_iter
        for _ in range(total_steps):
            fn()
            prof.step()

    return prof

def kernel_stats_from_profiler(prof: profiler.profile):
    cuda_events = [e for e in (prof.events() or EventList()) if e.device_type == DeviceType.CUDA]
    kernel_time = sum(e.self_device_time_total for e in cuda_events)
    kernel_count = len(cuda_events)
    distinct_kernels = len({e.name for e in cuda_events})
    return kernel_time, kernel_count, distinct_kernels

def _run_loop(fn, warmup_ms=25, rep_ms=100):
    """Measure one model/input pair.
    """
    _clear_memory()
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
    for i in range(3):
        try:
            fn()
        except Exception:
            raise
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    try:
        peak_model_memory = torch.cuda.max_memory_allocated() / 1024 ** 2
    except Exception:
        peak_model_memory = 0
    _clear_memory()

    try:
        p20, p50, p80 = do_bench(  # type: ignore[None is not iterable]
            fn, warmup=warmup_ms, rep=rep_ms,
            quantiles=[0.2, 0.5, 0.8],
        )
    except Exception as e:
        if _is_out_of_memory_error(e):
            raise
        raise

    return {
        "latency_p20": p20,
        "latency_p50": p50,
        "latency_p80": p80,
        "peak_model_memory": peak_model_memory,
    }

def _bench_model(fn):
    try:
        device, result = get_device_benchmark(_run_loop, fn, device_id=0)
        return {**device, **result}
    except Exception as e:
        if _is_out_of_memory_error(e):
            _clear_memory()
            device = {
                "device_name": None,
                "power": 0,
                "memory_used": 0,
                "memory_total": 0,
                "gpu_utilization": 0,
            }
            try:
                if _is_rocm():
                    import pyrsmi.rocml as rocml
                    rocml.smi_initialize()
                    try:
                        device["device_name"] = rocml.smi_get_device_name(0)
                    except Exception:
                        pass
                    try:
                        device["memory_total"] = rocml.smi_get_device_memory_total(0)
                    except Exception:
                        pass
                    rocml.smi_shutdown()
                else:
                    import pynvml
                    pynvml.nvmlInit()
                    try:
                        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                        device["device_name"] = pynvml.nvmlDeviceGetName(handle)
                        if isinstance(device["device_name"], bytes):
                            device["device_name"] = device["device_name"].decode()
                        device["memory_total"] = pynvml.nvmlDeviceGetMemoryInfo(handle).total
                    except Exception:
                        pass
                    try:
                        pynvml.nvmlShutdown()
                    except Exception:
                        pass
            except Exception:
                pass
            return {
                **device,
                "latency_p20": 0,
                "latency_p50": 0,
                "latency_p80": 0,
                "peak_model_memory": 0,
                "status": "oom",
                "error_type": "OutOfMemoryError",
                "error": str(e),
            }
        raise

def get_device_benchmark(fn, *args, device_id=0):
    if _is_rocm():
        return _get_rocml_benchmark(fn, *args, device_id=device_id)
    return _get_nvml_benchmark(fn, *args, device_id=device_id)

def bench_model(model, inputs, num_warmup=3, num_iter=5, profile=False):
    try:
        record = _bench_model(lambda: model(inputs))

        if profile:
            try:
                prof = _run_profiler(lambda: model(inputs), num_warmup, num_iter)
                kernel_time, kernel_count, distinct_kernels = kernel_stats_from_profiler(prof)
                record.update({
                    "kernel_time": kernel_time,
                    "kernel_count": kernel_count,
                    "distinct_kernels": distinct_kernels,
                    "profiling": prof,
                })
            except Exception as e:
                if _is_out_of_memory_error(e):
                    _clear_memory()
                    record.update({
                        "status": "oom",
                        "error_type": "OutOfMemoryError",
                        "error": str(e),
                        "kernel_time": 0,
                        "kernel_count": 0,
                        "distinct_kernels": 0,
                        "profiling": None,
                    })
                else:
                    raise

        return record
    except Exception as e:
        if _is_out_of_memory_error(e):
            _clear_memory()
            return {
                "device_name": None,
                "power": 0,
                "memory_used": 0,
                "memory_total": 0,
                "gpu_utilization": 0,
                "latency_p20": 0,
                "latency_p50": 0,
                "latency_p80": 0,
                "peak_model_memory": 0,
                "kernel_time": 0,
                "kernel_count": 0,
                "distinct_kernels": 0,
                "profiling": None,
                "status": "oom",
                "error_type": "OutOfMemoryError",
                "error": str(e),
            }
        raise
