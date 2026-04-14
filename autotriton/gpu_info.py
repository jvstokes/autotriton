"""GPU device information queries."""

from __future__ import annotations

from typing import Any


# Known GPU specs: (peak_bandwidth_gb_s, peak_bf16_tflops, sm_count)
GPU_SPECS: dict[str, dict[str, float]] = {
    "NVIDIA H100 80GB HBM3": {
        "peak_bandwidth_gb_s": 3350,
        "peak_bf16_tflops": 989,
        "sm_count": 132,
    },
    "NVIDIA H100 80GB HBM3e": {
        "peak_bandwidth_gb_s": 3350,
        "peak_bf16_tflops": 989,
        "sm_count": 132,
    },
    "NVIDIA B200": {
        "peak_bandwidth_gb_s": 8000,
        "peak_bf16_tflops": 2250,
        "sm_count": 192,
    },
    "NVIDIA A100-SXM4-80GB": {
        "peak_bandwidth_gb_s": 2039,
        "peak_bf16_tflops": 312,
        "sm_count": 108,
    },
    "NVIDIA A100-PCIE-80GB": {
        "peak_bandwidth_gb_s": 2039,
        "peak_bf16_tflops": 312,
        "sm_count": 108,
    },
}


def get_device_info(device: str = "cuda:0") -> dict[str, Any]:
    """Query GPU device properties and return a metadata dict."""
    try:
        import torch

        if not torch.cuda.is_available():
            return _cpu_fallback()

        dev = torch.device(device)
        idx = dev.index if dev.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        gpu_name = props.name

        info: dict[str, Any] = {
            "gpu_name": gpu_name,
            "sm_count": props.multi_processor_count,
            "total_memory_gb": round(props.total_mem / (1024**3), 1),
            "compute_capability": f"{props.major}.{props.minor}",
            "cuda_version": torch.version.cuda or "unknown",
            "pytorch_version": torch.__version__,
        }

        # Try to get triton version
        try:
            import triton

            info["triton_version"] = triton.__version__
        except ImportError:
            info["triton_version"] = "not installed"

        # Look up known specs
        for known_name, specs in GPU_SPECS.items():
            if known_name in gpu_name or gpu_name in known_name:
                info.update(specs)
                info["ridge_point_flops_per_byte"] = round(
                    specs["peak_bf16_tflops"] * 1e12 / (specs["peak_bandwidth_gb_s"] * 1e9)
                )
                break
        else:
            # Estimate from compute capability
            info["peak_bandwidth_gb_s"] = 0
            info["peak_bf16_tflops"] = 0
            info["ridge_point_flops_per_byte"] = 0

        return info

    except Exception:
        return _cpu_fallback()


def _cpu_fallback() -> dict[str, Any]:
    """Return minimal info when no GPU is available."""
    import torch

    return {
        "gpu_name": "CPU (no CUDA)",
        "sm_count": 0,
        "total_memory_gb": 0,
        "compute_capability": "N/A",
        "cuda_version": "N/A",
        "pytorch_version": torch.__version__,
        "triton_version": "N/A",
        "peak_bandwidth_gb_s": 0,
        "peak_bf16_tflops": 0,
        "ridge_point_flops_per_byte": 0,
    }
