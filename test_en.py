from __future__ import annotations

import argparse
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass

import torch

BENCHMARK_VERSION = "2.0"
DEFAULT_MATRIX_SIZES = (1024, 2048, 4096, 8192, 10240)


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    name: str
    total_memory_gb: float | None
    backend: str
    capability: tuple[int, int] | None = None


@dataclass(frozen=True)
class PrecisionSpec:
    name: str
    dtype: torch.dtype
    use_tf32: bool = False
    experimental: bool = False


@dataclass(frozen=True)
class Measurement:
    size: int
    median_tflops: float
    min_tflops: float
    max_tflops: float
    cv_percent: float
    iterations: int
    repeats: int


@dataclass(frozen=True)
class ProbeResult:
    supported: bool
    reason: str = ""
    relative_rmse: float | None = None


@dataclass(frozen=True)
class BenchmarkSettings:
    sizes: tuple[int, ...]
    warmup: int
    repeats: int
    target_seconds: float
    max_iterations: int
    memory_fraction: float
    include_fp8: bool


def get_apple_device_name() -> str:
    if sys.platform != "darwin":
        return "Apple MPS"
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        chip_name = result.stdout.strip()
        if chip_name:
            return chip_name
    except (OSError, subprocess.SubprocessError):
        pass
    return "Apple MPS"


def get_system_memory_gb() -> float | None:
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        page_count = int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return page_size * page_count / 1024**3


def get_accelerator_device(device_arg: str | None = None) -> DeviceInfo | None:
    if device_arg is not None:
        requested = torch.device(device_arg)
        if requested.type not in ("cuda", "mps"):
            raise ValueError("--device Currently only supported cuda、cuda:N or mps")
    elif torch.cuda.is_available():
        requested = torch.device("cuda:0")
    else:
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            return None
        requested = torch.device("mps")

    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device was requested, but currently PyTorch cannot use CUDA/ROCm")
        index = requested.index if requested.index is not None else 0
        if index >= torch.cuda.device_count():
            raise ValueError(
                f"Device cuda:{index} does not exist, currently only {torch.cuda.device_count()} devices are detected"
            )
        requested = torch.device(f"cuda:{index}")
        properties = torch.cuda.get_device_properties(index)
        hip_version = getattr(torch.version, "hip", None)
        backend = "ROCm" if hip_version else "CUDA"
        capability = None
        if not hip_version:
            try:
                capability = tuple(torch.cuda.get_device_capability(index))
            except (AttributeError, RuntimeError):
                pass
        return DeviceInfo(
            device=requested,
            name=torch.cuda.get_device_name(index),
            total_memory_gb=properties.total_memory / 1024**3,
            backend=backend,
            capability=capability,
        )

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is None or not mps_backend.is_available():
        raise RuntimeError("An MPS device was requested, but PyTorch is currently unavailable MPS")
    return DeviceInfo(
        requested,
        get_apple_device_name(),
        get_system_memory_gb(),
        "MPS",
    )


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def supports_tf32(device_info: DeviceInfo) -> bool:
    if device_info.backend != "CUDA" or device_info.capability is None:
        return False
    if device_info.capability < (8, 0):
        return False
    cuda_backend = getattr(torch.backends, "cuda", None)
    return cuda_backend is not None and hasattr(cuda_backend, "matmul")


def build_precision_specs(
    device_info: DeviceInfo, include_fp8: bool = False
) -> list[PrecisionSpec]:
    specs = [PrecisionSpec("FP32", torch.float32)]
    if supports_tf32(device_info):
        specs.append(PrecisionSpec("TF32", torch.float32, use_tf32=True))
    specs.extend(
        [
            PrecisionSpec("FP16", torch.float16),
            PrecisionSpec("BF16", torch.bfloat16),
        ]
    )
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if include_fp8 and fp8_dtype is not None:
        specs.append(PrecisionSpec("FP8 E4M3FN", fp8_dtype, experimental=True))
    return specs


@contextmanager
def tf32_mode(device_info: DeviceInfo, enabled: bool):
    if device_info.backend != "CUDA" or not hasattr(torch.backends.cuda, "matmul"):
        yield
        return

    matmul_backend = torch.backends.cuda.matmul
    previous = matmul_backend.allow_tf32
    matmul_backend.allow_tf32 = enabled
    try:
        yield
    finally:
        matmul_backend.allow_tf32 = previous


def is_oom_error(error: BaseException) -> bool:
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(error, oom_type):
        return True
    message = str(error).lower()
    return "out of memory" in message or "not enough memory" in message


def is_unsupported_error(error: BaseException) -> bool:
    message = str(error).lower()
    markers = (
        "not implemented",
        "not support",
        "unsupported",
        "not available for",
        "does not support",
        "invalid device function",
    )
    return any(marker in message for marker in markers)


def make_matrices(
    dtype: torch.dtype, size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is not None and dtype == fp8_dtype:
        # Most backends cannot generate random FP8 tensors directly.
        a = torch.randn((size, size), dtype=torch.float16, device=device).to(dtype)
        b = torch.randn((size, size), dtype=torch.float16, device=device).to(dtype)
    else:
        a = torch.randn((size, size), dtype=dtype, device=device)
        b = torch.randn((size, size), dtype=dtype, device=device)
    output = torch.empty((size, size), dtype=dtype, device=device)
    return a, b, output


def relative_rmse(actual: torch.Tensor, reference: torch.Tensor) -> float:
    actual_float = actual.detach().float().cpu()
    reference_float = reference.detach().float().cpu()
    error_rms = (actual_float - reference_float).square().mean().sqrt().item()
    reference_rms = reference_float.square().mean().sqrt().item()
    return error_rms / max(reference_rms, 1e-12)


def correctness_threshold(spec: PrecisionSpec) -> float:
    if spec.experimental:
        return 0.35
    if spec.name == "BF16":
        return 0.05
    if spec.name in ("FP16", "TF32"):
        return 0.02
    return 0.001


def probe_precision(spec: PrecisionSpec, device_info: DeviceInfo) -> ProbeResult:
    device = device_info.device
    a = b = output = None
    try:
        torch.manual_seed(20260804)
        a, b, output = make_matrices(spec.dtype, 64, device)
        torch.mm(a, b, out=output)
        synchronize_device(device)

        if not bool(torch.isfinite(output.float()).all().item()):
            return ProbeResult(False, "Validation produces NaN or Inf")

        reference = torch.mm(a.float().cpu(), b.float().cpu())
        error = relative_rmse(output, reference)
        threshold = correctness_threshold(spec)
        if error > threshold:
            return ProbeResult(
                False,
                f"Validation failed: in relation to RMSE {error:.3g} > {threshold:.3g}",
                error,
            )
        return ProbeResult(True, relative_rmse=error)
    except (RuntimeError, TypeError) as error:
        if is_unsupported_error(error):
            return ProbeResult(False, f"The backend does not support this matrix operation: {error}")
        if is_oom_error(error):
            return ProbeResult(False, "Insufficient video memory during validation")
        return ProbeResult(False, f"Accuracy validation failed: {error}")
    finally:
        del a, b, output
        empty_device_cache(device)


def available_device_memory(device: torch.device) -> int | None:
    if device.type == "cuda" and hasattr(torch.cuda, "mem_get_info"):
        try:
            free_memory, _ = torch.cuda.mem_get_info(device)
        except TypeError:
            with torch.cuda.device(device):
                free_memory, _ = torch.cuda.mem_get_info()
        except RuntimeError:
            return None
        return int(free_memory)
    if device.type == "mps":
        recommended = getattr(torch.mps, "recommended_max_memory", None)
        allocated = getattr(torch.mps, "current_allocated_memory", None)
        if recommended is not None and allocated is not None:
            try:
                return max(0, int(recommended()) - int(allocated()))
            except RuntimeError:
                return None
    return None


def estimated_tensor_memory(dtype: torch.dtype, size: int) -> int:
    element_size = torch.empty((), dtype=dtype).element_size()
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is not None and dtype == fp8_dtype:
        # FP8 inputs are generated through a temporary FP16 tensor.
        return 5 * size * size
    return 3 * size * size * element_size


def measure_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    output: torch.Tensor,
    device: torch.device,
    iterations: int,
) -> float:
    synchronize_device(device)
    if device.type == "cuda":
        # Events must be created and recorded on the selected device. Without
        # this context, --device cuda:N can accidentally time cuda:0's stream.
        with torch.cuda.device(device):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                torch.mm(a, b, out=output)
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / 1000.0

    started_at = time.perf_counter()
    for _ in range(iterations):
        torch.mm(a, b, out=output)
    synchronize_device(device)
    return time.perf_counter() - started_at


def choose_iterations(
    calibration_seconds: float,
    calibration_iterations: int,
    target_seconds: float,
    max_iterations: int,
) -> int:
    if calibration_seconds <= 0:
        return max_iterations
    estimate = target_seconds * calibration_iterations / calibration_seconds
    estimated = math.ceil(estimate - 1e-12)
    return max(1, min(max_iterations, estimated))


def summarize_rates(rates: list[float], size: int, iterations: int) -> Measurement:
    median = statistics.median(rates)
    cv_percent = 0.0
    if len(rates) > 1 and statistics.mean(rates) > 0:
        cv_percent = statistics.stdev(rates) / statistics.mean(rates) * 100.0
    return Measurement(
        size=size,
        median_tflops=median,
        min_tflops=min(rates),
        max_tflops=max(rates),
        cv_percent=cv_percent,
        iterations=iterations,
        repeats=len(rates),
    )


def benchmark_precision(
    spec: PrecisionSpec,
    matrix_size: int,
    device_info: DeviceInfo,
    warmup: int = 5,
    repeats: int = 5,
    target_seconds: float = 0.2,
    max_iterations: int = 10000,
    memory_fraction: float = 0.8,
) -> tuple[Measurement | None, str]:
    device = device_info.device
    free_memory = available_device_memory(device)
    required_memory = estimated_tensor_memory(spec.dtype, matrix_size)
    if free_memory is not None and required_memory > free_memory * memory_fraction:
        return None, (
            f"Benchmark requires at least {required_memory / 1024**3:.2f} GiB, "
            f"Currently available {free_memory / 1024**3:.2f} GiB"
        )

    a = b = output = None
    try:
        torch.manual_seed(20260804 + matrix_size)
        a, b, output = make_matrices(spec.dtype, matrix_size, device)
        for _ in range(warmup):
            torch.mm(a, b, out=output)
        synchronize_device(device)

        calibration_iterations = 3
        calibration_seconds = measure_mm(a, b, output, device, calibration_iterations)
        iterations = choose_iterations(
            calibration_seconds,
            calibration_iterations,
            target_seconds,
            max_iterations,
        )

        total_flops = 2 * matrix_size**3 * iterations
        rates = []
        for _ in range(repeats):
            elapsed = measure_mm(a, b, output, device, iterations)
            if elapsed <= 0:
                return None, "The timer returned a negative value"
            rates.append(total_flops / elapsed / 1e12)
        return summarize_rates(rates, matrix_size, iterations), ""
    except (RuntimeError, TypeError) as error:
        if is_oom_error(error):
            return None, "Not enough resources"
        if is_unsupported_error(error):
            return None, f"Backend not supported: {error}"
        return None, f"Test failed: {error}"
    finally:
        del a, b, output
        empty_device_cache(device)


def format_result(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def generate_github_issue_link(
    device_info: DeviceInfo,
    best_results: dict[str, float],
    detailed_results: dict[str, list[Measurement]],
    skipped: dict[str, str],
    settings: BenchmarkSettings,
) -> None:
    python_version = platform.python_version()
    torch_version = torch.__version__
    torch_version_info = getattr(torch, "version", None)
    backend_version = getattr(torch_version_info, "hip", None)
    if backend_version is None:
        backend_version = getattr(torch_version_info, "cuda", None)
    backend_version = backend_version or "N/A"
    title = f"New performance data: {device_info.name}"
    summary_names = ("FP32", "TF32", "FP16", "BF16")
    summary = {name: format_result(best_results.get(name)) for name in summary_names}

    detail_lines = ["## Detailed performance data", "```"]
    for precision_name, measurements in detailed_results.items():
        if not measurements:
            continue
        detail_lines.append(f"\n{precision_name}:")
        for measurement in measurements:
            detail_lines.append(
                f"  {measurement.size}x{measurement.size}: "
                f"{measurement.median_tflops:.2f} TFLOPS "
                f"(CV {measurement.cv_percent:.1f}%, "
                f"n={measurement.repeats}x{measurement.iterations})"
            )
    if skipped:
        detail_lines.append("\nSkip items:")
        for name, reason in skipped.items():
            detail_lines.append(f"  {name}: {reason}")
    detail_lines.append("```")
    perf_details = "\n".join(detail_lines)

    body = f"""## Device information
- Device name: {device_info.name}
- Backend: {device_info.backend}
- Backend runtime version: {backend_version}
- Operating system: {platform.platform()}
- Python version: {python_version}
- PyTorch version: {torch_version}
- Benchmark version: v{BENCHMARK_VERSION}

## Benchmark Configuration
- Matrix sizes: {", ".join(map(str, settings.sizes))}
- Number of warm-up iterations: {settings.warmup}
- Number of measurement runs: {settings.repeats}
- Target duration per run: {settings.target_seconds:g} seconds
- Maximum iterations per run: {settings.max_iterations}
- Maximum fraction of available GPU memory: {settings.memory_fraction:g}

## Performance data
```
| {device_info.name} | {summary["FP32"]} | {summary["TF32"]} | {summary["FP16"]} | {summary["BF16"]} | benchmark v{BENCHMARK_VERSION}; **Please enter the test environment** | **Please enter the contributor** |
```

{perf_details}

## Fill out instructions
1. **Environment**: Please specify the test environment (physical machine, laptop, Docker, or cloud platform).
2. **Contributor**: use the format `[username](https://github.com/username)`. 

Thank you for your contribution!"""

    issue_url = (
        "https://github.com/zzc0721/torch-performance-test-data/issues/new?"
        f"title={urllib.parse.quote(title)}&body={urllib.parse.quote(body)}"
    )

    print(f"\n{'=' * 60}")
    print("Test completed!")
    print("\nPerformance summary:")
    print(f"Device: {device_info.name}")
    print(
        " | ".join(
            f"{name}: {summary[name]}" + (" TFLOPS" if summary[name] != "N/A" else "")
            for name in summary_names
        )
    )
    fp8_result = best_results.get("FP8 E4M3FN")
    if fp8_result is not None:
        print(f"FP8 E4M3FN (Experimental): {fp8_result:.2f} TFLOPS")
    print("\nPlease open the following link to submit the results:")
    print(issue_url)
    print(f"{'=' * 60}")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return parsed


def fraction(value: str) -> float:
    parsed = float(value)
    if not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError("< 0 >= 1")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU GEMM Performance benchmarking v2")
    parser.add_argument("--device", help="Specify the device, for example: cuda:0 or mps")
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=positive_int,
        default=list(DEFAULT_MATRIX_SIZES),
        metavar="N",
        help="Matrix sizes (default: %(default)s)",
    )
    parser.add_argument("--warmup", type=positive_int, default=5, help="Number of preheating cycles")
    parser.add_argument("--repeats", type=positive_int, default=5, help="Number of independent sample sets")
    parser.add_argument(
        "--target-seconds",
        type=float,
        default=0.2,
        help="Target duration for each measurement run (default: 0.2 seconds)",
    )
    parser.add_argument(
        "--max-iterations",
        type=positive_int,
        default=10000,
        help="Maximum number of multiplications per matrix group",
    )
    parser.add_argument(
        "--memory-fraction",
        type=fraction,
        default=0.8,
        help="Maximum fraction of currently available GPU memory to use (default: 0.8)",
    )
    parser.add_argument(
        "--include-fp8",
        action="store_true",
        help="Enable experimentation FP8 Test (not included in the standard four-column list) ",
    )
    args = parser.parse_args(argv)
    if args.target_seconds <= 0:
        parser.error("--target-seconds Must be greater than that 0")
    return args


def settings_from_args(args: argparse.Namespace) -> BenchmarkSettings:
    return BenchmarkSettings(
        sizes=tuple(args.sizes),
        warmup=args.warmup,
        repeats=args.repeats,
        target_seconds=args.target_seconds,
        max_iterations=args.max_iterations,
        memory_fraction=args.memory_fraction,
        include_fp8=args.include_fp8,
    )


def print_environment(device_info: DeviceInfo) -> None:
    print(f"Benchmark Version: v{BENCHMARK_VERSION}")
    print(f"Test equipment: {device_info.name}")
    print(f"Compute backend: {device_info.backend}")
    if device_info.capability is not None:
        print(f"Device capability info: {device_info.capability[0]}.{device_info.capability[1]}")
    if device_info.backend == "MPS" and device_info.total_memory_gb is not None:
        print(f"Unified memory size: {device_info.total_memory_gb:.1f} GiB")
    elif device_info.total_memory_gb is not None:
        print(f"Memory size: {device_info.total_memory_gb:.1f} GiB")
    elif device_info.backend == "MPS":
        print("Memory: Apple unified memory (PyTorch does not provide a reliable total capacity value)")
    print(f"Python Version: {platform.python_version()}")
    print(f"Torch Version: {torch.__version__}")


def run_benchmark(args: argparse.Namespace) -> int:
    try:
        device_info = get_accelerator_device(args.device)
    except (ValueError, RuntimeError) as error:
        print(f"Device initialization failed: {error}", file=sys.stderr)
        return 2
    if device_info is None:
        print("Detection failure CUDA、ROCm or MPS equipment", file=sys.stderr)
        return 1

    settings = settings_from_args(args)
    print_environment(device_info)
    specs = build_precision_specs(device_info, settings.include_fp8)
    if not supports_tf32(device_info):
        print("TF32: N/A (Support for NVIDIA Ampere or newer architectures supporting TF32 only)")

    results: dict[str, list[Measurement]] = {}
    skipped: dict[str, str] = {}
    for spec in specs:
        label = f"{spec.name} (Experimental)" if spec.experimental else spec.name
        print(f"\nTesting {label}:")
        results[spec.name] = []
        with tf32_mode(device_info, spec.use_tf32):
            probe = probe_precision(spec, device_info)
            if not probe.supported:
                skipped[spec.name] = probe.reason
                print(f"  Skipped: {probe.reason}")
                continue
            print(f"  Validation passed (relative RMSE: {probe.relative_rmse:.3g})")

            for size in settings.sizes:
                measurement, reason = benchmark_precision(
                    spec,
                    size,
                    device_info,
                    warmup=settings.warmup,
                    repeats=settings.repeats,
                    target_seconds=settings.target_seconds,
                    max_iterations=settings.max_iterations,
                    memory_fraction=settings.memory_fraction,
                )
                if measurement is None:
                    print(f"  {size}x{size}: Skipped ({reason})")
                    continue
                results[spec.name].append(measurement)
                print(
                    f"  {size}x{size}: {measurement.median_tflops:.2f} TFLOPS "
                    f"[Calculated Median Value, CV {measurement.cv_percent:.1f}%, "
                    f"{measurement.repeats}Group x {measurement.iterations}Next]"
                )

    print(f"\n{'=' * 60}")
    print("Performance summary (the highest median TFLOPS result across all tested matrix sizes is selected for each precision):")
    best_results: dict[str, float] = {}
    for precision_name, measurements in results.items():
        if not measurements:
            continue
        best = max(measurements, key=lambda item: item.median_tflops)
        best_results[precision_name] = best.median_tflops
        suffix = " (Experimental)" if precision_name.startswith("FP8") else ""
        print(
            f"{precision_name:12} {best.median_tflops:8.2f} TFLOPS "
            f"@ {best.size}x{best.size}, CV {best.cv_percent:.1f}%{suffix}"
        )
    print("=" * 60)

    generate_github_issue_link(device_info, best_results, results, skipped, settings)
    return 0 if best_results else 1


if __name__ == "__main__":
    raise SystemExit(run_benchmark(parse_args()))
