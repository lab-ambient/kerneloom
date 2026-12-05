"""Explicit execution targets and fixed-address I/O; never silently benchmark a fallback."""

import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .contracts import ContractError, inspect_model, read_json

PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "cuda_graph": "CUDAExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "qnn_htp": "QNNExecutionProvider",
    "qnn_gpu": "QNNExecutionProvider",
}


@dataclass(frozen=True)
class BackendConfig:
    backend: str = "cpu"
    threads: int = 1
    device_id: int = 0
    cuda_tf32: bool = False
    cuda_conv1d_pad_to_nc1d: bool = False
    cuda_prefer_nhwc: bool = False
    tensorrt_fp16: bool = False
    qnn_backend_path: str | None = None
    qnn_htp_fp16: bool = False
    qnn_graph_optimization_level: int = 0
    qnn_performance_mode: str = "default"
    workspace_bytes: int = 256 * 1024**2

    def validate(self):
        if self.backend not in PROVIDERS:
            raise ContractError("unsupported execution backend")
        for key, low, high in (
            ("threads", 1, 64),
            ("device_id", 0, 63),
            ("workspace_bytes", 1024**2, 8 * 1024**3),
        ):
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ContractError(f"invalid backend {key}")
        for key in (
            "cuda_tf32",
            "cuda_conv1d_pad_to_nc1d",
            "cuda_prefer_nhwc",
            "tensorrt_fp16",
            "qnn_htp_fp16",
        ):
            if type(getattr(self, key)) is not bool:
                raise ContractError(f"{key} must be boolean")
        nvidia = self.backend in ("cuda", "cuda_graph", "tensorrt")
        if not nvidia and (self.cuda_tf32 or self.cuda_conv1d_pad_to_nc1d or self.cuda_prefer_nhwc):
            raise ContractError("CUDA options require an NVIDIA backend")
        if self.backend != "tensorrt" and self.tensorrt_fp16:
            raise ContractError("tensorrt_fp16 requires TensorRT")
        if self.backend.startswith("qnn_"):
            if (
                not isinstance(self.qnn_backend_path, str)
                or not Path(self.qnn_backend_path).is_file()
            ):
                raise ContractError("QNN requires an existing explicit backend shared-library path")
            library = "QnnHtp" if self.backend == "qnn_htp" else "QnnGpu"
            if Path(self.qnn_backend_path).name not in (library + ".dll", "lib" + library + ".so"):
                raise ContractError("QNN backend library name does not match the requested target")
        elif self.qnn_backend_path is not None:
            raise ContractError("QNN library supplied for a non-QNN backend")
        if (
            type(self.qnn_graph_optimization_level) is not int
            or not 0 <= self.qnn_graph_optimization_level <= 3
        ):
            raise ContractError("qnn_graph_optimization_level must be an integer 0..3")
        if self.qnn_performance_mode not in (
            "default",
            "balanced",
            "burst",
            "sustained_high_performance",
            "high_performance",
            "high_power_saver",
            "low_balanced",
            "low_power_saver",
            "power_saver",
        ):
            raise ContractError("invalid QNN performance mode")
        if self.backend != "qnn_htp" and (
            self.qnn_htp_fp16
            or self.qnn_graph_optimization_level != 0
            or self.qnn_performance_mode != "default"
        ):
            raise ContractError("HTP tuning options require qnn_htp")

    def providers(self):
        self.validate()
        cuda = {
            "device_id": str(self.device_id),
            "use_tf32": str(int(self.cuda_tf32)),
            "cudnn_conv1d_pad_to_nc1d": str(int(self.cuda_conv1d_pad_to_nc1d)),
            "prefer_nhwc": str(int(self.cuda_prefer_nhwc)),
            "enable_cuda_graph": str(int(self.backend == "cuda_graph")),
            "gpu_mem_limit": str(self.workspace_bytes),
        }
        if self.backend == "cpu":
            return [(PROVIDERS[self.backend], {})]
        if self.backend in ("cuda", "cuda_graph"):
            return [(PROVIDERS[self.backend], cuda)]
        if self.backend == "tensorrt":
            # CUDA is an explicit allowed partition target; CPU is not.
            return [
                (
                    PROVIDERS[self.backend],
                    {
                        "device_id": str(self.device_id),
                        "trt_fp16_enable": str(int(self.tensorrt_fp16)),
                        "trt_int8_enable": "0",
                        "trt_max_workspace_size": str(self.workspace_bytes),
                        "trt_engine_cache_enable": "0",
                        "trt_timing_cache_enable": "0",
                    },
                ),
                ("CUDAExecutionProvider", cuda),
            ]
        qnn = {"backend_path": self.qnn_backend_path}
        if self.backend == "qnn_htp":
            qnn.update(
                enable_htp_fp16_precision=str(int(self.qnn_htp_fp16)),
                # Keep graph-I/O Q/DQ in QNN; the default CPU offload conflicts with strict offload.
                offload_graph_io_quantization="0",
                htp_graph_finalization_optimization_mode=str(self.qnn_graph_optimization_level),
                htp_performance_mode=self.qnn_performance_mode,
            )
        return [("QNNExecutionProvider", qnn)]


def placement_audit(events, config):
    """Registration alone is not evidence that kernels executed on the requested EP."""
    counts = Counter(
        e["args"]["provider"]
        for e in events
        if e.get("cat") == "Node" and e.get("args", {}).get("provider")
    )
    allowed = {p for p, _ in config.providers()}
    requested = PROVIDERS[config.backend]
    return {
        "kernel_event_counts": dict(counts),
        "allowed_providers": sorted(allowed),
        "requested_provider_observed": counts[requested] > 0,
        "unexpected_providers": sorted(set(counts) - allowed),
        "verified": bool(counts) and counts[requested] > 0 and set(counts) <= allowed,
        "scope": "ORT partition execution evidence; not physical power, utilization or NPU-internal telemetry",
    }


class BackendRunner:
    """Single-caller runner. CUDA graphs use one fixed shape/address set for their lifetime."""

    def __init__(self, model, config, profile_prefix=None):
        self.config = config
        self.info = inspect_model(model)
        requested = config.providers()
        missing = {p for p, _ in requested} - set(ort.get_available_providers())
        if missing:
            raise ContractError("execution provider unavailable: " + ", ".join(sorted(missing)))
        options = ort.SessionOptions()
        options.intra_op_num_threads = config.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        if config.backend != "cpu":
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        if profile_prefix is not None:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile_prefix)
        start = time.perf_counter_ns()
        self.session = ort.InferenceSession(str(model), options, providers=requested)
        self.load_ms = (time.perf_counter_ns() - start) / 1e6
        self.session.disable_fallback()
        if not {p for p, _ in requested} <= set(self.session.get_providers()):
            raise ContractError("ORT initialized a fallback instead of the requested provider")
        self._lock = threading.Lock()
        self.binding = self.session.io_binding()
        device = "cuda" if config.backend in ("cuda", "cuda_graph", "tensorrt") else "cpu"
        self.device = device
        total = sum(
            int(np.prod(s["shape"])) * np.dtype(s["dtype"]).itemsize
            for kind in ("inputs", "outputs")
            for s in self.info[kind].values()
        )
        if total > 64 * 1024**2:
            raise ContractError("fixed I/O buffers exceed 64 MiB")
        self.buffers = {}
        for kind in ("inputs", "outputs"):
            self.buffers[kind] = {}
            for name, spec in self.info[kind].items():
                value = ort.OrtValue.ortvalue_from_numpy(
                    np.zeros(spec["shape"], dtype=spec["dtype"]), device, config.device_id
                )
                self.buffers[kind][name] = value
                bind = (
                    self.binding.bind_ortvalue_input
                    if kind == "inputs"
                    else self.binding.bind_ortvalue_output
                )
                bind(name, value)
        self.boundary = (
            "device-resident bound forward; excludes host/device input and output copies"
            if device == "cuda"
            else "host-bound forward; provider-internal accelerator transfers remain included"
        )

    def _validate_feed(self, feed):
        if set(feed) != set(self.info["inputs"]):
            raise ContractError("input bindings differ")
        for name, spec in self.info["inputs"].items():
            a = feed[name]
            if (
                not isinstance(a, np.ndarray)
                or list(a.shape) != spec["shape"]
                or a.dtype != np.dtype(spec["dtype"])
            ):
                raise ContractError("input shape/dtype differs from the fixed model contract")
            if not a.flags.c_contiguous or not np.isfinite(a).all():
                raise ContractError("inputs must be finite and contiguous")

    def _prepare(self, feed):
        for name, array in feed.items():
            self.buffers["inputs"][name].update_inplace(array)
        self.binding.synchronize_inputs()

    def _bound_run(self):
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()

    def _outputs(self):
        arrays = [self.buffers["outputs"][n].numpy() for n in self.info["outputs"]]
        # CUDA numpy() already transfers into new host arrays; CPU numpy() can alias.
        return [a.copy() for a in arrays] if self.device == "cpu" else arrays

    def run(self, feed, mode="bound"):
        self._validate_feed(feed)
        if mode not in ("bound", "host"):
            raise ContractError("mode must be bound or host")
        if not self._lock.acquire(blocking=False):
            raise ContractError("backend runner is single-caller; use a separate session")
        try:
            if mode == "host" and self.config.backend != "cuda_graph":
                values = self.session.run(None, feed)
            else:
                self._prepare(feed)
                self._bound_run()
                # Copy every output so callers never retain a reused output buffer.
                values = self._outputs()
            if any(not np.isfinite(a).all() for a in values):
                raise ContractError("backend produced non-finite outputs")
            return dict(zip(self.info["outputs"], values, strict=True))
        finally:
            self._lock.release()

    def time_call(self, feed, mode):
        self._validate_feed(feed)
        if mode not in ("bound", "host"):
            raise ContractError("mode must be bound or host")
        if not self._lock.acquire(blocking=False):
            raise ContractError("backend runner is single-caller; use a separate session")
        try:
            if mode == "bound":
                self._prepare(feed)
                start = time.perf_counter_ns()
                self._bound_run()
            else:
                start = time.perf_counter_ns()
                if self.config.backend == "cuda_graph":
                    self._prepare(feed)
                    self._bound_run()
                    self._outputs()
                else:
                    self.session.run(None, feed)
            return (time.perf_counter_ns() - start) / 1e6
        finally:
            self._lock.release()

    def finish_profile(self):
        path = self.session.end_profiling()
        if not path:
            raise ContractError("placement profiling was not enabled")
        result = placement_audit(read_json(path), self.config)
        result["profile_file"] = Path(path).name
        result["provider_options"] = self.session.get_provider_options()
        result["config"] = asdict(self.config)
        return result
