#!/usr/bin/env python3
"""chen-signatures adapter for signature benchmarks"""

import json
import sys
import ctypes
from pathlib import Path
from typing import Any, Callable, Dict, Optional


def _preload_julia_libstdcxx() -> None:
    """
    Prefer Julia's bundled libstdc++ before importing juliacall-backed chen.

    Older Linux distributions can have a system libstdc++ that is too old for
    juliaup's Julia build. Loading Julia's copy first avoids a process-wide
    LD_LIBRARY_PATH requirement for this adapter.
    """
    if not sys.platform.startswith("linux"):
        return

    juliaup_dir = Path.home() / ".julia" / "juliaup"
    candidates = sorted(
        juliaup_dir.glob("julia-*/lib/julia/libstdc++.so.6"),
        reverse=True,
    )

    for candidate in candidates:
        try:
            ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            return
        except OSError:
            continue


_preload_julia_libstdcxx()

# Add src directory to path for common module
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
from common import BenchmarkAdapter


class ChenSignaturesAdapter(BenchmarkAdapter):
    """Adapter for chen-signatures library"""

    WORKER_SCOPE = "task"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # Import here to avoid import errors if not available
        import chen
        self.chen = chen

    @staticmethod
    def _path_batch(path: np.ndarray) -> np.ndarray:
        """Return float32 paths with an explicit leading batch axis, (B, N, d)."""
        paths = np.asarray(path, dtype=np.float32)
        if paths.ndim == 2:
            paths = paths[np.newaxis, ...]
        return paths

    @classmethod
    def _julia_batch(cls, path: np.ndarray) -> np.ndarray:
        """
        Return the batch in chen's NumPy layout: (N, d, B), column-major.

        chen converts its input with ``np.asfortranarray``; preparing that
        layout here keeps the conversion outside the timed region.
        """
        return np.asfortranarray(cls._path_batch(path).transpose(1, 2, 0))

    def run_signature(self, path: np.ndarray, d: int, m: int) -> Optional[Callable]:
        """
        Prepare signature computation kernel.

        Returns a closure that performs only the kernel (no setup). The whole
        batch is passed to ``chen.sig`` in one call.
        """
        paths = self._julia_batch(path)

        return lambda: self.chen.sig(paths, m)

    def run_logsignature(self, path: np.ndarray, d: int, m: int) -> Optional[Callable]:
        """
        Prepare logsignature computation kernel.

        Returns a closure that performs only the kernel (no setup).
        """
        # Check if logsig methods are available
        if not (hasattr(self.chen, "logsig") and hasattr(self.chen, "prepare_logsig")):
            return None

        # Setup phase (untimed): prepare basis and Julia-layout paths.
        paths = self._julia_batch(path)
        basis = self.chen.prepare_logsig(d, m)

        return lambda: self.chen.logsig(paths, basis)

    def run_sig_backprop(self, path: np.ndarray, d: int, m: int) -> Optional[Callable]:
        """
        Prepare signature backpropagation kernel.

        The forward pass on the whole (B, N, d) batch runs outside the timed
        region and records ChenSignatures' pullback. The closure times only
        the pullback applied to a fixed cotangent.

        ``chen.torch.sig``'s autograd backward releases its pullback after one
        use, so repeating ``torch.autograd.grad(..., retain_graph=True)`` is
        not possible. The kernel instead calls the same entry points that
        backward uses (``sig_fwd`` once, ``pull`` per call) and performs the
        same tensor conversions, which the Julia pullback permits repeatedly.
        """
        try:
            import torch
            import chen.torch as chen_torch
            from chen._julia import api, new_handle
        except ImportError:
            return None

        paths = np.ascontiguousarray(self._path_batch(path))
        path_t = torch.from_numpy(paths)
        B, N, d_path = path_t.shape
        L = self.chen.sig_length(d_path, m)

        # Untimed forward, as in chen.torch._SigFn.forward with grad enabled.
        x_julia = chen_torch._julia_layout(path_t)       # Julia (N, d, B)
        prec = chen_torch._prec(x_julia)
        output = torch.empty((B, L), dtype=x_julia.dtype)  # Julia (L, B)
        pullback = new_handle(
            api().sig_fwd,
            prec,
            output.data_ptr(),
            x_julia.data_ptr(),
            N,
            d_path,
            B,
            m,
            1,
        )
        x_shape = x_julia.shape
        cotangent = torch.as_tensor(
            self.random_cotangent(tuple(output.shape)),
            dtype=output.dtype,
        )

        def kernel():
            # Mirrors chen.torch._SigFn.backward.
            g = cotangent.detach().cpu().to(output.dtype).contiguous()
            xbar = torch.empty(x_shape, dtype=g.dtype)
            api().pull(pullback.h, g.data_ptr(), xbar.data_ptr(), None)
            return chen_torch._from_julia_layout(xbar)

        # Keep the forward buffers and handle alive with the closure.
        kernel._keepalive = (x_julia, output, pullback)
        return kernel

    def _run_benchmark(self) -> Optional[Dict[str, Any]]:
        """Execute the benchmark"""
        # Generate path
        path = self.make_path_input()

        # Select operation
        if self.operation == "signature":
            kernel = self.run_signature(path, self.d, self.m)
            method = "sig(batched)"
            path_type = "ndarray"
        elif self.operation == "logsignature":
            kernel = self.run_logsignature(path, self.d, self.m)
            method = "logsig(prepared,batched)"
            path_type = "ndarray"
        elif self.operation == "sig_backprop":
            kernel = self.run_sig_backprop(path, self.d, self.m)
            method = "signature.backward(random_cotangent,batched)"
            path_type = "torch"
        else:
            # Operation not supported
            return None

        if kernel is None:
            return None

        # Run manual timing loop
        t_ms, alloc_bytes, samples_ms = self.manual_timing_loop(kernel)

        # Format and return result
        return self.output_result(
            t_ms=t_ms,
            alloc_bytes=alloc_bytes,
            samples_ms=samples_ms,
            library="chen-signatures",
            method=method,
            path_type=path_type,
            language="python"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: run_chen.py '<json_config>'", file=sys.stderr)
        sys.exit(1)

    # Parse configuration from command line
    config = json.loads(sys.argv[1])

    # Create and run adapter
    adapter = ChenSignaturesAdapter(config)
    adapter.run()
