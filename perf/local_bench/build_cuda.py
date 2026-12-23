"""Compile a local CUDA device.bin (CUBIN) for the R15A-style submission using torch's NVRTC.

Usage:
    python build_cuda.py <submission_dir>

Notes:
  * The submission's build_kernel.py JITs its HIP/CUDA kernel source through NVRTC from torch.
  * On a Windows torch wheel the torch/lib directory contains both `nvrtc64_*.dll` and
    `nvrtc64_*.alt.dll`; the `.alt` variant needs separate builtins and fails to compile,
    so this helper hides `.alt` entries from Path.glob().
  * device.bin built here is CUBIN for the LOCAL NVIDIA GPU only; the BW (Hygon DCU) judge
    uses the HSACO device.bin built on the target card.
"""
import sys
from pathlib import Path

sub = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(sub))
import build_kernel as bk  # noqa: E402

orig_glob = Path.glob


def _glob(self, pattern):
    items = list(orig_glob(self, pattern))
    if "nvrtc" in pattern:
        items = [p for p in items if ".alt." not in p.name]
    return iter(items)


Path.glob = _glob

dev = bk.DirectAccelerator("cuda")
if dev.backend != "cuda":
    raise SystemExit("CUDA init failed")
(sub / "device.bin").write_bytes(dev.compiled)
print("built", len(dev.compiled), "bytes ->", sub / "device.bin")