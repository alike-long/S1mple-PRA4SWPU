"""Per-kernel / per-layer profiler for the R15A submission on a LOCAL CUDA GPU.

It copies the submission to a temp dir, inserts CUDA-event records around every kernel
launch, runs main(input, out, 'cuda:0') in a fresh child process, and prints accumulated
elapsed ms per layer. Useful for choosing where to spend kernel effort; numbers come from
the local NVIDIA card, NOT from the BW (Hygon DCU) judge.

Usage:
    python profile_kernels.py <submission_dir> <input.npy> <out_mask.npy> [--json out.json]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def make_profiled_copy(sub_dir: Path, dst: Path):
    shutil.copytree(sub_dir, dst / "submission")
    s = (dst / "submission" / "main.py").read_text(encoding="utf8")

    def once(a, b):
        nonlocal s
        if s.count(a) != 1:
            raise ValueError("anchor count %d: %r" % (s.count(a), a[:70]))
        s = s.replace(a, b)

    once('        dev_id = int(device_str.split(":")[1]) if ":" in device_str else 0\n        self.backend = None',
         '        dev_id = int(device_str.split(":")[1]) if ":" in device_str else 0\n'
         '        self.backend = None\n'
         '        self._prof_names = {}\n'
         '        self._prof_events = []\n')

    once('        if rc != 0:\n            raise RuntimeError(f"Missing kernel {name}")\n        return fn',
         '        if rc != 0:\n            raise RuntimeError(f"Missing kernel {name}")\n'
         '        self._prof_names[fn.value] = name.decode() if isinstance(name, bytes) else str(name)\n'
         '        return fn')

    once('    def launch(self, fn, grid, block, args):\n        arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])',
         '    def launch(self, fn, grid, block, args):\n'
         '        _e0 = _e1 = None\n'
         '        if getattr(self.lib, "cuEventCreate", None) is not None:\n'
         '            try:\n'
         '                self.lib.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]; self.lib.cuEventCreate.restype = ctypes.c_int\n'
         '                self.lib.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]\n'
         '                self.lib.cuEventRecord.restype = ctypes.c_int\n'
         '                _e0 = ctypes.c_void_p(); _e1 = ctypes.c_void_p()\n'
         '                self.lib.cuEventCreate(ctypes.byref(_e0), 0); self.lib.cuEventCreate(ctypes.byref(_e1), 0)\n'
         '                self.lib.cuEventRecord(_e0, ctypes.c_void_p(0))\n'
         '            except Exception:\n'
         '                _e0 = _e1 = None\n'
         '        arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])')

    once('        if rc != 0:\n            raise RuntimeError(f"Kernel launch failed rc={rc}")',
         '        if rc != 0:\n            raise RuntimeError(f"Kernel launch failed rc={rc}")\n'
         '        if _e0 is not None:\n'
         '            try:\n'
         '                self.lib.cuEventRecord(_e1, ctypes.c_void_p(0))\n'
         '                _k = fn.value if hasattr(fn, "value") else int(fn)\n'
         '                self._prof_events.append((self._prof_names.get(_k, "?"), _e0, _e1,\n'
         '                    tuple(getattr(a, "value", None) for a in args), grid))\n'
         '            except Exception:\n'
         '                pass')

    prof_fn = '''
def _dump_prof(gpu):
    import json
    from collections import defaultdict
    out = os.environ.get("R15_PROF_OUT")
    if not out or gpu is None or gpu.backend != "cuda":
        return
    acc = defaultdict(float); cnt = defaultdict(int)
    gpu.lib.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    gpu.lib.cuEventSynchronize.argtypes = [ctypes.c_void_p]
    for name, e0, e1, args, grid in gpu._prof_events:
        gpu.lib.cuEventSynchronize(e1)
        ms = ctypes.c_float()
        gpu.lib.cuEventElapsedTime(ctypes.byref(ms), e0, e1)
        if name == "conv3x3_s1_relu_kernel" and len(args) >= 8:
            name = "s1 ci=%s h=%s co=%s" % (args[4], args[5], args[7])
        elif name == "conv3x3_s2_relu_kernel" and len(args) >= 8:
            name = "s2 ci=%s ih=%s co=%s" % (args[4], args[5], args[7])
        elif name == "conv3x3_s1_relu_h8_kernel":
            name = "s1h8 (8x8, perf2)"
        elif name == "conv3x3_dil2_relu_tiled_kernel":
            name = "dil2t (8x8 tiled, perf2)"
        acc[name] += ms.value; cnt[name] += 1
    Path(out).write_text(json.dumps({"kernels": {k: [round(acc[k], 3), cnt[k]] for k in sorted(acc, key=lambda k: -acc[k])}}, indent=1))

def main(input_path: str, output_path: str, device: str) -> None:'''
    once("def main(input_path: str, output_path: str, device: str) -> None:", prof_fn)

    once("    write_nhw(output_path, shape, output)",
         "    write_nhw(output_path, shape, output)\n"
         "    _dump_prof(gpu if raw else None)")
    (dst / "submission" / "main.py").write_text(s, encoding="utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission")
    ap.add_argument("input")
    ap.add_argument("out")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sub = Path(a.submission).resolve()
    out = Path(a.out).resolve()
    js = Path(a.json).resolve() if a.json else out.with_suffix(".prof.json")
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("build_cuda.py")), str(sub)], check=True)
    with tempfile.TemporaryDirectory(prefix="r15prof-") as td:
        dst = Path(td)
        make_profiled_copy(sub, dst)
        env = dict(os.environ, R15_PROF_OUT=str(js))
        code = ("import sys,time\nsys.path.insert(0,'submission')\nfrom main import main\n"
                "t=time.perf_counter(); main(sys.argv[1], sys.argv[2], 'cuda:0')\n"
                "print('main_ms', round((time.perf_counter()-t)*1000,1))")
        p = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(a.input), str(out)],
                           cwd=str(dst), env=env, capture_output=True, text=True, timeout=300)
        print(p.stdout.strip())
        if p.returncode:
            print(p.stderr[-2000:]); raise SystemExit(1)
        d = json.loads(js.read_text())
        tot = sum(v[0] for v in d["kernels"].values())
        print("kernel total %.1f ms (local GPU)" % tot)
        for k, v in d["kernels"].items():
            print("%-30s %8.3f ms  x%d" % (k, v[0], v[1]))


if __name__ == "__main__":
    main()