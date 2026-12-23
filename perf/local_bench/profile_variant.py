"""Per-kernel CUDA-event profile of ANY R15A submission dir (local RTX 4060 only, NOT an official timer).

Same instrumentation as profiler.py, but parameterised so patched variants can be profiled.
Run original -> variant -> original back to back so both see the same GPU clock state.

    python profile_variant.py <submission_dir> <out.json>
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

LB = Path(r"E:\S1mple\R15A-100x-dice80\local-bench")
src = Path(sys.argv[1]).resolve()
out_json = Path(sys.argv[2]).resolve()
dst = out_json.parent / ("_profwork_" + out_json.stem)
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst / "submission")
s = (dst / "submission" / "main.py").read_text(encoding="utf8")


def once(a, b):
    global s
    assert s.count(a) == 1, (a[:60], s.count(a))
    s = s.replace(a, b)


once('        dev_id = int(device_str.split(":")[1]) if ":" in device_str else 0\n        self.backend = None',
     '        dev_id = int(device_str.split(":")[1]) if ":" in device_str else 0\n'
     '        self.backend = None\n        self._prof_names = {}\n        self._prof_events = []\n')
once('        if rc != 0:\n            raise RuntimeError(f"Missing kernel {name}")\n        return fn',
     '        if rc != 0:\n            raise RuntimeError(f"Missing kernel {name}")\n'
     '        self._prof_names[fn.value] = name.decode() if isinstance(name, bytes) else str(name)\n        return fn')
once('    def launch(self, fn, grid, block, args):\n        arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])',
     '    def launch(self, fn, grid, block, args):\n        _e0 = _e1 = None\n'
     '        if getattr(self.lib, "cuEventCreate", None) is not None:\n'
     '            try:\n'
     '                self.lib.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]; self.lib.cuEventCreate.restype = ctypes.c_int\n'
     '                self.lib.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]; self.lib.cuEventRecord.restype = ctypes.c_int\n'
     '                _e0 = ctypes.c_void_p(); _e1 = ctypes.c_void_p()\n'
     '                self.lib.cuEventCreate(ctypes.byref(_e0), 0); self.lib.cuEventCreate(ctypes.byref(_e1), 0)\n'
     '                self.lib.cuEventRecord(_e0, ctypes.c_void_p(0))\n'
     '            except Exception:\n                _e0 = _e1 = None\n'
     '        arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])')
once('        if rc != 0:\n            raise RuntimeError(f"Kernel launch failed rc={rc}")',
     '        if rc != 0:\n            raise RuntimeError(f"Kernel launch failed rc={rc}")\n'
     '        if _e0 is not None:\n            try:\n'
     '                self.lib.cuEventRecord(_e1, ctypes.c_void_p(0))\n'
     '                _k = fn.value if hasattr(fn, "value") else int(fn)\n'
     '                self._prof_events.append((self._prof_names.get(_k, "?"), _e0, _e1, tuple(getattr(a, "value", None) for a in args), grid))\n'
     '            except Exception:\n                pass')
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
        if name.startswith("conv3x3_s1_relu"):
            name = "s1 ci=%s h=%s co=%s" % (args[4], args[5], args[7])
        elif name.startswith("conv3x3_s2_relu"):
            name = "s2 ci=%s ih=%s co=%s" % (args[4], args[5], args[7])
        acc[name] += ms.value; cnt[name] += 1
    Path(out).write_text(json.dumps({"kernels": {k: [round(acc[k], 3), cnt[k]] for k in sorted(acc, key=lambda k: -acc[k])}}, indent=1))

def main(input_path: str, output_path: str, device: str) -> None:'''
once("def main(input_path: str, output_path: str, device: str) -> None:", prof_fn)
once("    write_nhw(output_path, shape, output)", "    write_nhw(output_path, shape, output)\n    _dump_prof(gpu if raw else None)")
(dst / "submission" / "main.py").write_text(s, encoding="utf8")
env = dict(os.environ, R15_PROF_OUT=str(out_json))
code = ("import sys,time\nsys.path.insert(0,'submission')\nfrom main import main\n"
        "t=time.perf_counter(); main(sys.argv[1], sys.argv[2], 'cuda:0'); print('main_ms', round((time.perf_counter()-t)*1000,1))")
p = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(LB / "input400.npy"), str(dst / "out.npy")],
                   cwd=str(dst), env=env, capture_output=True, text=True, timeout=180)
if p.returncode:
    raise SystemExit(p.stderr[-2000:])
d = json.loads(out_json.read_text())["kernels"]
s1 = sum(v[0] for k, v in d.items() if k.startswith("s1 "))
print("%-28s kernel total %6.1f ms | s1 total %6.1f ms" % (src.name, sum(v[0] for v in d.values()), s1))
shutil.rmtree(dst)
