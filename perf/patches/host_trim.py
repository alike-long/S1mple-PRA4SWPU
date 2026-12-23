"""Host-side import trim for frozen R15A main.py (pure CPython plumbing; zero numeric change).

Removes the two heavyweight stdlib imports executed at `import main` time:
  * `from pathlib import Path`  -> os.path helpers  (pathlib pulls fnmatch/re/urllib/ipaddress)
  * `import ast`                -> small literal NPY-header parser (no eval)

Everything else (kernels, weights, buffers, thresholds, control flow) is untouched.
Exposes patch_trim(src: str) -> str so the BW A/B runner (compare_multi.py) can import it.
Run `python host_trim.py` for local validation (anchor check, py_compile, parser parity, import timing).
"""
import hashlib
import io
import os
import subprocess
import sys
import shutil
import tempfile
import time
import zipfile

R15A_SHA = "05cf78064c448c427de66c318100ba714992849e9046288b2466f9262b3f9f2d"

_HELPER = '''def _pkg_file(name):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


def _parse_npy_header(text):
    t = "".join(text.split())
    if not (t.startswith("{") and t.endswith("}")):
        raise ValueError("Unsupported NPY version")
    body = t[1:-1]
    items = []
    depth = 0
    cur = []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            if cur:
                items.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        items.append("".join(cur))
    out = {}
    for it in items:
        if ":" not in it:
            raise ValueError("Unsupported NPY version")
        k, v = it.split(":", 1)
        k = k.strip().strip("'\\"")
        if k == "descr":
            if len(v) < 2 or v[0] != v[-1] or v[0] not in "'\\"":
                raise ValueError("Unsupported NPY version")
            out["descr"] = v[1:-1]
        elif k == "fortran_order":
            if v not in ("True", "False"):
                raise ValueError("Unsupported NPY version")
            out["fortran_order"] = (v == "True")
        elif k == "shape":
            if not (v.startswith("(") and v.endswith(")")):
                raise ValueError("Unsupported NPY version")
            inner = v[1:-1]
            parts = [p for p in inner.split(",") if p != ""]
            try:
                out["shape"] = tuple(int(p) for p in parts)
            except ValueError:
                raise ValueError("Unsupported NPY version")
        else:
            raise ValueError("Unsupported NPY version")
    if "descr" not in out or "shape" not in out or "fortran_order" not in out:
        raise ValueError("Unsupported NPY version")
    return out
'''

_FIND_LIB_OLD = '''    def _find_lib(self, names, extra_dirs):
        for name in names:
            if "*" not in name:
                try:
                    return ctypes.CDLL(name)
                except OSError:
                    pass
            for d in extra_dirs:
                if d and Path(d).is_dir():
                    for cand in sorted(Path(d).glob(name)):
                        try:
                            return ctypes.CDLL(str(cand))
                        except OSError:
                            pass
        return None
'''

_FIND_LIB_NEW = '''    def _find_lib(self, names, extra_dirs):
        for name in names:
            if "*" not in name:
                try:
                    return ctypes.CDLL(name)
                except OSError:
                    pass
            for d in extra_dirs:
                if d and os.path.isdir(d):
                    try:
                        entries = sorted(os.listdir(d))
                    except OSError:
                        continue
                    if "*" in name:
                        pre, suf = name.split("*", 1)
                        cands = [e for e in entries if e.startswith(pre) and e.endswith(suf)]
                    else:
                        cands = [name] if name in entries else []
                    for cand in cands:
                        try:
                            return ctypes.CDLL(os.path.join(d, cand))
                        except OSError:
                            pass
        return None
'''


def _once(s, a, b):
    n = s.count(a)
    if n != 1:
        raise ValueError("anchor count %d: %r" % (n, a[:80]))
    return s.replace(a, b)


def patch_trim(src):
    # Only the runtime entry module needs trimming; build-time sources (build_kernel.py etc.) pass through.
    if "def read_nhw(" not in src or "def run_buffers(" not in src:
        return src
    if "def _parse_npy_header" in src:
        return src
    s = _once(src, "from pathlib import Path\n", "")
    s = _once(s, '            torch_lib = (Path(spec.origin).parent / "lib") if (spec and spec.origin) else None',
             '            torch_lib = os.path.join(os.path.dirname(spec.origin), "lib") if (spec and spec.origin) else None')
    s = _once(s, _FIND_LIB_OLD, _FIND_LIB_NEW)
    s = _once(s,
             '        dirs = [torch_lib, Path(dtk) / "lib", Path(dtk) / "hip/lib", "/opt/rocm/lib"]\n'
             '        if torch_lib and torch_lib.is_dir():\n'
             '            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")\n',
             '        dirs = [torch_lib, os.path.join(dtk, "lib"), os.path.join(dtk, "hip", "lib"), "/opt/rocm/lib"]\n'
             '        if torch_lib and os.path.isdir(torch_lib):\n'
             '            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")\n')
    s = _once(s,
             '        code = (Path(__file__).parent / "device.bin").read_bytes()\n',
             '        with open(_pkg_file("device.bin"), "rb") as _fh:\n'
             '            code = _fh.read()\n')
    s = _once(s,
             '        dirs = [torch_lib]\n'
             '        if torch_lib and torch_lib.is_dir():\n'
             '            if hasattr(os, "add_dll_directory"):\n'
             '                os.add_dll_directory(str(torch_lib))\n'
             '            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")\n',
             '        dirs = [torch_lib]\n'
             '        if torch_lib and os.path.isdir(torch_lib):\n'
             '            if hasattr(os, "add_dll_directory"):\n'
             '                os.add_dll_directory(torch_lib)\n'
             '            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")\n')
    s = _once(s,
             '        ptx = (Path(__file__).parent / "device.bin").read_bytes()\n',
             '        with open(_pkg_file("device.bin"), "rb") as _fh:\n'
             '            ptx = _fh.read()\n')
    s = _once(s,
             '"""Standard-library NPY I/O for contiguous float32 input and binary uint8 output."""\n'
             'import ast\nimport math\n',
             '"""Standard-library NPY I/O for contiguous float32 input and binary uint8 output."""\n'
             'import math\n\n\n' + _HELPER)
    s = _once(s, '        header = ast.literal_eval(f.read(size).decode("ascii").strip())',
             '        header = _parse_npy_header(f.read(size).decode("ascii").strip())')
    s = _once(s, '        root = Path(__file__).resolve().parent / "weights"',
             '        root = _pkg_file("weights")')
    s = _once(s, '                with (root / file).open("rb") as f:',
             '                with open(os.path.join(root, file), "rb") as f:')
    compile(s, "trimmed_main", "exec")
    return s


def _load_src(zip_path):
    raw = open(zip_path, "rb").read()
    if hashlib.sha256(raw).hexdigest() != R15A_SHA:
        raise ValueError("wrong frozen R15A.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return z.read("submission/main.py").decode("utf8")


def self_test(zip_path=None, py=sys.executable):
    zip_path = zip_path or os.environ.get("R15A_ZIP") or "R15A.zip"
    import ast
    import importlib.util

    src = _load_src(zip_path)
    out = patch_trim(src)
    print("trim patch: %d -> %d bytes" % (len(src), len(out)))
    assert "Path(" not in out and "pathlib" not in out and "ast." not in out
    compile(out, "trimmed_main", "exec")

    # --- parser parity against ast.literal_eval on numpy-generated headers ---
    import numpy as np
    specs = [
        (np.zeros((400, 128, 128), dtype="<f4"), False),
        (np.zeros((400, 128, 128), dtype="<f4"), True),
        (np.zeros((17, 125, 127), dtype="<f4"), False),
        (np.zeros((1,), dtype="<f4"), False),
        (np.zeros((3, 4, 5), dtype="<f4"), True),
        (np.zeros((400, 128, 128), dtype="u1"), False),
        (np.zeros((2, 2), dtype=">f4"), False),
    ]
    ns = {}
    exec(compile(out, "trimmed_main", "exec"), ns)
    for arr, fortran in specs:
        buf = io.BytesIO()
        np.save(buf, np.asfortranarray(arr) if fortran else arr, allow_pickle=False)
        raw = buf.getvalue()
        size = int.from_bytes(raw[8:10], "little")
        header = raw[10:10 + size].decode("ascii").strip()
        a = ast.literal_eval(header)
        b = ns["_parse_npy_header"](header)
        assert a == b, (a, b)
        assert type(a["shape"]) is type(b["shape"]) and a["descr"] == b["descr"]
    print("parser parity: OK (%d headers)" % len(specs))

    # --- end-to-end read_nhw parity: original vs trimmed (incl. mmap path & fortran path) ---
    td = tempfile.mkdtemp()
    try:
        orig_dir = os.path.join(td, "orig")
        trim_dir = os.path.join(td, "trim")
        os.makedirs(orig_dir); os.makedirs(trim_dir)
        open(os.path.join(orig_dir, "main.py"), "w", encoding="utf8").write(src)
        open(os.path.join(trim_dir, "main.py"), "w", encoding="utf8").write(out)
        def load(path):
            spec = importlib.util.spec_from_file_location("m_" + os.path.basename(path), path)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
        mo, mt = load(os.path.join(orig_dir, "main.py")), load(os.path.join(trim_dir, "main.py"))
        a = np.ascontiguousarray(np.random.default_rng(0).standard_normal((7, 5, 6)), dtype="<f4")
        p = os.path.join(td, "x.npy"); np.save(p, a, allow_pickle=False)
        ro, sh = mo.read_nhw(p); rt, sh2 = mt.read_nhw(p)
        assert sh == sh2 and memoryview(ro).tobytes() == memoryview(rt).tobytes()
        w1 = os.path.join(td, "o1.npy"); w2 = os.path.join(td, "o2.npy")
        mask = np.zeros((7, 5, 6), dtype="u1"); mask[0, 0, 0] = 1
        mo.write_nhw(w1, sh, memoryview(mask).cast("B")); mt.write_nhw(w2, sh2, memoryview(mask).cast("B"))
        assert open(w1, "rb").read() == open(w2, "rb").read()
        # bad inputs must still raise ValueError
        bad = os.path.join(td, "bad.npy"); open(bad, "wb").write(b"NOTNUMPY")
        for m in (mo, mt):
            try:
                m.read_nhw(bad); raise AssertionError("should raise")
            except ValueError:
                pass
        print("read_nhw/write_nhw parity: OK")
        # --- import-time comparison (fresh process each, best of 7) ---
        def bench(mod_dir):
            code = ("import sys,time;sys.path.insert(0,%r);t=time.perf_counter_ns();"
                    "import main;print((time.perf_counter_ns()-t)/1e6)") % mod_dir
            ts = []
            for _ in range(7):
                r = subprocess.run([py, "-I", "-B", "-c", code], capture_output=True, text=True)
                ts.append(float(r.stdout.strip().splitlines()[-1]))
            return min(ts), sorted(ts)[3]
        bo = bench(orig_dir); bt = bench(trim_dir)
        print("import main ms  original: min=%.2f med=%.2f | trimmed: min=%.2f med=%.2f | saved(min)=%.2f"
              % (bo[0], bo[1], bt[0], bt[1], bo[0] - bt[0]))
    finally:
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    self_test(*sys.argv[1:])
