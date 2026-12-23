import ctypes, struct, sys
from pathlib import Path

here = Path(__file__).resolve().parent
eng = ctypes.CDLL(str(here / "libhsa_engine.so"))
eng.hs_init.restype = ctypes.c_int
eng.hs_load.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong]
eng.hs_load.restype = ctypes.c_int
eng.hs_symbol_names.argtypes = [ctypes.c_char_p, ctypes.c_int]
eng.hs_get_kernel.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
eng.hs_get_kernel.restype = ctypes.c_int
eng.hs_malloc.argtypes = [ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_uint64)]
eng.hs_malloc.restype = ctypes.c_int
eng.hs_h2d.argtypes = [ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_ulonglong]
eng.hs_h2d.restype = ctypes.c_int
eng.hs_d2h.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong]
eng.hs_d2h.restype = ctypes.c_int
eng.hs_sync.restype = ctypes.c_int
eng.hs_info.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
eng.hs_launch.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
eng.hs_launch.restype = ctypes.c_int

rc = eng.hs_init()
print("init", rc, flush=True)
info = (ctypes.c_ulonglong * 5)()
eng.hs_info(info)
print("info queue,have_vram,have_fine,have_karg,nsym =", list(info), flush=True)
code = (here / "device.bin").read_bytes()
buf = ctypes.create_string_buffer(code, len(code))
rc = eng.hs_load(ctypes.cast(buf, ctypes.c_void_p), len(code))
print("load", rc, flush=True)
sb = ctypes.create_string_buffer(4096)
eng.hs_symbol_names(sb, 4096)
print(sb.value.decode().replace("\n", " | "), flush=True)

def get(name):
    k = ctypes.c_uint64(); a = ctypes.c_uint32(); b = ctypes.c_uint32(); c = ctypes.c_uint32()
    rc = eng.hs_get_kernel(name.encode(), ctypes.byref(k), ctypes.byref(a), ctypes.byref(b), ctypes.byref(c))
    print("get", name, rc, k.value, "ksz", a.value, "gsz", b.value, "psz", c.value, flush=True)
    return k.value, a.value, b.value, c.value

def hmalloc(n):
    p = ctypes.c_uint64()
    rc = eng.hs_malloc(n, ctypes.byref(p))
    print("malloc", n, rc, hex(p.value), flush=True)
    assert rc == 0, rc
    return p.value

def h2d(dst, data):
    arr = (ctypes.c_char * len(data)).from_buffer_copy(data)
    rc = eng.hs_h2d(dst, arr, len(data))
    print("h2d", len(data), rc, flush=True)
    assert rc == 0, rc

def d2h(n, src):
    arr = (ctypes.c_char * n)()
    rc = eng.hs_d2h(arr, src, n)
    print("d2h", n, rc, flush=True)
    assert rc == 0, rc
    return bytes(arr)

p = hmalloc(4096)
h2d(p, b"\xAA" * 4096)
out = d2h(4096, p)
print("t1 fill_aa_ok", out == b"\xAA" * 4096, "nonzero", sum(1 for x in out if x), flush=True)
h2d(p, b"\x00" * 4)
out = d2h(4096, p)
print("t2 zero4_ok", out[:4] == b"\x00" * 4, "rest_aa", out[4:] == b"\xAA" * 4092, "nonzero", sum(1 for x in out if x), flush=True)
pat = struct.pack("<8f", 1.0, -2.5, 3.25, 0.0, 1e-3, 1e3, -0.0, 7.0)
h2d(p, pat)
out = d2h(len(pat), p)
print("t3 float_ok", out == pat, struct.unpack("<8f", out), flush=True)

n = 256
src_h = struct.pack("<%dH" % n, *([0x3c00, 0x4000, 0xc000, 0x4200] * (n // 4)))
dsrc = hmalloc(2 * n)
ddst = hmalloc(4 * n)
h2d(dsrc, src_h)
h2d(ddst, b"\x00" * (4 * n))
kobj, ksz, gsz, psz = get("unpack_fp16_kernel")
kbuf = (ctypes.c_ubyte * 64)()
ctypes.memmove(ctypes.addressof(kbuf), struct.pack("<QQi", dsrc, ddst, n), 24)
rc = eng.hs_launch(kobj, (n + 255) // 256, 1, 1, 256, 1, 1, gsz, psz, ctypes.addressof(kbuf), ksz)
print("launch unpack", rc, flush=True)
eng.hs_sync()
out = d2h(4 * n, ddst)
print("unpack first8", struct.unpack("<8f", out[:32]), flush=True)
print("unpack all ok", all(abs(v - [1.0, 2.0, -2.0, 33.0][i % 4]) < 1e-6 for i, v in enumerate(struct.unpack("<%df" % n, out))), flush=True)
print("SMOKE DONE", flush=True)