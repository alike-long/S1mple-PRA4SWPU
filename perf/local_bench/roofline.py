"""Roofline check for the frozen s1/s2 conv stacks (no GPU needed).

Per-image multiply-accumulates are counted from the layer table in main.py's run_buffers,
then divided by the DCU per-kernel times (BW job 1509724: s1 53.6 ms, s2 12.35 ms for 400 images).
"""
import json
import struct
import sys

in_ch, c1, c2, c3, c4, c5 = (4, 16, 32, 64, 96, 160)


def npy_shape(path):
    with open(path, "rb") as f:
        f.read(8)
        n = struct.unpack("<H", f.read(2))[0]
        return eval(f.read(n))["shape"]  # own bench file


def main(input_path):
    n, h, w = npy_shape(input_path)
    hp, wp = h + (-h) % 16, w + (-w) % 16
    q, o, s = hp // 2, hp // 4, hp // 8
    u4, u3, u2, u1 = c4 // 2, c3 // 2, c2 // 2, c1 // 2
    rows = [
        ("enc1_0", in_ch, c1, hp, wp), ("enc1_1", c1, c1, hp, wp),
        ("enc2_1", c2, c2, q, q), ("enc3_1", c3, c3, o, o),
        ("enc4_1", c4, c4, s, s), ("br_post", c5, c5, 8, 8),
        ("dec4_0", u4 + c4, c4, s, s), ("dec4_1", c4, c4, s, s),
        ("dec3_0", u3 + c3, c3, o, o), ("dec3_1", c3, c3, o, o),
        ("dec2_0", u2 + c2, c2, q, q), ("dec2_1", c2, c2, q, q),
        ("dec1_0", u1 + c1, c1, hp, wp), ("dec1_1", c1, c1, hp, wp),
    ]
    downs = [("down2", c1, c2, q, q), ("down3", c2, c3, o, o), ("down4", c3, c4, s, s), ("down5", c4, c5, 8, 8)]
    out = {"shape": [n, h, w], "s1": [], "s1_mac": 0, "s2_mac": 0}
    for name, ci, co, hh, ww in rows:
        m = ci * co * hh * ww * 9
        out["s1"].append([name, m])
        out["s1_mac"] += m
    for name, ci, co, hh, ww in downs:
        out["s2_mac"] += ci * co * hh * ww * 9
    out["s1_gflop_400"] = 2 * out["s1_mac"] * 400 / 1e9
    out["s2_gflop_400"] = 2 * out["s2_mac"] * 400 / 1e9
    for t_ms in (53.6,):
        out["s1_tflops_measured"] = out["s1_gflop_400"] / t_ms
    out["s2_tflops_measured"] = out["s2_gflop_400"] / 12.35
    # time s1 would need at a given peak, assuming 100% of peak
    out["s1_ms_at_peak"] = {str(p): round(out["s1_gflop_400"] / p, 2) for p in (10, 15, 20, 25, 30)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
