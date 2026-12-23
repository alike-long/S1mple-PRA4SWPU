"""Dice post-processing scan on the frozen R15A model via the hsa_c8 engine. Diagnostic only.
Threshold sweep is done by re-running inference with different CUTOFF values (deployed
semantics, no kernel change), then simple numpy morphology on the resulting masks.
No weights or numerics are changed."""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_multi as cm


def label8(mask):
    """8-connected component labels (numpy only; max-id propagation until stable)."""
    ids = np.where(mask, np.arange(1, mask.size + 1, dtype=np.int32).reshape(mask.shape), 0)
    lab = ids.copy()
    while True:
        new = lab.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sh = np.roll(np.roll(lab, dy, axis=1), dx, axis=2)
                if dy == -1:
                    sh[:, -1, :] = 0
                elif dy == 1:
                    sh[:, 0, :] = 0
                if dx == -1:
                    sh[:, :, -1] = 0
                elif dx == 1:
                    sh[:, :, 0] = 0
                new = np.maximum(new, sh)
        new = np.where(mask, new, 0)
        if np.array_equal(new, lab):
            break
        lab = new
    flat = lab.ravel()
    sizes = np.bincount(flat, minlength=mask.size + 1).astype(np.int64)
    return lab, sizes


def dilate8(mask):
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sh = np.roll(np.roll(mask, dy, axis=1), dx, axis=2)
            if dy == -1:
                sh[:, -1, :] = False
            elif dy == 1:
                sh[:, 0, :] = False
            if dx == -1:
                sh[:, :, -1] = False
            elif dx == 1:
                sh[:, :, 0] = False
            out |= sh
    return out


def main(r15a, data, labels, report):
    global np
    import numpy as np
    report = Path(report)
    if report.exists():
        raise FileExistsError(report)
    raw = cm.read_arch(r15a)
    x = np.load(data, mmap_mode="r", allow_pickle=False)
    y = np.load(labels, allow_pickle=False).astype(bool)
    info = dict(status="INCOMPLETE", purpose="frozen-model cutoff / morphology scan; diagnostic only",
                slurm_job=os.getenv("SLURM_JOB_ID"), node=os.getenv("SLURMD_NODENAME"),
                r15a_sha256=cm.SHA, frames=[1280, 1600], labels=int(y.sum()))
    with tempfile.TemporaryDirectory(prefix="r15-dice-") as tmp:
        work = Path(tmp); root = work / "arm"
        for member, payload in sorted(raw.items()):
            dst = root / member; dst.parent.mkdir(parents=True, exist_ok=True)
            if member == "submission/device.bin":
                continue
            if member == "submission/main.py":
                payload = cm.patch_hsa_c8_trim(payload.decode("utf8")).encode("utf8")
            elif member == "submission/build_kernel.py":
                payload = cm.patch_hsa_c8(payload.decode("utf8")).encode("utf8")
            dst.write_bytes(payload)
        sub = root / "submission"
        (sub / "hsa_engine.cpp").write_text(cm.HSA_CPP, encoding="utf8")
        subprocess.run([sys.executable, "-I", "-B", "build_kernel.py", "hip"], cwd=sub, check=True,
                       capture_output=True, text=True, timeout=110)
        dtk = os.environ.get("DTKROOT", "/public/software/compiler/dtk-25.04.2")
        subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-I", dtk + "/.hyhal/include",
                       "-L", dtk + "/lib", "-Wl,-rpath," + dtk + "/lib", "-o", "libhsa_engine.so",
                       "hsa_engine.cpp", "-lhsa-runtime64"], cwd=sub, check=True, capture_output=True, text=True, timeout=110)
        ip = work / "in.npy"; op = work / "out.npy"
        np.save(ip, np.ascontiguousarray(x[1280:1600], dtype="<f4"), allow_pickle=False)
        from importlib.util import spec_from_file_location, module_from_spec
        spec = spec_from_file_location("dice_target", sub / "main.py"); mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        info["cutoff"] = mod.CUTOFF

        def run(c):
            mod.CUTOFF = c
            t0 = time.perf_counter(); mod.main(str(ip), str(op), "cuda:0")
            return np.load(op, allow_pickle=False).astype(bool), time.perf_counter() - t0

        def score(p, yy):
            tp = int((p & yy).sum()); fp = int((p & ~yy).sum()); fn = int((~p & yy).sum())
            return dict(tp=tp, fp=fp, fn=fn, dice=2 * tp / (2 * tp + fp + fn), precision=tp / max(tp + fp, 1),
                        recall=tp / max(tp + fn, 1))

        def pooled(p):
            return dict(last320=score(p, y), last160=score(p[160:], y[160:]))

        m, secs = run(mod.CUTOFF)
        info["baseline"] = pooled(m); info["baseline_run_s"] = secs
        fr = []
        for i in range(320):
            inter = int((m[i] & y[i]).sum()); tot = int(m[i].sum() + y[i].sum())
            fr.append(2 * inter / tot if tot else 1.0)
        info["per_frame_mean_dice"] = dict(last320=float(np.mean(fr)), last160=float(np.mean(fr[160:])))
        sweep = {}
        masks = {}
        for c in [-3.0, -2.6, -2.4, -2.3, -2.2, -2.1, -2.0, -1.95, -1.9, -1.8, -1.75, -1.7, -1.6, -1.5, -1.4, -1.2, -1.0, -0.8, -0.5, 0.0]:
            mm, _ = run(c)
            masks[c] = mm
            sweep[str(c)] = pooled(mm)
        sweep["-1.85"] = info["baseline"]
        info["threshold_sweep"] = sweep
        best = max(sweep.items(), key=lambda kv: kv[1]["last320"]["dice"])
        info["best_last320"] = dict(cutoff=best[0], **best[1])
        best160 = max(sweep.items(), key=lambda kv: kv[1]["last160"]["dice"])
        info["best_last160"] = dict(cutoff=best160[0], **best160[1])
        try:
            lab, sizes = label8(m)
            morph = {}
            for k in (2, 3, 4, 6, 8, 12, 16, 24, 32, 64):
                keep = np.zeros(len(sizes), bool); keep[1:] = sizes[1:] >= k
                morph["rm_lt_%d" % k] = pooled(keep[lab])
            dil = dilate8(m)
            morph["dilate1"] = pooled(dil)
            lab_d, sizes_d = label8(dil)
            keep = np.zeros(len(sizes_d), bool); keep[1:] = sizes_d[1:] >= 8
            morph["dilate_then_rm_lt_8"] = pooled(keep[lab_d])
            info["morphology"] = morph
            info["components"] = dict(n=int(len(sizes) - 1),
                                       sizes_hist=[int((sizes[1:] < k).sum()) for k in (2, 4, 8, 16, 32, 64, 128)],
                                       single_px=int((sizes[1:] == 1).sum()))
            comb = {}
            for c in (-2.2, -1.9, -1.5):
                p = masks[c]
                lab, sizes = label8(p)
                keep = np.zeros(len(sizes), bool); keep[1:] = sizes[1:] >= 4
                comb[str(c)] = pooled(keep[lab])
            info["sweep_rm_lt_4"] = comb
        except Exception as exc:
            info["morphology_error"] = repr(exc)[:300]
    info["status"] = "DONE"
    report.write_text(json.dumps(info, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
