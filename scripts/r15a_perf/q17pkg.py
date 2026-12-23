"""Package-level check of the standalone hsa_c8_trim candidate: unzip -> build_kernel.py hip ->
build_engine.py -> fresh-process runs, compared with the untouched original R15A package.
The 5 validation cases must show 0 differing pixels; then 16 fresh-process pairs are timed."""
import hashlib, json, os, random, statistics, subprocess, sys, tempfile, time, zipfile

CHILD = """import sys,time
sys.path.insert(0,'submission')
from main import main
main(sys.argv[1],sys.argv[2],'cuda:0')
print('RETURN',int('torch' in sys.modules),flush=True)
"""


def digest(b):
    return hashlib.sha256(b).hexdigest()


def run(cand_zip, orig_zip, data, report):
    import numpy as np
    if os.path.exists(report):
        raise FileExistsError(report)
    info = dict(status="INCOMPLETE", purpose="package-level check of standalone hsa_c8_trim; not an official score",
                slurm_job=os.getenv("SLURM_JOB_ID"), node=os.getenv("SLURMD_NODENAME"),
                cand_zip_sha256=digest(open(cand_zip, "rb").read()), orig_zip_sha256=digest(open(orig_zip, "rb").read()),
                validation_differing_pixels={}, runs=[], build={})

    def put():
        tmp = report + ".partial"
        open(tmp, "w").write(json.dumps(info, indent=2) + "\n")
        os.replace(tmp, report)
    put()
    with tempfile.TemporaryDirectory(prefix="r15-pkg-") as tmp:
        arms = {}
        for arm, zp in (("original", orig_zip), ("candidate", cand_zip)):
            root = os.path.join(tmp, arm)
            with zipfile.ZipFile(zp) as z:
                z.extractall(root)
            sub = os.path.join(root, "submission")
            for f in ("device.bin", "libhsa_engine.so"):
                p = os.path.join(sub, f)
                if os.path.exists(p):
                    os.remove(p)
            t0 = time.time()
            r = subprocess.run([sys.executable, "-I", "-B", "build_kernel.py", "hip"], cwd=sub, capture_output=True, text=True, timeout=200)
            info["build"][arm + "_kernel_rc"] = r.returncode
            if r.returncode:
                raise RuntimeError("build_kernel failed: " + (r.stderr or r.stdout)[-1500:])
            info["build"][arm + "_kernel_s"] = round(time.time() - t0, 2)
            info["build"][arm + "_binary"] = digest(open(os.path.join(sub, "device.bin"), "rb").read())
            if arm == "candidate":
                t0 = time.time()
                r = subprocess.run([sys.executable, "-I", "-B", "build_engine.py"], cwd=sub, capture_output=True, text=True, timeout=200)
                info["build"]["engine_rc"] = r.returncode
                info["build"]["engine_s"] = round(time.time() - t0, 2)
                if r.returncode or not os.path.exists(os.path.join(sub, "libhsa_engine.so")):
                    raise RuntimeError("build_engine failed: " + (r.stderr or r.stdout)[-1500:])
                info["build"]["engine_sha256"] = digest(open(os.path.join(sub, "libhsa_engine.so"), "rb").read())
                info["build"]["main_sha256"] = digest(open(os.path.join(sub, "main.py"), "rb").read())
            put()
            arms[arm] = root

        def execute(arm, ip, out):
            if os.path.exists(out):
                os.remove(out)
            t0 = time.perf_counter_ns()
            p = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD, ip, out], cwd=arms[arm], capture_output=True, text=True, timeout=60)
            ns = time.perf_counter_ns() - t0
            if p.returncode or p.stdout.splitlines().count("RETURN 0") != 1:
                raise RuntimeError(arm + " failed rc=%d %s" % (p.returncode, p.stderr[-800:]))
            return np.load(out, allow_pickle=False), ns
        x = np.load(data, mmap_mode="r", allow_pickle=False)
        idx = np.random.default_rng(20261222).permutation(np.arange(1200, 1600)).tolist()
        ip = os.path.join(tmp, "input.npy")
        for tag, ids in (("val320", list(range(1280, 1600))), ("speed400", idx), ("tail399", idx[:399]), ("tail401", idx + [1199])):
            np.save(ip, np.ascontiguousarray(x[ids], dtype="<f4"), allow_pickle=False)
            a, _ = execute("original", ip, os.path.join(tmp, "a.npy"))
            b, _ = execute("candidate", ip, os.path.join(tmp, "b.npy"))
            info["validation_differing_pixels"][tag] = int(np.count_nonzero(a != b)); put()
        a = np.ascontiguousarray(x[idx[:17]], dtype="<f4")[:, :125, :127]
        np.save(ip, np.ascontiguousarray(a), allow_pickle=False)
        a, _ = execute("original", ip, os.path.join(tmp, "a.npy"))
        b, _ = execute("candidate", ip, os.path.join(tmp, "b.npy"))
        info["validation_differing_pixels"]["unaligned17"] = int(np.count_nonzero(a != b)); put()
        if any(info["validation_differing_pixels"].values()):
            raise ValueError("mask differs")
        np.save(ip, np.ascontiguousarray(x[idx], dtype="<f4"), allow_pickle=False)
        execute("original", ip, os.path.join(tmp, "a.npy")); execute("candidate", ip, os.path.join(tmp, "b.npy"))
        orders = [["original", "candidate"], ["candidate", "original"]] * 8
        random.Random(1517812).shuffle(orders)
        notes = []
        for i, order in enumerate(orders):
            t = {}
            for arm in order:
                _, t[arm] = execute(arm, ip, os.path.join(tmp, arm + ".npy"))
            notes.append(t)
            info["runs"].append(dict(round=i + 1, original_ns=t["original"], candidate_ns=t["candidate"])); put()
        info["summary"] = dict(
            original_mean_ms=statistics.mean(n["original"] for n in notes) / 1e6,
            candidate_mean_ms=statistics.mean(n["candidate"] for n in notes) / 1e6,
            median_paired_saved_ms=statistics.median((n["original"] - n["candidate"]) / 1e6 for n in notes),
            pairs_faster=sum(n["candidate"] < n["original"] for n in notes))
        info["status"] = "PASS"
    put()
    print("=== SUMMARY ===")
    print(json.dumps({k: info[k] for k in ("status", "build", "validation_differing_pixels", "summary")}, indent=1))


if len(sys.argv) != 5:
    raise SystemExit("q17pkg.py candidate.zip R15A.zip data.npy report.json")
run(*sys.argv[1:])
