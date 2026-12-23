import os, sys, subprocess
HOME = "/public/home/xdzs2026_b0555"
a = sys.argv[1] if len(sys.argv) > 1 else "q"
if a == "q":
    for cmd in (["/opt/gridview/slurm/bin/squeue", "-u", "xdzs2026_b0555"],
                ["/opt/gridview/slurm/bin/squeue", "--me", "-o", "%i %P %j %T %M %N"]):
        try:
            r = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            out, err = r.communicate()
            print("CMD", cmd[-1], "rc", r.returncode, flush=True)
            print(out.strip()[-1500:], flush=True)
            if err.strip():
                print("ERR", err.strip()[-500:], flush=True)
        except Exception as e:
            print("EXC", cmd, e, flush=True)
elif a == "ls":
    for p in sys.argv[2:]:
        try:
            print(p, os.path.isdir(p), sorted(os.listdir(p))[-12:] if os.path.isdir(p) else os.path.getsize(p), flush=True)
        except Exception as e:
            print(p, "ERR", e, flush=True)
elif a == "cat":
    p = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    print(open(p, "r", errors="replace").read()[-n:] if os.path.exists(p) else "MISSING " + p, flush=True)