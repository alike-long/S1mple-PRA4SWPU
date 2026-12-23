"""Build libhsa_engine.so (the direct libhsa-runtime64 launcher used by main.py) from hsa_engine.cpp.
Run from submission/ with: python -I -B build_engine.py
No inputs or labels are used."""
import os
import subprocess
import sys

dtk = os.environ.get("DTKROOT") or "/public/software/compiler/dtk-25.04.2"
cmd = ["g++", "-O2", "-shared", "-fPIC", "-std=c++17",
       "-I", dtk + "/.hyhal/include", "-L", dtk + "/lib",
       "-Wl,-rpath," + dtk + "/lib", "-o", "libhsa_engine.so",
       "hsa_engine.cpp", "-lhsa-runtime64"]
r = subprocess.run(cmd, capture_output=True, text=True)
sys.stdout.write(r.stdout[-2000:])
sys.stderr.write(r.stderr[-2000:])
if r.returncode or not os.path.exists("libhsa_engine.so"):
    raise SystemExit("libhsa_engine.so build failed")
print("libhsa_engine.so built")
