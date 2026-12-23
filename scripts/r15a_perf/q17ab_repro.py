"""Official-mode reproducibility run: hsa_c8_trim alone (fresh process per pair, 16 pairs)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_multi as cm

cm.CANDIDATES = [("hsa_c8_trim", cm.patch_hsa_c8_trim)]

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("q17ab_repro.py R15A.zip official/data.npy new-report.json")
    cm.run(*sys.argv[1:])
