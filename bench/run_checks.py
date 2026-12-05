# Runs the Python checks in bench/ and prints pass/fail. Run with the Python313 exe from
# any directory:
#
#   python bench/run_checks.py              # all checks (GPU ones are skipped without CUDA)
#   python bench/run_checks.py pfsp muon    # only checks whose name contains one of these
#   python bench/run_checks.py --consume    # also consume_equiv.py (slow; needs its saved models)
#
# Needs a built _sim and collision_meshes. golden_equiv.py runs only when a baseline exists
# (out/golden_base.npz, see its header). The C++ benches (bench/*.bat) and Modal aren't run
import argparse
import os
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join("out", "golden_base.npz")

# (script, needs CUDA, arguments)
CHECKS = [
    ("reward_viz_check.py", False, []),
    ("reward_tune_check.py", False, []),
    ("envixity_obs_check.py", False, []),
    ("golden_equiv.py", False, ["--compare", GOLDEN]),
    ("bradley_terry_check.py", False, []),
    ("pfsp_check.py", False, []),
    ("versions_load_check.py", False, []),
    ("vast_check.py", False, []),
    ("graph_race_check.py", True, []),
    ("muon_check.py", True, []),
    ("stacked_check.py", True, []),
    ("exploiter_smoke.py", True, []),
]


def main():
    parser = argparse.ArgumentParser(description="Runs the Python checks in bench/")
    parser.add_argument("names", nargs="*", help="only checks whose name contains one of these")
    parser.add_argument("--consume", action="store_true", help="also run consume_equiv.py (GPU)")
    args = parser.parse_args()

    checks = CHECKS + ([("consume_equiv.py", True, [])] if args.consume else [])
    if args.names:
        checks = [c for c in checks if any(n in c[0] for n in args.names)]
        if not checks:
            sys.exit(f"No check matches {args.names}")

    cuda = torch.cuda.is_available()
    results = []
    for script, needsCuda, extra in checks:
        skip = None
        if needsCuda and not cuda:
            skip = "no CUDA"
        elif script == "golden_equiv.py" and not os.path.isfile(os.path.join(ROOT, GOLDEN)):
            skip = f"no baseline {GOLDEN}"
        if skip:
            results.append((script, f"SKIP ({skip})"))
            continue

        print(f"Running {script}...", flush=True)
        started = time.time()
        # The checks expect the repo root as the working directory
        run = subprocess.run([sys.executable, os.path.join("bench", script), *extra], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"}, encoding="utf-8")
        if run.returncode:
            print("\n".join(run.stdout.splitlines()[-30:]))
        results.append((script, f"{'FAIL' if run.returncode else 'PASS'} ({time.time() - started:.0f}s)"))

    print()
    for script, result in results:
        print(f"{script:28}{result}")
    sys.exit(1 if any(r.startswith("FAIL") for _, r in results) else 0)


if __name__ == "__main__":
    main()
