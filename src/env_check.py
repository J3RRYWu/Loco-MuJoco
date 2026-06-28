"""Step 0 (part 1): print versions of every dependency BEFORE any pipeline code runs.

Run this first so we know exactly which solver path we are on (real Moco vs CasADi
fallback). In stage 1 `opensim` is expected to be MISSING -- that is fine, the offline
optimal trajectory is produced by CasADi (see offline_solve.py).
"""
import importlib
import sys


def main():
    print(f"{'python':<12} {sys.version.split()[0]}   ({sys.executable})")
    for mod in ["numpy", "scipy", "matplotlib", "mujoco", "casadi", "opensim"]:
        try:
            m = importlib.import_module(mod)
            print(f"{mod:<12} {getattr(m, '__version__', 'ok')}")
        except Exception as e:  # noqa: BLE001 - we want to report any import failure
            print(f"{mod:<12} MISSING ({type(e).__name__})")


if __name__ == "__main__":
    main()
