"""Shared terrain-enabled selector run; no personal checkout or Python paths required."""
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def main():
    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    os.environ.setdefault("TSA_WORK", str(repo / "work" / "asos_final_terrain_v1"))
    os.environ.setdefault("TSA_RESULTS", str(repo / "results" / "asos_final_terrain_v1"))
    os.environ.setdefault("TSA_HORIZONS", "0,3,6,12")
    try:
        horizons = tuple(int(h.strip()) for h in os.environ["TSA_HORIZONS"].split(","))
    except ValueError:
        raise SystemExit("TSA_HORIZONS must be exactly 0,3,6,12 for this shared run.") from None
    if horizons != (0, 3, 6, 12):
        raise SystemExit("TSA_HORIZONS must be exactly 0,3,6,12 for this shared run.")

    from final.s08_optimize import main as run

    print("Shared s08: terrain required; model seed=11; h=0,3,6,12; rounds=800; stability resampling=0", flush=True)
    result = run(["--seed", "11", "--n-boot", "0", "--rounds", "800",
                  "--horizons", "0", "3", "6", "12", "--require-terrain"])
    if result == 0:
        print("S08 COMPLETE — share optimal_groups.parquet, optimization_manifest.json and shap_groups.parquet.", flush=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
