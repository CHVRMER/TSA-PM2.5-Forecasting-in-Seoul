"""Single-GPU Vast entrypoint with required Drive backup unless explicitly local-only."""
import argparse
import os
import re
from pathlib import Path
import sys

sys.dont_write_bytecode = True


def setting_name(value):
    if value == "full" or re.fullmatch(r"(?:nearest|wind|optimized)_k[1-9][0-9]*", value):
        return value
    raise argparse.ArgumentTypeError("Use full, nearest_k<N>, wind_k<N> or optimized_k<N> with positive K")


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setting", type=setting_name, default="nearest_k8")
    ap.add_argument("--phase", choices=("val", "final"), default="val")
    ap.add_argument("--scheme", choices=("loso", "common"), default="loso")
    scope = ap.add_mutually_exclusive_group()
    scope.add_argument("--targets", nargs="+")
    scope.add_argument("--all-targets", action="store_true", help="explicitly run all 120 frozen evaluation targets")
    ap.add_argument("--quick", action="store_true", help="small implementation check, not final performance")
    ap.add_argument("--local-only", action="store_true", help="explicitly disable Drive for this process")
    ap.add_argument("--no-resume", action="store_true", help="start training again; preserve older snapshots")
    a = ap.parse_args(argv)
    if a.scheme == "common" and (a.all_targets or not a.targets or len(a.targets) != 12 or len(set(a.targets)) != 12):
        ap.error("common requires twelve explicit --targets, not --all-targets")
    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    os.environ.setdefault("TSA_WORK", str(repo / "work/asos_final_terrain_v1"))
    os.environ.setdefault("TSA_RESULTS", str(repo / "results/asos_final_terrain_v1"))
    os.environ.setdefault("TSA_HORIZONS", "0,3,6,12")
    if os.environ["TSA_HORIZONS"] != "0,3,6,12":
        ap.error("TSA_HORIZONS must be 0,3,6,12 for the shared experiment")
    if a.local_only:
        os.environ.pop("TSA_DRIVE_REMOTE", None)
    elif not os.environ.get("TSA_DRIVE_REMOTE", "").strip():
        ap.error("Set TSA_DRIVE_REMOTE to your configured rclone Drive folder, or explicitly use --local-only")
    import torch
    if not torch.cuda.is_available():
        ap.error("CUDA is unavailable; use a CUDA PyTorch template before renting a long GPU run")
    from final.s08_optimize import require_terrain_inputs
    from final.drive_backup import DriveBackupError
    from final.runtime import LowDiskSpace
    from final.experiments import run
    from final.evaluate import score
    try:
        require_terrain_inputs()
        print("DCRNN: seed=11; h=0,3,6,12; epoch checkpoints=on; Drive=" + ("off (explicit)" if a.local_only else "required"), flush=True)
        out = run("D", a.setting, scheme=a.scheme, phase=a.phase, scenario="loso", seeds=(11,),
                  quick=a.quick, targets=None if a.all_targets else (a.targets or ["KR:111151"]),
                  resume=not a.no_resume)
    except (LowDiskSpace, DriveBackupError) as error:
        from final.failure_report import report_failure
        report_failure(error, {"stage": "launcher", "setting": a.setting, "phase": a.phase})
        print(f"STOPPED: {error}", flush=True)
        return 3
    print(score(out).round(3).to_string(index=False))
    return 0


def main(argv=None):
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from final.failure_report import failure_scope
    with failure_scope({"entrypoint": "run_dcrnn_vast", "stage": "launcher"}):
        return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
