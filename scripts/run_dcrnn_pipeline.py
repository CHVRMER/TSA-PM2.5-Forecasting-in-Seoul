"""Run prepared/all-site DCRNN policies, recording preparation and training failures."""
import argparse
from collections import deque
import os
import re
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True


def prepare_step(module, extra=()):
    from final.failure_report import progress, sanitize
    progress(stage="prepare", module=module, output_tail=[])
    tail = deque(maxlen=40)
    process = subprocess.Popen([sys.executable, "-u", "-X", "utf8", "-m", module, *extra],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace")
    for line in process.stdout:
        safe = sanitize(line.rstrip())[:1024]
        tail.append(safe)
        print(safe, flush=True)
        progress(output_tail=list(tail))
    code = process.wait()
    if code:
        progress(returncode=code)
        raise RuntimeError(f"Preparation step {module} failed (exit {code}); see sanitized output_tail")


def setting_name(value):
    if value == "full" or re.fullmatch(r"(?:nearest|wind|optimized)_k[1-9][0-9]*", value):
        return value
    raise argparse.ArgumentTypeError("Use full, nearest_k<N>, wind_k<N> or optimized_k<N> with positive K")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare", action="store_true", help="first run only: prepare inputs before validation")
    ap.add_argument("--phase", choices=("val", "final"), default="val")
    ap.add_argument("--scheme", choices=("loso", "common"), default="loso")
    ap.add_argument("--settings", nargs="+", type=setting_name,
                    default=["full", "nearest_k8", "wind_k8", "optimized_k8"])
    ap.add_argument("--targets", nargs="+", help="optional explicit subset; default is all 120 LOSO targets")
    args = ap.parse_args(argv)
    if args.scheme == "common":
        if not args.targets or len(set(args.targets)) != 12 or len(args.targets) != 12:
            ap.error("common requires twelve explicit --targets")
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault("TSA_WORK", str(root / "work/asos_final_terrain_v1"))
    os.environ.setdefault("TSA_RESULTS", str(root / "results/asos_final_terrain_v1"))
    os.environ.setdefault("TSA_HORIZONS", "0,3,6,12")
    from final.failure_report import failure_scope, progress
    with failure_scope(dict(entrypoint="dcrnn_pipeline", model="D", phase=args.phase, targets=args.targets)):
        from final import config as C
        from final.drive_backup import DriveBackup
        drive = DriveBackup.from_env(C.RESULTS)
        if drive is None:
            raise ValueError("Set TSA_DRIVE_REMOTE before starting the full pipeline")
        drive.preflight()
        if args.prepare:
            for module in ("cohort", "s01_data", "s04_terrain", "s03_met", "features", "checks"):
                # features requires its explicit pair-building option.
                if module == "features":
                    prepare_step("final.features", ("--pairs",))
                else:
                    prepare_step("final." + module)
        from scripts.run_dcrnn_vast import main as train
        for setting in args.settings:
            progress(stage="training", setting=setting, module=None, output_tail=[])
            if setting.startswith("optimized_k"):
                for name in ("optimal_groups.parquet", "optimization_manifest.json", "shap_groups.parquet"):
                    if not (C.RESULTS / name).is_file():
                        raise ValueError("Missing s08 file in TSA_RESULTS: " + name)
            command = ["--setting", setting, "--phase", args.phase]
            if args.scheme != "loso":
                command += ["--scheme", args.scheme]
            command += ["--targets", *args.targets] if args.targets else ["--all-targets"]
            code = train(command)
            if code:
                return code
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
