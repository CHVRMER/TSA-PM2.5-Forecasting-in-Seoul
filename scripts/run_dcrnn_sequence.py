"""Run each K's validation then final/test, reusing the existing Vast pipeline."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def positive_k(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("K must be a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("K must be a positive integer")
    return number


def stage_commands(ks, targets=None, prepare=False, skip_full=False):
    """Only the first K includes Local-Full; preparation runs at most once."""
    for index, k in enumerate(ks):
        settings = ([] if index or skip_full else ["full"]) + [f"nearest_k{k}", f"wind_k{k}"]
        for phase in ("val", "final"):
            command = ["--settings", *settings, "--phase", phase]
            if prepare and index == 0 and phase == "val":
                command.append("--prepare")
            if targets:
                command += ["--targets", *targets]
            yield k, phase, settings, command


def stamp(message):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds") + " " + message, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks", nargs="+", type=positive_k, default=[64, 32])
    parser.add_argument("--prepare", action="store_true", help="first invocation only: prepare before the first validation stage")
    parser.add_argument("--targets", nargs="+", help="optional explicit subset; default: all 120 LOSO targets")
    parser.add_argument("--skip-full", action="store_true", help="omit Local-Full in both validation and final/test")
    args = parser.parse_args(argv)
    if len(set(args.ks)) != len(args.ks):
        parser.error("List each K only once")
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault("TSA_WORK", str(root / "work/asos_final_terrain_v1"))
    os.environ.setdefault("TSA_RESULTS", str(root / "results/asos_final_terrain_v1"))
    os.environ.setdefault("TSA_HORIZONS", "0,3,6,12")
    from final.failure_report import failure_scope, progress
    started = time.monotonic()
    total = 2 * len(args.ks)
    with failure_scope({"entrypoint": "dcrnn_sequence", "model": "D", "stage": "sequence_import",
                        "ks": args.ks, "targets": args.targets}):
        from scripts.run_dcrnn_pipeline import main as pipeline
        stamp(f"SEQUENCE START: K={args.ks}; seed=11; h=0,3,6,12; targets="
              + (str(len(args.targets)) if args.targets else "all 120") + "; automatic resume=on")
        for ordinal, (k, phase, settings, command) in enumerate(
                stage_commands(args.ks, args.targets, args.prepare, args.skip_full), 1):
            progress(stage="sequence_dispatch", sequence_stage=ordinal, sequence_total=total,
                     sequence_k=k, phase=phase, settings=settings)
            label = "2023 validation" if phase == "val" else "2021-2023 refit + 2024 test"
            stamp(f"STAGE {ordinal}/{total} START: K={k}; {label}; settings={','.join(settings)}")
            stage_started = time.monotonic()
            try:
                code = pipeline(command)
                if not code and phase == "final":
                    progress(stage="sequence_export", sequence_k=k)
                    stamp(f"K={k} RESULTS EXPORT START: creating and verifying the Drive bundle")
                    from scripts.export_dcrnn_results import export_results
                    receipt = export_results(k, include_full=not args.skip_full, targets=args.targets)
                    if not isinstance(receipt, dict) or receipt.get("status") != "verified":
                        raise RuntimeError("Result export did not return verified Drive delivery")
                    stamp(f"K={k} RESULTS EXPORT COMPLETE: Drive bundle verified")
            except BaseException:
                stamp(f"STAGE {ordinal}/{total} FAILED: K={k}; phase={phase}; elapsed={time.monotonic()-stage_started:.1f}s; later stages were not started")
                stamp(f"SEQUENCE FAILED: total_elapsed={time.monotonic()-started:.1f}s; rerun the same command to resume")
                raise
            if code:
                progress(stage="sequence_stopped", returncode=code)
                stamp(f"STAGE {ordinal}/{total} STOPPED: exit={code}; elapsed={time.monotonic()-stage_started:.1f}s; later stages were not started")
                stamp(f"SEQUENCE STOPPED: total_elapsed={time.monotonic()-started:.1f}s; rerun the same command to resume")
                return code
            stamp(f"STAGE {ordinal}/{total} COMPLETE: K={k}; phase={phase}; elapsed={time.monotonic()-stage_started:.1f}s")
        stamp(f"SEQUENCE COMPLETE: {total}/{total} stages; total_elapsed={time.monotonic()-started:.1f}s")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
