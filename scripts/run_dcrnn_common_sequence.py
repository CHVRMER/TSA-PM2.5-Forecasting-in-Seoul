"""One DCRNN per setting/phase, twelve training-held-out sites, target-only outage."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from final.common_protocol import DEFAULT_TARGETS, DESIGN, validate_targets
from scripts.run_dcrnn_sequence import positive_k, stage_commands, stamp


def ensure_namespace(targets):
    from final import config as C
    from final.runtime import atomic_json
    marker = C.RESULTS / "reports" / "common_model_protocol.json"
    expected = dict(experiment_design=DESIGN, scheme="common", training_excluded_targets=sorted(targets),
                    evaluation_exclusion="current_target_only")
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != expected:
            raise ValueError("Common result directory belongs to another target set/protocol")
        return
    for name in ("checkpoints", "graph_training", "predictions"):
        directory = C.RESULTS / name
        if directory.exists() and any(p.is_file() for p in directory.rglob('*')):
            raise ValueError("Use a NEW common-model results directory; do not mix existing LOSO artifacts")
    atomic_json(marker, expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks", nargs="+", type=positive_k, default=[64, 32])
    parser.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.ks)) != len(args.ks):
        parser.error("List each K only once")
    try:
        targets = validate_targets(args.targets)
    except ValueError as error:
        parser.error(str(error))
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault("TSA_WORK", str(root / "work/asos_final_terrain_v1"))
    os.environ.setdefault("TSA_RESULTS", str(root / "results/asos_common12_gangdong_v1"))
    os.environ.setdefault("TSA_HORIZONS", "0,3,6,12")
    ensure_namespace(targets)
    from final.failure_report import failure_scope, progress
    with failure_scope(dict(entrypoint="dcrnn_common_sequence", model="D", scheme="common", targets=targets)):
        from scripts.run_dcrnn_pipeline import main as pipeline
        from scripts.export_dcrnn_results import export_results
        stamp("COMMON START: one model per setting/phase; twelve training-held-out sites; evaluation hides only current target; seed=11; patience=5")
        started = time.monotonic()
        for k, phase, settings, command in stage_commands(args.ks, targets, args.prepare, args.skip_full):
            progress(stage="common_sequence_dispatch", scheme="common", sequence_k=k, phase=phase, settings=settings)
            stamp(f"COMMON STAGE START: K={k}; phase={phase}; settings={','.join(settings)}")
            code = pipeline([*command, "--scheme", "common"])
            if code:
                return code
            if phase == "final":
                progress(stage="common_sequence_export", sequence_k=k)
                receipt = export_results(k, include_full=not args.skip_full, targets=targets, scheme="common")
                if not isinstance(receipt, dict) or receipt.get("status") != "verified":
                    raise RuntimeError("Common result ZIP was not verified on Drive")
                stamp(f"COMMON K={k} RESULTS VERIFIED; next K may start")
        stamp(f"COMMON COMPLETE: elapsed={time.monotonic()-started:.1f}s")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
