"""공통 s08 규칙으로 지평별 독립 DCRNN을 학습·검증·평가합니다.

준비된 입력만 연결하며 다운로드·전처리·입력 수치 감사는 실행하지 않습니다.
동일 명령 재실행 시 완료 예측과 epoch 체크포인트를 자동 재사용합니다.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO))

INPUTS = ("panel.npz", "stations_master.parquet", "pairs_kr.parquet", "met_at_station.parquet",
          "terrain_station.parquet", "cohort_protocol.json", "met_asos_provenance.json")
RULES = ("optimal_groups.parquet", "optimization_manifest.json", "shap_groups.parquet")
HORIZONS = (0, 3, 6, 12)
TRAINING_MODE = "independent_per_horizon"
OWNER = ".optimized_work_owner.json"
LOCK = ".dcrnn_optimized.lock"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    """초기 경로 연결 기록은 final.config를 import하기 전에도 저장할 수 있습니다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".handoff-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def separate_paths(*paths):
    resolved = [Path(p).resolve() for p in paths]
    for i, left in enumerate(resolved):
        for right in resolved[i + 1:]:
            if left == right or left in right.parents or right in left.parents:
                raise ValueError("--inputs, --work, --results는 서로 독립된 경로여야 합니다")
    for path in paths:
        path = Path(path)
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError("입력·작업·결과 루트는 일반 디렉터리여야 합니다: " + str(path))
    return resolved


def initial_results_only(results):
    """첫 실행 실패의 JSON 진단만 보존하며, 기존 모델·임의 결과는 거절합니다."""
    results = Path(results)
    if not results.exists():
        return True
    for path in results.iterdir():
        if path.is_symlink():
            return False
        if path.name in set(RULES) | {LOCK}:
            if not path.is_file():
                return False
        elif path.name == "reports" and path.is_dir():
            for child in path.iterdir():
                if child.is_symlink() or child.name != "errors" or not child.is_dir():
                    return False
                if any(item.is_symlink() or not item.is_file() or item.suffix != ".json"
                       for item in child.iterdir()):
                    return False
        else:
            return False
    return True


def prepare_paths(inputs, work, results, rules):
    """원본 입력은 복사하지 않고 별도 작업 경로에 연결합니다."""
    source, work, results = separate_paths(inputs, work, results)
    rules = Path(rules).resolve()
    for name in INPUTS:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    for name in RULES:
        if not (rules / name).is_file():
            raise FileNotFoundError(rules / name)
    marker = work / OWNER
    stats = {name: dict(bytes=(source / name).stat().st_size,
                        mtime_ns=(source / name).stat().st_mtime_ns) for name in INPUTS}
    if marker.exists():
        if marker.is_symlink():
            raise ValueError("작업 소유권 기록이 심볼릭 링크입니다")
        owner = json.loads(marker.read_text(encoding="utf-8"))
        if (owner.get("schema") != "dcrnn-optimized-work-v1"
                or owner.get("purpose") != "optimized-common12"
                or owner.get("source_work") != str(source)
                or owner.get("source_stats") != stats
                or set(owner.get("inputs", {})) != set(INPUTS)):
            raise ValueError("입력 또는 작업 소유권이 다릅니다. 새 --work/--results를 사용하세요")
    else:
        if work.exists() and any(work.iterdir()):
            raise ValueError("기존 파일이 있는 작업 경로는 사용할 수 없습니다")
        if not initial_results_only(results):
            raise ValueError("기존 결과가 있는 경로는 사용할 수 없습니다")
        owner = dict(schema="dcrnn-optimized-work-v1", purpose="optimized-common12",
                     source_work=str(source), source_stats=stats,
                     inputs={name: sha256(source / name) for name in INPUTS})
    rule_hashes = {name: sha256(rules / name) for name in RULES}
    # 다른 규칙이 이미 있으면 단 하나도 덮어쓰지 않습니다.
    for name in RULES:
        dest = results / name
        if dest.is_symlink() or (dest.exists() and sha256(dest) != rule_hashes[name]):
            raise ValueError("이미 저장된 s08 규칙과 다릅니다: " + name)
    for name in INPUTS:
        dest = work / name
        if (dest.exists() or dest.is_symlink()) and not os.path.samefile(dest, source / name):
            raise ValueError("기존 입력 연결이 원본과 다릅니다: " + name)
    work.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    # 연결 도중 중단되어도 이 계획을 기준으로 나머지 연결만 재개합니다.
    if not marker.exists():
        atomic_json(marker, owner)
    for name in INPUTS:
        dest = work / name
        if not dest.exists():
            try:
                os.link(source / name, dest)
            except OSError:
                dest.symlink_to(source / name)
    for name in RULES:
        dest = results / name
        if not dest.exists():
            # 작은 동결 규칙만 복사합니다. 원본 관측자료 복사는 없습니다.
            fd, tmp = tempfile.mkstemp(prefix=".rule-", dir=results)
            os.close(fd)
            try:
                shutil.copyfile(rules / name, tmp)
                os.replace(tmp, dest)
            finally:
                Path(tmp).unlink(missing_ok=True)
    return owner["inputs"], rule_hashes


@contextmanager
def writer_lock(results):
    """OS 잠금은 프로세스 종료 시 해제되므로 재개를 막는 stale lock이 없습니다."""
    results = Path(results)
    if results.is_symlink():
        raise ValueError("결과 루트는 심볼릭 링크일 수 없습니다")
    results.mkdir(parents=True, exist_ok=True)
    path = results / LOCK
    if path.is_symlink():
        raise ValueError("실행 잠금은 심볼릭 링크일 수 없습니다")
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("같은 결과 경로에 DCRNN 실행기가 이미 실행 중입니다") from None
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def claim_namespace(C, R, targets, input_hashes, rule_hashes, device):
    value = dict(schema="dcrnn-optimized-handoff-v1", training_mode=TRAINING_MODE,
                 model="D", scheme="common", scenario="loso", seed=11,
                 horizons=list(HORIZONS), targets=targets, device=device,
                 code=R.code_fingerprint(), inputs=input_hashes, rules=rule_hashes)
    marker = C.RESULTS / "reports" / "optimized_namespace.json"
    if marker.exists():
        if marker.is_symlink() or json.loads(marker.read_text(encoding="utf-8")) != value:
            raise ValueError("코드·입력·규칙·장치·학습 방식이 다릅니다. 새 결과 경로가 필요합니다")
    elif any((C.RESULTS / name).exists() for name in ("checkpoints", "graph_training", "predictions")):
        raise ValueError("실행 방식 기록이 없는 기존 모델 결과를 재사용할 수 없습니다")
    else:
        R.atomic_json(marker, value)
    return value


def completed_unit(k, h, phase, targets):
    """완료 체크포인트의 scope·해시·행을 확인한 뒤에만 캐시를 버립니다."""
    import numpy as np
    import pandas as pd
    from final import config as C, features as F
    from final import runtime as R
    matches = []
    for path in sorted((C.RESULTS / "checkpoints").glob("*/manifest.json")):
        if path.is_symlink():
            raise ValueError("체크포인트 기록은 심볼릭 링크일 수 없습니다")
        context = json.loads(path.read_text(encoding="utf-8"))
        if (context.get("model") != "D" or context.get("setting") != f"optimized_k{k}"
                or context.get("scheme") != "common" or context.get("scenario") != "loso"
                or context.get("code") != R.code_fingerprint()
                or context.get("features") != F.inputs_fingerprint(True)
                or context.get("quick", False) or context.get("a_extended", False)
                or context.get("horizons") != list(HORIZONS)
                or context.get("common_targets") != targets):
            continue
        signature = R.digest(context)
        if path.parent.name != signature[:20]:
            raise ValueError("체크포인트 서명이 맞지 않습니다")
        unit = dict(held=targets, h=h, seed=11, phase=phase)
        stem = path.parent / R.digest(unit)
        meta, pred = stem.with_suffix(".json"), stem.with_suffix(".parquet")
        if not meta.exists() and not pred.exists():
            continue
        if (meta.is_symlink() or pred.is_symlink() or not meta.is_file() or not pred.is_file()):
            raise ValueError("완료 예측 파일과 메타데이터가 모두 필요합니다")
        info = json.loads(meta.read_text(encoding="utf-8"))
        if (info.get("signature") != signature or info.get("unit") != unit
                or info.get("sha256") != R.file_hash(pred)):
            raise ValueError("완료 예측 체크섬이 일치하지 않습니다")
        frame = pd.read_parquet(pred)
        expected = dict(model={"D_dcrnn"}, h={h}, station_key=set(targets), seed={11}, phase={phase},
                        setting={f"optimized_k{k}"}, scheme={"common"}, scenario={"loso"})
        if (frame.empty or len(frame) != info.get("rows")
                or any(set(frame[name]) != values for name, values in expected.items())
                or frame.duplicated(["station_key", "time_kst", "h"]).any()
                or not np.isfinite(frame.y_hat).all()):
            raise ValueError("완료 예측의 대상·지평·시드·단계가 다릅니다")
        matches.append(dict(path=str(pred.relative_to(C.RESULTS)), sha256=info["sha256"], rows=len(frame)))
    if len(matches) > 1:
        raise ValueError("여러 실행 문맥의 예측이 섞여 있습니다")
    return matches[0] if matches else None


def clean_feature_cache(k, h):
    from final import config as C, experiments as E
    owner = C.WORK / OWNER
    if C.WORK.is_symlink() or owner.is_symlink() or not owner.is_file():
        raise ValueError("별도 작업 경로의 소유권 기록이 필요합니다")
    record = json.loads(owner.read_text(encoding="utf-8"))
    if (record.get("schema") != "dcrnn-optimized-work-v1"
            or record.get("purpose") != "optimized-common12"
            or Path(record["source_work"]).resolve() == C.WORK.resolve()
            or Path(record["source_work"]).resolve() in C.WORK.resolve().parents
            or C.WORK.resolve() in Path(record["source_work"]).resolve().parents):
        raise ValueError("원본 입력 경로의 캐시는 정리할 수 없습니다")
    store = E.store_for(E.parse(f"optimized_k{k}"), horizon=h)
    path, base = Path(store.dir), C.WORK / "features"
    if (base.is_symlink() or path.is_symlink() or base.resolve().parent != C.WORK.resolve()
            or path.resolve().parent != base.resolve()
            or path.name != f"optimized_k{k}_h{h}_{store.fingerprint}"):
        raise ValueError("현재 policy/horizon 밖의 캐시는 정리할 수 없습니다")
    files = list(path.iterdir()) if path.exists() else []
    if any(p.is_symlink() or not p.is_file()
           or not p.name.endswith((".parquet", ".sel.npy", ".parquet.tmp", ".sel.npy.tmp")) for p in files):
        raise ValueError("예상하지 않은 캐시 항목이 있어 아무것도 삭제하지 않았습니다")
    size = sum(p.stat().st_size for p in files)
    if path.exists():
        shutil.rmtree(path)
    return dict(cache=path.name, files=len(files), bytes=size)


def publish_aggregates(k, targets):
    """완료 단위만 합칩니다. 추가 모델 적합이나 특징 생성은 하지 않습니다."""
    import pandas as pd
    from final import config as C, evaluate as V, experiments as E, runtime as R
    published = []
    for phase in ("val", "final"):
        units = [completed_unit(k, h, phase, targets) for h in HORIZONS]
        if any(unit is None for unit in units):
            continue
        frame = pd.concat([pd.read_parquet(C.RESULTS / u["path"]) for u in units], ignore_index=True)
        path = E.out_path("D", f"optimized_k{k}", "common", phase, "loso", targets=targets)
        R.atomic_parquet(path, frame)
        scores = V.score(frame)
        csv = C.RESULTS / "metrics" / f"D_optimized_k{k}_{phase}.csv"
        data = scores.to_csv(index=False).encode("utf-8")
        with R.atomic_output(csv, expected_bytes=len(data)) as stream:
            stream.write(data)
        published.append(str(path))
    return published


def run_sequence(ks, phases, targets, *, keep_feature_cache=False):
    from final import config as C, experiments as E, runtime as R
    from final.drive_backup import DriveBackup
    from final.failure_report import progress
    drive = DriveBackup.from_env(C.RESULTS)
    if drive is not None:
        drive.preflight()  # 백업을 요청하셨다면 연결 실패를 우회하지 않습니다.
    for k in ks:
        for h in HORIZONS:
            for phase in phases:
                R.ensure_disk_space(C.WORK)
                R.ensure_disk_space(C.RESULTS)
                progress(stage="optimized_dispatch", sequence_k=k, focus_horizon=h, phase=phase)
                print(f"START K={k} h={h} {phase}; mode={TRAINING_MODE}; seed=11; resume=on", flush=True)
                E.run("D", f"optimized_k{k}", scheme="common", phase=phase, scenario="loso",
                      seeds=(11,), targets=targets, resume=True, focus_horizon=h,
                      release_internal_cache=(phase == "val" and drive is not None and not keep_feature_cache))
                if completed_unit(k, h, phase, targets) is None:
                    raise ValueError("실행이 반환됐지만 유효한 완료 단위가 없습니다")
            pair = {p: completed_unit(k, h, p, targets) for p in ("val", "final")}
            # val만 실행한 경우 재학습에 필요한 기록·캐시는 모두 보존합니다.
            if all(pair.values()):
                receipt = None if drive is None else drive.backup(f"optimized K={k} h={h} val+final complete")
                if drive is not None and (not isinstance(receipt, dict) or receipt.get("status") != "verified"):
                    raise RuntimeError("검증된 Drive 백업 없이 캐시를 정리하지 않습니다")
                cleanup = None if keep_feature_cache else clean_feature_cache(k, h)
                R.atomic_json(C.RESULTS / "reports" / "optimized_horizons" / f"k{k}_h{h}.json",
                              dict(k=k, h=h, training_mode=TRAINING_MODE, completed=pair, drive=receipt, cleanup=cleanup))
        publish_aggregates(k, targets)
        if drive is not None:
            receipt = drive.backup(f"optimized K={k} aggregate complete")
            if not isinstance(receipt, dict) or receipt.get("status") != "verified":
                raise RuntimeError("집계 결과의 Drive 백업 검증이 완료되지 않았습니다")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="준비된 5개 입력과 JSON 2개가 있는 디렉터리")
    parser.add_argument("--work", type=Path, default=REPO / "work/dcrnn_optimized_independent_v1")
    parser.add_argument("--results", type=Path, default=REPO / "results/dcrnn_optimized_independent_v1")
    parser.add_argument("--rules", type=Path, default=REPO / "handoff/lightgbm_20261210/s08")
    parser.add_argument("--ks", nargs="+", type=int, choices=(64, 32), default=[64, 32])
    parser.add_argument("--phases", nargs="+", choices=("val", "final"), default=["val", "final"])
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--keep-feature-cache", action="store_true")
    args = parser.parse_args(argv)
    if len(args.ks) != len(set(args.ks)):
        parser.error("K를 중복 입력할 수 없습니다")
    if args.phases not in (["val"], ["final"], ["val", "final"]):
        parser.error("--phases는 val, final 또는 val final 순서로 입력하세요")
    return args


def main(argv=None):
    args = parse_args(argv)
    # config를 읽기 전에 모든 실행 경로·지평·장치를 확정합니다.
    separate_paths(args.inputs, args.work, args.results)
    os.environ["TSA_WORK"] = str(args.work.resolve())
    os.environ["TSA_RESULTS"] = str(args.results.resolve())
    os.environ["TSA_HORIZONS"] = ",".join(map(str, HORIZONS))
    if args.device == "auto":
        os.environ.pop("TSA_TORCH_DEVICE", None)
    else:
        os.environ["TSA_TORCH_DEVICE"] = args.device
    from final import config as C, runtime as R
    from final.common_protocol import DEFAULT_TARGETS, validate_targets
    from final.failure_report import failure_scope
    from final.model_cd import select_device
    targets = validate_targets(list(DEFAULT_TARGETS))
    with writer_lock(C.RESULTS):
        with failure_scope(dict(entrypoint="run_dcrnn_optimized", model="D", scheme="common",
                                targets=targets, training_mode=TRAINING_MODE)):
            R.ensure_disk_space(C.WORK)
            R.ensure_disk_space(C.RESULTS)
            hashes, rule_hashes = prepare_paths(args.inputs, C.WORK, C.RESULTS, args.rules)
            claim_namespace(C, R, targets, hashes, rule_hashes, select_device())
            return run_sequence(args.ks, args.phases, targets, keep_feature_cache=args.keep_feature_cache)


if __name__ == "__main__":
    raise SystemExit(main())
