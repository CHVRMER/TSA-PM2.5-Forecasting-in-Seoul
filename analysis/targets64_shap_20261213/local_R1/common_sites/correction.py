"""Reaggregate existing R1 SHAP with fixed common sites for each season contrast.

No training, model prediction, SHAP calculation, or source-file writes occur here.
Requires Python 3.10+, numpy, pandas and pyarrow; works on Windows and Unix.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

LABELS = ["cold", "warm", "spring", "summer", "autumn", "winter"]
PAIRS = [("cold", "warm"), *combinations(LABELS[2:], 2)]
HORIZONS = [0, 3, 6, 12]
ANCHOR = pd.Timestamp("1970-01-01", tz="Asia/Seoul")
VERSION = "r1-common-sites-calendar-blocks-v1"
ATOL = 1e-8  # Published CSVs contain 10 significant digits.


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_bytes(path: Path, data: bytes, min_free_gb: float = 3.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    needed = int(min_free_gb * 1e9) + 64 * 1024**2 + len(data)
    if shutil.disk_usage(path.parent).free <= needed:
        raise OSError(f"Insufficient free space for {path}; source files are preserved")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def dump(path: Path, value, floor=3.0):
    atomic_bytes(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"), floor)


def csv(path: Path, table: pd.DataFrame, floor=3.0):
    atomic_bytes(path, table.to_csv(index=False, float_format="%.12g").encode("utf-8-sig"), floor)


def season_labels(tau: pd.Series):
    checked(str(tau.dt.tz) == "Asia/Seoul", "Target timestamps must be Asia/Seoul")
    month = tau.dt.month.to_numpy()
    two = np.where((month >= 4) & (month <= 10), "warm", "cold")
    four = np.array(["winter", "spring", "summer", "autumn"])[month // 3 % 4]
    return two, four


def block_ids(tau: pd.Series):
    checked(str(tau.dt.tz) == "Asia/Seoul", "Block timestamps must be Asia/Seoul")
    return ((tau.dt.normalize() - ANCHOR).dt.days // 7).to_numpy(np.int64)


def expected_group(column: str, columns: list[str]):
    if column.startswith("CN_"):
        return "China"
    if column.startswith("cell"):
        suffix = column.split("_")[1]
        if suffix == "l0":
            return "Current"
        if suffix in {"l1", "l3", "l6"}:
            return "History"
        if suffix == "n":
            return "Network"
        if suffix in {"dz", "barrier"}:
            return "Terrain"
    lookup = {
        "Calendar": columns[:9], "Network": ["density_tier"],
        "Context": ["region_group", "coastal"],
        "Wind": "u10 v10 ws wd westerly calm wind_sector".split(),
        "Pressure": "psfc mslp d3_psfc d3_mslp".split(),
        "Weather": "t2m rh2m prcp prcp6h prcp_strict d3_t2m".split(),
        "Quality": "rain3h_complete rain3h_assumedzero_count rain3h_coverage_hours weather_donor_count".split(),
        "Terrain": "elev relief_1km relief_5km slope_deg urban_1km green_1km urban_3km green_3km coast_km".split(),
    }
    found = [group for group, names in lookup.items() if column in names]
    checked(len(found) == 1, f"Unclassified or duplicate group: {column}")
    return found[0]


def group_matrix(columns, dictionary):
    checked(len(columns) == len(set(columns)) == 287, "Expected the original 287 input columns")
    checked(dictionary.feature.tolist() == columns, "Dictionary feature order differs from R1")
    mapping = [expected_group(c, columns) for c in columns]
    checked(mapping == dictionary.group.tolist(), "Feature dictionary partition differs from compute.py")
    groups = list(dict.fromkeys(mapping))
    checked(len(groups) == 11, "Expected 11 mutually exclusive SHAP groups")
    matrix = np.array([[float(g == k) for k in groups] for g in mapping])
    checked(np.all(matrix.sum(axis=1) == 1), "Every feature must belong to exactly one group")
    return groups, matrix


def make_blocks(frame, net, groups):
    """Preserve season-boundary fragments of actual anchored calendar blocks."""
    days = block_ids(frame.tau)
    out = []
    for scheme, labels in (("two", LABELS[:2]), ("four", LABELS[2:])):
        values = frame[scheme].to_numpy()
        for label in labels:
            seasonal = values == label
            for block in np.unique(days[seasonal]):
                mask = seasonal & (days == block)
                entry = {"season_scheme": scheme, "season_label": label, "block_id": int(block),
                         "n": int(mask.sum())}
                for j, group in enumerate(groups):
                    entry[f"sum_abs__{group}"] = float(np.abs(net[mask, j]).sum())
                    entry[f"sum_signed__{group}"] = float(net[mask, j].sum())
                out.append(entry)
    return pd.DataFrame(out)


@dataclass
class SeasonBootstrap:
    counts: np.ndarray
    sums: np.ndarray
    values: np.ndarray
    blocks: np.ndarray

    @property
    def n(self):
        return self.counts.sum(axis=1)

    @property
    def n_blocks(self):
        return (self.counts > 0).sum(axis=1)

    @property
    def point(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.sums.sum(axis=1) / self.n[:, None]


def bootstrap_season(table, sites, groups, rng, n_boot=1000):
    blocks = np.sort(table.block_id.unique())
    checked(len(blocks) > 0, "Season has no blocks in the full 64-site source pool")
    count = np.zeros((len(sites), len(blocks)), dtype=np.float64)
    sums = np.zeros((len(sites), len(blocks), 2 * len(groups)), dtype=np.float64)
    site_position = {s: i for i, s in enumerate(sites)}
    block_position = {int(b): i for i, b in enumerate(blocks)}
    checked(not table.duplicated(["station_key", "block_id"]).any(), "Duplicate block statistics")
    columns = [f"sum_abs__{g}" for g in groups] + [f"sum_signed__{g}" for g in groups]
    ii = np.array([site_position[s] for s in table.station_key], dtype=int)
    jj = np.array([block_position[int(b)] for b in table.block_id], dtype=int)
    count[ii, jj] = table.n.to_numpy()
    sums[ii, jj] = table[columns].to_numpy(float)
    # Match legacy summary.py exactly: full-source season union and one RNG stream per h.
    weights = rng.multinomial(len(blocks), np.ones(len(blocks)) / len(blocks), size=n_boot)
    denominators = count @ weights.T
    with np.errstate(invalid="ignore", divide="ignore"):
        values = (weights @ sums) / denominators[:, :, None]
    return SeasonBootstrap(count, sums, values, blocks)


def evaluate_pair(left, right, common_ids, n_groups, n_boot=1000, min_blocks=5, min_valid=900):
    empty = np.full(2 * n_groups, np.nan)
    if not len(common_ids):
        return dict(left=empty.copy(), right=empty.copy(), delta=empty.copy(), lo=empty.copy(),
                    hi=empty.copy(), valid_reps=0, status="no_common_sites")
    left_mean = left.point[common_ids].mean(axis=0)
    right_mean = right.point[common_ids].mean(axis=0)
    delta = left_mean - right_mean
    if min(left.n_blocks[common_ids].min(), right.n_blocks[common_ids].min()) < min_blocks:
        return dict(left=left_mean, right=right_mean, delta=delta, lo=empty.copy(), hi=empty.copy(),
                    valid_reps=0, status="insufficient_blocks")
    # Fixed membership: one missing member invalidates the whole replicate; never nanmean.
    samples = left.values[common_ids].mean(axis=0) - right.values[common_ids].mean(axis=0)
    checked(samples.shape == (n_boot, 2 * n_groups), "Unexpected bootstrap dimensions")
    good = np.isfinite(samples).all(axis=1)
    valid = int(good.sum())
    lo, hi = np.quantile(samples[good], [.025, .975], axis=0) if valid >= min_valid else (empty.copy(), empty.copy())
    return dict(left=left_mean, right=right_mean, delta=delta, lo=lo, hi=hi,
                valid_reps=valid, status="ok" if valid >= min_valid else "insufficient_replicates")


def areas(roster):
    for site in roster.index:
        yield "site", site, [site]
    for level in ["region_ko", "sido", "roster_group", "density_ko", "coastal_label"]:
        for key, members in roster.groupby(level):
            yield level, key, members.index.tolist()
    yield "all64", "all64", roster.index.tolist()


def resolve_legacy(source, explicit=None):
    if explicit:
        return Path(explicit).resolve()
    archived = source / "history/pre_common_sites_20261213/group_season_contrasts.csv"
    return archived if archived.exists() else source / "group_season_contrasts.csv"


def validate_output(source, project, output):
    output = output.resolve()
    protected = [source.resolve(), (project / "models/b_wind_k64_common64").resolve()]
    checked(not any(output == p or p in output.parents for p in protected),
            "--out must be outside the published analysis and original model directories")
    return output


def verify_sources(project, source, legacy):
    raw = read_json(source / "raw_artifact_manifest.json")
    entries = raw["files"]
    checked(raw["total_files"] == len(entries) == len({x["path"] for x in entries}) == 516,
            "Raw manifest must contain exactly 516 unique files")
    checked(sum(x["bytes"] for x in entries) == raw["total_bytes"], "Raw manifest byte total differs")
    bad = []
    for item in entries:
        path = (source / item["path"]).resolve()
        if source.resolve() not in path.parents or not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            bad.append(item["path"])
    checked(not bad, f"Missing or damaged original SHAP files: {bad}")
    analysis = read_json(source / "analysis_manifest.json")
    checked(raw["analysis_id"] == analysis["id"], "Raw and analysis IDs differ")
    model = project / "models/b_wind_k64_common64"
    model_hashes = {}
    for name, expected in analysis["hashes"].items():
        path = model / ("evidence" if name == "selected_targets64.csv" else "final") / name
        actual = sha(path)
        checked(actual == expected, f"Original R1 model/input hash mismatch: {name}")
        model_hashes[name] = actual
    extra = ["feature_group_dictionary.csv", "group_importance_ci.csv", *[f"groups{h}.csv" for h in HORIZONS]]
    return raw, analysis, {**{f"analysis/{n}": sha(source / n) for n in extra},
                           "raw_artifact_manifest.json": sha(source / "raw_artifact_manifest.json"),
                           "legacy_contrasts": sha(legacy), **{f"model/{k}": v for k, v in model_hashes.items()}}


def max_difference(actual, expected):
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=1e-9, equal_nan=True)
    good = np.isfinite(actual) & np.isfinite(expected)
    return float(np.abs(actual[good] - expected[good]).max()) if good.any() else 0.0


def collect_blocks(source, project, output, analysis, groups, matrix, columns, sites, contract_id, floor):
    manifest = pd.read_parquet(source / "shap_sample_manifest.parquet",
                               columns=["h", "station_key", "time_kst", "tau", "y", "y_hat", "two", "four", "own_valid"])
    checked(len(manifest) == 749120 and manifest.own_valid.sum() == 700568, "Unexpected original sample counts")
    checked(manifest.time_kst.dt.year.eq(2024).all() and manifest.tau.dt.year.eq(2024).all(), "Sample crosses 2024")
    own = manifest[manifest.own_valid].copy()
    sample_groups = own.groupby(["h", "station_key"], observed=True)
    raw_folder = source / "shap_parts" / analysis["id"]
    chunks, source_checks = [], []
    reused = 0
    for h in HORIZONS:
        expected = pd.read_csv(source / f"groups{h}.csv")
        for site in sites:
            stem = f"{h}_{site[3:]}"
            raw_path = raw_folder / f"{stem}.parquet"
            sidecar = read_json(raw_path.with_suffix(".json"))
            cached = output / "block_chunks" / f"{stem}.parquet"
            receipt = cached.with_suffix(".json")
            if cached.exists() and receipt.exists():
                record = read_json(receipt)
                checked(record["contract_id"] == contract_id and record["source_sha256"] == sidecar["sha256"]
                        and record["chunk_sha256"] == sha(cached), f"Incompatible checkpoint: {stem}")
                chunks.append(pd.read_parquet(cached)); source_checks.append(record["checks"]); reused += 1
                continue
            frame = pd.read_parquet(raw_path)
            sample = sample_groups.get_group((h, site)).set_index(["station_key", "time_kst"])
            indexed = frame.set_index(["station_key", "time_kst"])
            checked(indexed.index.is_unique and set(indexed.index) == set(sample.index), f"Raw sample keys differ: {stem}")
            sample = sample.loc[indexed.index]
            checked(len(frame) == sidecar["n"] and frame.station_key.eq(site).all() and frame.h.eq(h).all(), f"Bad raw scope: {stem}")
            checked(str(frame.time_kst.dt.tz) == str(frame.tau.dt.tz) == "Asia/Seoul", "Wrong raw timezone")
            checked((frame.tau == frame.time_kst + pd.Timedelta(hours=h)).all(), "Wrong target timestamps")
            two, four = season_labels(frame.tau)
            checked(np.array_equal(two, frame.two) and np.array_equal(four, frame.four), "Wrong raw seasons")
            for name in ["tau", "two", "four"]:
                checked(np.array_equal(frame[name], sample[name]), f"Raw/sample {name} differs: {stem}")
            np.testing.assert_allclose(frame.y, sample.y, atol=1e-6, rtol=0)
            np.testing.assert_allclose(frame.y_hat, sample.y_hat, atol=1e-4, rtol=0)
            values = frame[columns].to_numpy(np.float64)
            checked(np.isfinite(values).all() and np.isfinite(frame.y).all(), f"Nonfinite SHAP/truth: {stem}")
            np.testing.assert_allclose(frame.base + values.sum(axis=1), frame.raw, atol=1e-6, rtol=1e-8)
            np.testing.assert_allclose(np.maximum(frame.raw, 0), frame.y_hat, atol=1e-4, rtol=0)
            np.testing.assert_allclose(np.maximum(frame.raw, 0) - frame.raw, frame.clip_adjustment, atol=1e-8)
            checked(np.ptp(frame.base) < 1e-9 and abs(frame.base.iloc[0] - sidecar["base"]) < 1e-9, "Baseline differs")
            net, activity = values @ matrix, np.abs(values) @ matrix
            np.testing.assert_allclose(net.sum(axis=1), values.sum(axis=1), atol=1e-9)
            blocks = make_blocks(frame, net, groups).assign(h=h, station_key=site, analysis_id=analysis["id"])
            largest = 0.0
            for scheme, labels in (("two", LABELS[:2]), ("four", LABELS[2:])):
                for label in labels:
                    mask = frame[scheme].eq(label).to_numpy(); n = int(mask.sum())
                    old = expected[(expected.station_key == site) & (expected.season_label == label)].set_index("group").loc[groups]
                    checked(old.n_valid.eq(n).all(), "Group sample count differs")
                    for name, array in [("I_net", np.abs(net)), ("signed", net), ("I_activity", activity)]:
                        point = array[mask].mean(axis=0) if n else np.full(len(groups), np.nan)
                        largest = max(largest, max_difference(point, old[name]))
            record = dict(h=h, site=site, n=len(frame), max_group_summary_diff=largest,
                          max_additivity_error=float(np.abs(frame.base.to_numpy() + values.sum(axis=1) - frame.raw.to_numpy()).max()))
            atomic_bytes(cached, blocks.to_parquet(index=False, compression="zstd"), floor)
            dump(receipt, {"contract_id": contract_id, "source_sha256": sidecar["sha256"],
                           "chunk_sha256": sha(cached), "checks": record}, floor)
            chunks.append(blocks); source_checks.append(record)
        print(f"Verified and aggregated h={h}; cumulative parts={len(chunks)}; reused={reused}", flush=True)
    result = pd.concat(chunks, ignore_index=True)
    checked(result.groupby("season_scheme").n.sum().eq(700568).all(), "Block row totals differ")
    checked(len(source_checks) == 256 and sum(x["n"] for x in source_checks) == 700568, "Raw scope differs")
    atomic_bytes(output / "block_stats.parquet", result.to_parquet(index=False, compression="zstd"), floor)
    return result, source_checks, reused


def reaggregate(blocks, roster, groups, analysis_id, original_ci):
    sites = roster.index.tolist(); position = {s: j for j, s in enumerate(sites)}
    area_list = list(areas(roster)); checked(len(area_list) == 94, "Expected 94 geographic/cohort areas")
    rows, membership = [], []; ci_difference = 0.0
    legacy_index = original_ci.set_index(["h", "aggregation_level", "area", "season_label", "group"]).sort_index()
    for h in HORIZONS:
        rng = np.random.default_rng(11)
        boot = {label: bootstrap_season(blocks[(blocks.h == h) & (blocks.season_label == label)], sites, groups, rng)
                for label in LABELS}
        for level, key, members in area_list:
            ids = [position[s] for s in members]
            # Independently reproduce the original per-season point estimates and CI.
            for label in LABELS:
                data = boot[label]; available = [i for i in ids if data.n[i] > 0]
                values = data.values[available].mean(axis=0) if available and data.n_blocks[available].min() >= 5 else np.full((1000, 2 * len(groups)), np.nan)
                good = np.isfinite(values).all(axis=1)
                bounds = np.quantile(values[good], [.025, .975], axis=0) if good.sum() >= 900 else np.full((2, 2 * len(groups)), np.nan)
                old = legacy_index.loc[(h, level, key, label)].reindex(groups)
                point = data.point[available].mean(axis=0) if available else np.full(2 * len(groups), np.nan)
                for actual, expected in [(point[:len(groups)], old.I_net), (point[len(groups):], old.signed),
                                         (bounds[0, :len(groups)], old.net_lo), (bounds[1, :len(groups)], old.net_hi),
                                         (bounds[0, len(groups):], old.signed_lo), (bounds[1, len(groups):], old.signed_hi)]:
                    ci_difference = max(ci_difference, max_difference(actual, expected))
                checked(old.valid_reps.eq(int(good.sum())).all(), "Legacy bootstrap valid replicate count differs")
            for left_label, right_label in PAIRS:
                left, right = boot[left_label], boot[right_label]
                li = [i for i in ids if left.n[i] > 0]; ri = [i for i in ids if right.n[i] > 0]
                common = [i for i in ids if left.n[i] > 0 and right.n[i] > 0]
                result = evaluate_pair(left, right, common, len(groups))
                join = lambda indices: "|".join(sites[i] for i in indices)
                contrast = left_label + "-" + right_label
                common_fields = dict(h=h, aggregation_level=level, area=key, contrast=contrast,
                    season_scheme="two" if left_label in LABELS[:2] else "four",
                    left_season=left_label, right_season=right_label,
                    n_expected_sites=len(ids), n_left_sites=len(li), n_right_sites=len(ri), n_common_sites=len(common), n_sites=len(common),
                    expected_members=join(ids), left_members=join(li), right_members=join(ri), common_members=join(common),
                    left_missing=join([i for i in ids if i not in li]), right_missing=join([i for i in ids if i not in ri]),
                    excluded_from_common=join([i for i in ids if i not in common]),
                    membership_changed=set(li) != set(ri),
                    n_left_rows_available=int(left.n[li].sum()), n_right_rows_available=int(right.n[ri].sum()),
                    n_left_rows_common=int(left.n[common].sum()), n_right_rows_common=int(right.n[common].sum()),
                    n_left_blocks_min=int(left.n_blocks[common].min()) if common else 0,
                    n_right_blocks_min=int(right.n_blocks[common].min()) if common else 0,
                    n_left_blocks_full_union=len(left.blocks), n_right_blocks_full_union=len(right.blocks),
                    n_left_blocks_common_union=int((left.counts[common].sum(axis=0) > 0).sum()) if common else 0,
                    n_right_blocks_common_union=int((right.counts[common].sum(axis=0) > 0).sum()) if common else 0,
                    valid_reps=result["valid_reps"], status=result["status"], analysis_id=analysis_id,
                    model_run_id="local_R1", year=2024, phase="final", setting="wind_k64", seed=11,
                    sample_scope="own_valid; season-pair common sites", n_boot=1000, min_blocks=5, min_valid_reps=900)
                for j, group in enumerate(groups):
                    rows.append(dict(**common_fields, group=group, left_I_net=result["left"][j], right_I_net=result["right"][j],
                        delta=result["delta"][j], lo=result["lo"][j], hi=result["hi"][j],
                        left_signed=result["left"][len(groups)+j], right_signed=result["right"][len(groups)+j],
                        signed_delta=result["delta"][len(groups)+j], signed_lo=result["lo"][len(groups)+j], signed_hi=result["hi"][len(groups)+j]))
                for i in ids:
                    membership.append(dict(h=h, aggregation_level=level, area=key, contrast=contrast, station_key=sites[i],
                        left_has_rows=bool(left.n[i] > 0), right_has_rows=bool(right.n[i] > 0), common_member=i in common,
                        n_left_rows=int(left.n[i]), n_right_rows=int(right.n[i]), n_left_blocks=int(left.n_blocks[i]),
                        n_right_blocks=int(right.n_blocks[i]), analysis_id=analysis_id))
        print(f"Reaggregated h={h}; areas=94; season contrasts=7", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(membership), ci_difference


def compare_legacy(corrected, legacy):
    keys = ["h", "aggregation_level", "area", "contrast", "group"]
    checked(len(corrected) == len(legacy) == 28952, "Expected 28,952 complete contrast rows")
    checked(not corrected.duplicated(keys).any() and not legacy.duplicated(keys).any(), "Duplicate contrast keys")
    old = legacy[keys + ["delta", "lo", "hi", "valid_reps"]].rename(columns={c: "old_"+c for c in ["delta", "lo", "hi", "valid_reps"]})
    joined = corrected.merge(old, on=keys, validate="1:1")
    unchanged = ~joined.membership_changed
    differences = {}
    for name in ["delta", "lo", "hi"]:
        differences[name] = max_difference(joined.loc[unchanged, name], joined.loc[unchanged, "old_"+name])
        joined[name+"_change"] = joined[name] - joined["old_"+name]
    checked((joined.loc[unchanged, "valid_reps"] == joined.loc[unchanged, "old_valid_reps"]).all(), "Unchanged cohort replicate count changed")
    joined["point_changed"] = joined.delta_change.abs() > ATOL
    joined["point_sign_changed"] = (joined.delta * joined.old_delta) < 0
    return joined, differences


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Repository root")
    parser.add_argument("--out", type=Path, required=True, help="New output/checkpoint directory outside source analysis")
    parser.add_argument("--legacy-contrasts", type=Path, help="Optional pre-correction contrasts; archived version is preferred automatically")
    parser.add_argument("--min-free-gb", type=float, default=3.0)
    args = parser.parse_args(argv)
    start = time.perf_counter(); project = args.project.resolve()
    source = project / "analysis/targets64_shap_20261213/local_R1"
    legacy_path = resolve_legacy(source, args.legacy_contrasts)
    output = validate_output(source, project, args.out)
    output.mkdir(parents=True, exist_ok=True)
    checked(args.min_free_gb >= 3.0, "The free-space floor must be at least 3 GB")
    print("Checking the original 516 SHAP artifacts and R1 model/input fingerprints...", flush=True)
    raw, analysis, fingerprints = verify_sources(project, source, legacy_path)
    meta = read_json(project / "models/b_wind_k64_common64/final/meta.json")
    columns = meta["horizons"]["0"]["columns"]
    checked(all(meta["horizons"][str(h)]["columns"] == columns for h in HORIZONS), "Horizon schemas differ")
    groups, matrix = group_matrix(columns, pd.read_csv(source / "feature_group_dictionary.csv"))
    roster = pd.read_csv(project / "models/b_wind_k64_common64/evidence/selected_targets64.csv").set_index("station_key").sort_index()
    checked(len(roster) == 64 and roster.index.is_unique and set(roster.index) == set(meta["targets"]), "Wrong evaluation roster")
    contract = dict(version=VERSION, analysis_id=analysis["id"], source_fingerprints=fingerprints,
                    code_sha256=sha(Path(__file__)), groups=groups, seed=11, n_boot=1000,
                    anchor="1970-01-01 Asia/Seoul", min_blocks=5, min_valid_reps=900)
    contract_id = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    contract_path = output / "resume_contract.json"
    if contract_path.exists():
        checked(read_json(contract_path)["contract_id"] == contract_id, "Output checkpoints belong to another source/code contract; choose a new --out")
    else:
        dump(contract_path, {"contract_id": contract_id, **contract}, args.min_free_gb)
    blocks, part_checks, reused = collect_blocks(source, project, output, analysis, groups, matrix, columns,
                                                roster.index.tolist(), contract_id, args.min_free_gb)
    corrected, membership, old_ci_diff = reaggregate(blocks, roster, groups, analysis["id"],
                                                    pd.read_csv(source / "group_importance_ci.csv"))
    changes, unchanged_diff = compare_legacy(corrected, pd.read_csv(legacy_path))
    csv(output / "group_season_contrasts.csv", corrected, args.min_free_gb)
    csv(output / "comparison_changes.csv", changes, args.min_free_gb)
    csv(output / "site_membership.csv", membership, args.min_free_gb)
    verification = dict(status="verified", raw_files_verified=raw["total_files"], raw_bytes_verified=raw["total_bytes"],
        shap_parts=256, own_valid_rows=sum(x["n"] for x in part_checks), contrast_rows=len(corrected),
        areas=94, season_pairs=7, groups=len(groups), raw_group_max_difference=max(x["max_group_summary_diff"] for x in part_checks),
        raw_additivity_max_error=max(x["max_additivity_error"] for x in part_checks),
        old_per_season_ci_max_difference=old_ci_diff, unchanged_members_contrast_max_difference=unchanged_diff,
        changed_membership_rows=int(changes.membership_changed.sum()), changed_point_rows=int(changes.point_changed.sum()),
        point_sign_changes=int(changes.point_sign_changed.sum()), max_abs_point_change=float(changes.delta_change.abs().max()),
        reused_part_checkpoints=reused, no_training=True, no_model_prediction=True, no_shap_recalculation=True,
        fixed_common_members=True, dynamic_nanmean_used=False, original_files_modified=False)
    dump(output / "verification.json", verification, args.min_free_gb)
    outputs = ["block_stats.parquet", "group_season_contrasts.csv", "comparison_changes.csv", "site_membership.csv", "verification.json"]
    result_manifest = dict(contract_id=contract_id, **contract, created_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.perf_counter()-start, python=sys.version, numpy=np.__version__, pandas=pd.__version__,
        legacy_selection="explicit" if args.legacy_contrasts else "archive preferred; root fallback",
        legacy_relative_path=str(legacy_path.relative_to(source)) if source in legacy_path.parents else legacy_path.name,
        bootstrap="Each horizon resets seed 11; full-source season block unions and original label order; fixed season-pair common sites; one missing member invalidates replicate",
        estimand="Difference of site-equal mean absolute net group SHAP; signed contrasts are separate; calendar-date uncertainty only",
        source_checks=part_checks,
        outputs={name: {"sha256": sha(output/name), "bytes": (output/name).stat().st_size} for name in outputs})
    dump(output / "reaggregation_manifest.json", result_manifest, args.min_free_gb)
    print(json.dumps(verification, ensure_ascii=True, indent=2), flush=True)
    print(f"Completed in {time.perf_counter()-start:.1f}s; output={output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
