"""Does the dense Korean network hide the value of foreign data? Domestic network size / representation x foreign on/off.

Raw data stay untouched; only the INPUT network changes per experiment:
  full            every KR input station
  subset:<n>:<r>  n KR stations chosen spatially balanced (round-robin over 50 km blocks), repetition r (seeded)
  group:<D>       virtual stations: KR inputs clustered per network type with complete linkage (max diameter D km,
                  at most MAX_MEMBERS, larger clusters re-split), placed at the medoid, value = mean of members
For each network the same model runs twice: domestic only (China group dropped) and domestic + China.

Virtual-station leakage rules: group means are rebuilt per sample with the sample's own label station AND every
excluded station removed from the members (and from the denominator); a group needs >= 2 valid members and
>= MIN_VALID_SHARE of the remaining members (single-member groups need their one value), otherwise NaN.
Only past/current hours are used. Groups come from coordinates and network type only, never from concentrations.

Evaluation adds condition-wise gains of foreign data (all / high concentration / high day / cold season / westerly)
and a non-inferiority check for "domestic data are enough" (upper CI of MAE(domestic)/MAE(+foreign) <= 1 + margin).

Usage:
  python -m final.network groups --diameter 20
  python -m final.network run --network subset:60:0 --setting nearest_k8 --scheme fold --phase val
  python -m final.network compare --network subset:60:0 --setting nearest_k8 --scheme fold --phase val
Explicit --targets must be selected from the frozen evaluation target list; arbitrary-site supplements are deferred.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from final import config as C
from final import data as D
from final import features as F
from final.experiments import parse, scope_suffix
from final.runtime import atomic_json, atomic_parquet, ensure_disk_space, LowDiskSpace

MAX_MEMBERS = 8
MIN_VALID_SHARE = 0.7
HIGH_UG = 36.0                      # hourly truth >= this ("나쁨" level), fixed before 2024
NONINF_MARGIN = 0.05
BLOCK_KM_SUBSET = 50.0


# ------------------------------------------------------------------------------------------ groups
def kr_inputs():
    m = F.master()
    return m[m.country.eq("KR") & m.is_input].reset_index(drop=True)


def _cluster(sub, diameter):
    if len(sub) == 1:
        return np.array([1])
    d = C.haversine(sub.lon.to_numpy()[:, None], sub.lat.to_numpy()[:, None], sub.lon.to_numpy()[None], sub.lat.to_numpy()[None])
    return fcluster(linkage(squareform(d, checks=False), "complete"), diameter, "distance")


def make_groups(diameter=20.0):
    """Fixed virtual stations from coordinates + network type: [group_id, member, medoid, lon, lat, n_members]."""
    kin = kr_inputs()
    rows, gid = [], 0
    for net, sub in kin.groupby("network"):
        sub = sub.reset_index(drop=True)
        stack = [(sub, diameter)]
        while stack:
            s, dia = stack.pop()
            lab = _cluster(s, dia)
            for c in np.unique(lab):
                g = s[lab == c].reset_index(drop=True)
                if len(g) > MAX_MEMBERS:
                    if dia > 1e-6 and g[["lon", "lat"]].drop_duplicates().shape[0] > 1:
                        stack.append((g, dia * 0.7))
                    else:  # co-located stations cannot be split by reducing diameter
                        for begin in range(0, len(g), MAX_MEMBERS):
                            stack.append((g.iloc[begin:begin + MAX_MEMBERS], dia))
                    continue
                d = C.haversine(g.lon.to_numpy()[:, None], g.lat.to_numpy()[:, None], g.lon.to_numpy()[None], g.lat.to_numpy()[None])
                med = g.iloc[int(d.sum(1).argmin())]
                gid += 1
                rows += [dict(group_id=f"V:{gid:04d}", member=k, medoid=med.station_key, lon=med.lon, lat=med.lat,
                              n_members=len(g), network=net) for k in g.station_key]
    gr = pd.DataFrame(rows)
    atomic_parquet(C.work(f"groups_d{diameter:g}.parquet"), gr)
    return gr


class GroupValues:
    """Group sums / squares / counts per hour, with per-sample removal of excluded members (no re-clustering)."""

    def __init__(self, groups):
        keys, pm = F.panel()
        col = {k: i for i, k in enumerate(keys)}
        self.g = groups
        self.ids = sorted(groups.group_id.unique())
        gi = {g: i for i, g in enumerate(self.ids)}
        self.member_idx = {g: [col[m] for m in d.member] for g, d in groups.groupby("group_id")}
        M = np.zeros((pm.shape[1], len(self.ids)))
        M[groups.member.map(col).to_numpy(), groups.group_id.map(gi).to_numpy()] = 1.0
        ok = np.isfinite(pm)
        v = np.nan_to_num(pm).astype(np.float64)
        self.S, self.Q, self.N = v @ M, (v ** 2) @ M, ok.astype(np.float64) @ M
        self.size = M.sum(0)
        self.pm, self.col, self.gi = pm, col, gi

    def values(self, cand_groups, exclude):
        """Function hour_idx -> [hours x groups] mean, honouring the exclusion; also returns std / n_valid makers."""
        cg = [self.gi[g] for g in cand_groups]
        ex = [self.col[k] for k in exclude if k in self.col]
        drop = {j: [e for e in ex if e in self.member_idx[g]] for j, g in zip(cg, cand_groups)}
        members_left = np.array([self.size[j] - len(drop[j]) for j in cg])

        def stats(hi):
            S, Q, N = self.S[hi][:, cg].copy(), self.Q[hi][:, cg].copy(), self.N[hi][:, cg].copy()
            for c, j in enumerate(cg):
                for e in drop[j]:
                    x = self.pm[hi, e].astype(np.float64)
                    o = np.isfinite(x)
                    S[o, c] -= x[o]
                    Q[o, c] -= x[o] ** 2
                    N[o, c] -= 1
            need = np.where(members_left >= 2, np.maximum(2, np.ceil(MIN_VALID_SHARE * members_left)), 1)
            ok = (N >= need[None]) & (members_left[None] > 0)
            mean = np.where(ok, S / np.maximum(N, 1), np.nan)
            std = np.where(ok & (N > 1), np.sqrt(np.maximum(Q / np.maximum(N, 1) - mean ** 2, 0)), np.nan)
            return mean, std, N
        return (lambda hi: stats(hi)[0]), stats


def group_candidates(groups, t_lon, t_lat):
    med = groups.drop_duplicates("group_id")
    d = C.haversine(t_lon, t_lat, med.lon.to_numpy(), med.lat.to_numpy())
    b = C.bearing(t_lon, t_lat, med.lon.to_numpy(), med.lat.to_numpy())
    p = pd.DataFrame({"neighbor": med.group_id.to_numpy(), "dist_km": np.maximum(d, 0.5), "bearing_deg": b})
    p = p[d <= C.RADIUS_KM].sort_values("dist_km")
    p["dir8"] = (((p.bearing_deg + 22.5) % 360) // 45).astype(int)
    p["dist_band"] = np.digitize(p.dist_km, C.DIST_BANDS[1:-1])
    p["cell"] = p.dir8 * (len(C.DIST_BANDS) - 1) + p.dist_band
    return p


# ------------------------------------------------------------------------------------------ stores
class SubsetStore(F.FeatureStore):
    """Inputs restricted to a spatially balanced subset of KR stations (all others excluded as candidates)."""

    def __init__(self, n, rep, method="nearest", k=C.K, allowed_fn=None, horizon=None):
        kept = balanced_subset(n, rep)
        self.hide = tuple(sorted(set(kr_inputs().station_key) - set(kept)))
        super().__init__(method, k, allowed_fn, tag=f"subset{n}r{rep}_{method}", horizon=horizon,
                         cache_extra={"selected_members": sorted(kept), "network_code": F.file_signature(__file__)})

    def get(self, tkey, exclude=()):
        return super().get(tkey, tuple(exclude) + self.hide)

    def selection(self, tkey, exclude=()):
        return super().selection(tkey, tuple(exclude) + self.hide)


class GroupStore(F.FeatureStore):
    """Inputs = virtual stations; the target and every excluded station are removed from group means per sample."""

    def __init__(self, diameter, method="nearest", k=C.K, allowed_fn=None, horizon=None):
        path = C.work(f"groups_d{diameter:g}.parquet")
        self.groups = pd.read_parquet(path) if path.exists() else make_groups(diameter)
        if set(self.groups.member) != set(kr_inputs().station_key):
            raise ValueError("group membership does not match the current input cohort; rebuild with network groups")
        manifest = self.groups.sort_values(["group_id", "member"]).to_json(orient="records", double_precision=15)
        super().__init__(method, k, allowed_fn, tag=f"group{diameter:g}_{method}", horizon=horizon,
                         cache_extra={"groups": hashlib.sha256(manifest.encode()).hexdigest(),
                                      "min_valid_share": MIN_VALID_SHARE, "max_members": MAX_MEMBERS,
                                      "network_code": F.file_signature(__file__)})
        self.gv = GroupValues(self.groups)

    def exclusions(self, tkey, exclude):
        m = F.master().set_index("station_key")
        lon, lat = m.loc[tkey, ["lon", "lat"]].to_numpy(float)
        ids = group_candidates(self.groups, lon, lat).neighbor
        relevant = set(self.groups.loc[self.groups.group_id.isin(ids), "member"])
        relevant.update(m.index[m.country.eq("CN")])
        return sorted((set(exclude) & relevant) | {tkey})

    def get(self, tkey, exclude=()):
        ex = self.exclusions(tkey, exclude)
        path = self.path_for(tkey, ex)
        if path.exists() and path.with_suffix(".sel.npy").exists():
            try:
                frame = pd.read_parquet(path)
                selected = np.load(path.with_suffix(".sel.npy"), allow_pickle=False)
                if len(frame) == len(C.origins()) and len(selected) == len(frame):
                    return frame
            except (OSError, ValueError, EOFError):
                pass
        m = F.master().set_index("station_key")
        lon, lat = m.loc[tkey, ["lon", "lat"]].to_numpy(float)
        p = group_candidates(self.groups, lon, lat)
        vals, stats = self.gv.values(p.neighbor.tolist(), ex)
        st = {c_: m.loc[tkey, c_] for c_ in ("density_tier", "region_group", "coastal")}
        f, sel = F.location_table(tkey, lon, lat, p, st, self.method, self.k, self.allowed_fn,
                                  label=True, values=vals, exclude=ex)
        oi = C.HOURS.get_indexer(C.origins())
        _, std, n = stats(oi)
        # Diagnostic summaries ONLY over selected groups; never unselected-group concentrations.
        picked_std, picked_n = F._slot_values(std, sel), F._slot_values(n, sel)
        def finite_mean(v):
            count = np.isfinite(v).sum(1)
            return np.divide(np.nansum(v, 1), count, out=np.full(len(v), np.nan), where=count > 0)
        f["group_std_mean"] = finite_mean(picked_std)
        f["group_valid_mean"] = finite_mean(picked_n)
        F.atomic_cache(path, f, sel)
        return f

    def selection(self, tkey, exclude=()):
        """Candidate row indices, NOT physical panel columns; Full is supported too."""
        self.get(tkey, exclude)
        return np.load(self.path_for(tkey, exclude).with_suffix(".sel.npy"), allow_pickle=False)


def balanced_subset(n, rep):
    """n KR input stations, spread evenly: shuffle within 50 km blocks, then take one per block in turn."""
    kin = kr_inputs()
    rng = np.random.default_rng(C.SEED + 1000 * rep + n)
    x = (kin.lon - 127.5) * np.cos(np.radians(36)) * 111.32
    y = (kin.lat - 36.0) * 110.57
    blk = (np.floor(x / BLOCK_KM_SUBSET).astype(int) * 1000 + np.floor(y / BLOCK_KM_SUBSET).astype(int)).to_numpy()
    queues = {b: list(rng.permutation(kin.station_key[blk == b].to_numpy())) for b in rng.permutation(np.unique(blk))}
    out = []
    while len(out) < min(n, len(kin)):
        for b in list(queues):
            if queues[b]:
                out.append(queues[b].pop())
                if len(out) == n:
                    break
    return out


def store_for_network(network, cfg, horizon=None):
    kind, *arg = network.split(":")
    allowed_fn = None
    if cfg["method"] == "optimized":
        from final.s08_optimize import allowed_fn_from
        opt = pd.read_parquet(C.RESULTS / "optimal_groups.parquet")
        allowed_fn = allowed_fn_from(opt, horizon=horizon)
    if kind == "full":
        return F.FeatureStore(cfg["method"], cfg["k"], allowed_fn, horizon=horizon)
    if kind == "subset":
        return SubsetStore(int(arg[0]), int(arg[1]), cfg["method"], cfg["k"], allowed_fn, horizon)
    if kind == "group":
        return GroupStore(float(arg[0]), cfg["method"], cfg["k"], allowed_fn, horizon)
    raise ValueError(network)


# ------------------------------------------------------------------------------------------ run + compare
def _atomic_json(path, value):
    atomic_json(path, value)


def _network_identity(network, setting, held, h, seed, store):
    from final import model_b as B
    from final import experiments as E
    payload = {"network": network, "setting": setting, "held": sorted(held), "h": int(h), "seed": seed,
               "features": store.fingerprint, "predictor": B.PARAMS,
               "code": [F.file_signature(p) for p in (B.__file__, D.__file__, E.__file__, __file__)]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:24]


def out_path(network, setting, scheme, phase, foreign, targets=None):
    """Matching aggregate path for run and compare; no arguments retain the full-run name."""
    tag = network.replace(":", "-")
    hz = "" if C.HORIZONS == (0, 3, 6, 12) else "_h" + "-".join(map(str, C.HORIZONS))
    scope = scope_suffix(targets=targets)
    return C.RESULTS / "network" / f"{tag}__{setting}__{'kr_cn' if foreign else 'kr'}__{scheme}__{phase}{hz}{scope}.parquet"


def run(network, setting, scheme, phase, foreign, targets=None, seed=11):
    """Complete-unit resume; val tunes only on INTERNAL unseen stations, final requires its saved rounds."""
    from final import model_b as B
    from final.experiments import _run_lightgbm
    ensure_disk_space(C.WORK)
    ensure_disk_space(C.RESULTS)
    if phase not in ("val", "final"):
        raise ValueError(phase)
    cfg = parse(setting)
    if targets is not None:
        m = F.master()
        target_set = set(targets)
        frozen_targets = set(m.loc[m.is_target, "station_key"])
        if not target_set <= frozen_targets:
            raise ValueError("--targets must be in the frozen evaluation target list; invalid targets: "
                             + ", ".join(sorted(target_set - frozen_targets)))
        selected = sorted(target_set)
        rounds = [[t] for t in selected] if scheme == "loso" else [selected]
    else:
        rounds = D.rounds(scheme)
    if not rounds or not any(rounds):
        raise ValueError("No evaluation targets")
    drop = tuple(cfg["drop"]) + (() if foreign else ("china",))
    units = C.RESULTS / "network" / "units"
    units.mkdir(parents=True, exist_ok=True)
    preds = []
    for h in C.HORIZONS:
        store = store_for_network(network, cfg, horizon=h)
        for held in rounds:
            ensure_disk_space(C.WORK)
            ensure_disk_space(C.RESULTS)
            identity = _network_identity(network, setting + ("__cn" if foreign else "__kr"), held, h, seed, store)
            path = units / f"{identity}__{phase}.parquet"
            done = path.with_suffix(".complete.json")
            rounds_path = units / f"{identity}__rounds.json"
            if path.exists() and done.exists():
                try:
                    metadata = json.loads(done.read_text(encoding="utf-8"))
                    if not isinstance(metadata, dict):
                        raise ValueError("network completion record must be an object")
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    saved_frame = pd.read_parquet(path)
                    if (metadata.get("identity") == identity and metadata.get("sha256") == digest
                            and type(metadata.get("rows")) is int and metadata["rows"] == len(saved_frame)
                            and set(saved_frame.h) == {h} and set(saved_frame.seed) == {seed}
                            and set(saved_frame.station_key) == set(held)
                            and not saved_frame.duplicated(["station_key", "time_kst", "h"]).any()):
                        preds.append(saved_frame)
                        continue
                except (OSError, ValueError, KeyError, EOFError):
                    pass
            selected = None
            if rounds_path.exists():
                try:
                    record = json.loads(rounds_path.read_text(encoding="utf-8"))
                    if (not isinstance(record, dict) or not isinstance(record.get("rounds"), dict)
                            or not record["rounds"] or any(type(v) is not int or v < 1 for v in record["rounds"].values())):
                        raise ValueError("invalid network validation rounds")
                    B.rounds_for(record["rounds"], h)
                    if record.get("identity") == identity:
                        selected = record
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            if phase == "final" and selected is None:
                raise ValueError(f"missing validation rounds for network unit {identity}; run matching val first")
            ev = D.eval_table(store, held, phase, "loso")
            p, _ = _run_lightgbm(store, held, phase, None, ev, {**cfg, "drop": drop}, seed,
                                  (h,), selected, rounds_path, False, validation_identity=identity)
            keep = ["station_key", "time_kst"] + [c for c in ("season", "wind_sector", "density_tier", "nearest_valid_km", "n_selected") if c in ev]
            p = p.merge(ev[keep], on=["station_key", "time_kst"], validate="many_to_one").assign(seed=seed)
            atomic_parquet(path, p)
            _atomic_json(done, {"identity": identity, "rows": len(p), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            preds.append(p)
    out = pd.concat(preds, ignore_index=True).assign(model="B_lgbm", setting=setting, network=network,
                                                     foreign=foreign, scheme=scheme, phase=phase)
    output = out_path(network, setting, scheme, phase, foreign, targets=targets)
    atomic_parquet(output, out)
    return out


def conditions(p):
    """Masks fixed before 2024: all, high hour (truth >= HIGH_UG), high day (daily mean truth >= HIGH_UG), cold, westerly."""
    # High-pollution DAY is based on the actual verification day's hourly truth,
    # not the mean of 3-hourly forecast rows or a mixture of horizons.
    keys, pm = F.panel()
    ci = {k: i for i, k in enumerate(keys)}
    target_day = (pd.DatetimeIndex(p.time_kst) + pd.to_timedelta(p.h.to_numpy(), unit="h")).normalize()
    daymean = np.full(len(p), np.nan)
    for station, idx in p.groupby("station_key").indices.items():
        y = pd.Series(pm[:, ci[station]], index=C.HOURS)
        daily = y.groupby(y.index.normalize()).agg(["mean", "count"])
        daily.loc[daily["count"] < 18, "mean"] = np.nan
        daymean[idx] = daily["mean"].reindex(target_day[idx]).to_numpy()
    c = {"all": np.ones(len(p), bool), "high_hour": (p.y >= HIGH_UG).to_numpy(), "high_day": daymean >= HIGH_UG}
    if "season" in p:
        c["cold"] = p.season.eq("cold").to_numpy()
    if "wind_sector" in p:
        c["westerly"] = p.wind_sector.eq("W").to_numpy()
    return c


def compare_foreign(kr, krcn, n_boot=1000, seed=C.SEED):
    """Station-equal comparison on common rows; insufficient date blocks give no decision."""
    from final.evaluate import paired_frame, bootstrap_ratio, station_equal_mean
    j = paired_frame(kr, krcn)
    rows = []
    for name, mask in conditions(j).items():
        for h, d in j[mask].groupby("h"):
            r = bootstrap_ratio(d, n_boot=n_boot, seed=seed, tolerance=NONINF_MARGIN)
            ratio = r["mae_ratio"]
            gain = 100 * (1 - 1 / ratio) if np.isfinite(ratio) and ratio > 0 else np.nan
            rows.append({"condition": name, "h": h, "n": r["n"], "n_stations": r["n_stations"],
                         "n_blocks": r["n_blocks"], "n_boot_valid": r["n_boot_valid"],
                         "mae_kr": r["mae_a"], "mae_kr_cn": r["mae_b"], "gain_pct": gain,
                         "ratio_ci_lo": r["ci_lo"], "ratio_ci_hi": r["ci_hi"],
                         "mbe_kr": station_equal_mean(d.y_hat_a - d.y, d.station_key),
                         "mbe_kr_cn": station_equal_mean(d.y_hat_b - d.y, d.station_key),
                         "domestic_noninferior": r["kept_within_tol"], "status": r["status"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from final.runtime import LowDiskSpace
    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd", choices=["groups", "subset", "run", "compare"])
        ap.add_argument("--diameter", type=float, default=20.0)
        ap.add_argument("--n", type=int, default=60)
        ap.add_argument("--rep", type=int, default=0)
        ap.add_argument("--network", default="full")
        ap.add_argument("--setting", default="nearest_k8")
        ap.add_argument("--scheme", default="loso", choices=["loso", "fold"])
        ap.add_argument("--phase", default="val")
        ap.add_argument("--targets", nargs="+")
        a = ap.parse_args()
        if a.cmd == "groups":
            g = make_groups(a.diameter)
            s = g.drop_duplicates("group_id")
            print(f"{len(g)} stations -> {len(s)} virtual stations; mean members {s.n_members.mean():.2f}; "
                  f"singletons {int((s.n_members == 1).sum())}")
        elif a.cmd == "subset":
            print(balanced_subset(a.n, a.rep))
        elif a.cmd == "run":
            for fg in (False, True):
                run(a.network, a.setting, a.scheme, a.phase, fg, a.targets)
        else:
            kr = pd.read_parquet(out_path(a.network, a.setting, a.scheme, a.phase, False, targets=a.targets))
            cn = pd.read_parquet(out_path(a.network, a.setting, a.scheme, a.phase, True, targets=a.targets))
            print(compare_foreign(kr, cn).round(3).to_string(index=False))
    except LowDiskSpace as error:
        print(f"STOPPED: {error}")
        raise SystemExit(3)
