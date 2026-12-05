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
Seoul 24-48 h supplement: TSA_HORIZONS=24,48 TSA_WORK=work/final_h48 python -m final.network run ... --targets KR:111121
"""
import argparse

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from final import config as C
from final import data as D
from final import features as F
from final.experiments import parse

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
                if len(g) > MAX_MEMBERS:                              # too many members: split with a smaller diameter
                    stack.append((g, dia * 0.7))
                    continue
                d = C.haversine(g.lon.to_numpy()[:, None], g.lat.to_numpy()[:, None], g.lon.to_numpy()[None], g.lat.to_numpy()[None])
                med = g.iloc[int(d.sum(1).argmin())]
                gid += 1
                rows += [dict(group_id=f"V:{gid:04d}", member=k, medoid=med.station_key, lon=med.lon, lat=med.lat,
                              n_members=len(g), network=net) for k in g.station_key]
    gr = pd.DataFrame(rows)
    gr.to_parquet(C.work(f"groups_d{diameter:g}.parquet"), index=False)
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

    def __init__(self, n, rep, method="nearest", k=C.K):
        super().__init__(method, k, tag=f"subset{n}r{rep}_{method}")
        self.hide = tuple(sorted(set(kr_inputs().station_key) - set(balanced_subset(n, rep))))

    def get(self, tkey, exclude=()):
        return super().get(tkey, tuple(exclude) + self.hide)

    def selection(self, tkey, exclude=()):
        return super().selection(tkey, tuple(exclude) + self.hide)


class GroupStore(F.FeatureStore):
    """Inputs = virtual stations; the target and every excluded station are removed from group means per sample."""

    def __init__(self, diameter, method="nearest", k=C.K):
        super().__init__(method, k, tag=f"group{diameter:g}_{method}")
        path = C.work(f"groups_d{diameter:g}.parquet")
        self.groups = pd.read_parquet(path) if path.exists() else make_groups(diameter)
        self.gv = GroupValues(self.groups)

    def get(self, tkey, exclude=()):
        ex = tuple(sorted(set(exclude) | {tkey}))
        import hashlib
        h = hashlib.sha1(",".join(ex).encode()).hexdigest()[:10]
        path = self.dir / f"{tkey.replace(':', '_')}__{h}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        m = F.master().set_index("station_key")
        lon, lat = m.loc[tkey, ["lon", "lat"]].to_numpy(float)
        p = group_candidates(self.groups, lon, lat)
        vals, stats = self.gv.values(p.neighbor.tolist(), ex)
        st = {c_: m.loc[tkey, c_] for c_ in ("density_tier", "region_group", "coastal")}
        f, sel = F.location_table(tkey, lon, lat, p, st, self.method, self.k, label=True, values=vals)
        oi = C.HOURS.get_indexer(C.origins())
        _, std, n = stats(oi)
        f["group_std_mean"] = np.nanmean(np.where(np.isfinite(std), std, np.nan), 1)       # how uneven the groups are
        f["group_valid_mean"] = n.mean(1)
        f.to_parquet(path, index=False)
        np.save(path.with_suffix(".sel.npy"), sel.astype(np.int32))
        return f

    def selection(self, tkey, exclude=()):
        """Selection matrix of candidate row numbers (group order of group_candidates), not panel columns."""
        import hashlib
        self.get(tkey, exclude)
        ex = tuple(sorted(set(exclude) | {tkey}))
        h = hashlib.sha1(",".join(ex).encode()).hexdigest()[:10]
        return np.load(self.dir / f"{tkey.replace(':', '_')}__{h}.sel.npy")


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


def store_for_network(network, cfg):
    kind, *arg = network.split(":")
    if kind == "full":
        return F.FeatureStore(cfg["method"], cfg["k"])
    if kind == "subset":
        return SubsetStore(int(arg[0]), int(arg[1]), cfg["method"], cfg["k"])
    if kind == "group":
        return GroupStore(float(arg[0]), cfg["method"], cfg["k"])
    raise ValueError(network)


# ------------------------------------------------------------------------------------------ run + compare
def run(network, setting, scheme, phase, foreign, targets=None, seed=11):
    from final import model_b as B
    cfg = parse(setting)
    store = store_for_network(network, cfg)
    rounds = [targets] if targets else D.rounds(scheme)
    drop = tuple(cfg["drop"]) + (() if foreign else ("china",))
    preds = []
    for held in rounds:
        tr = D.train_table(store, held, phase)
        ev = D.eval_table(store, held, phase, "loso")
        cols = D.model_columns(tr, drop, cfg["rep"])
        p, _ = B.fit_predict(tr, ev, cols, seed, phase)
        keep = ["station_key", "time_kst"] + [c for c in ("season", "wind_sector", "density_tier", "nearest_valid_km") if c in ev]
        preds.append(p.merge(ev[keep], on=["station_key", "time_kst"]))
    out = pd.concat(preds, ignore_index=True).assign(model="B_lgbm", setting=setting, network=network,
                                                     foreign=foreign, scheme=scheme, phase=phase)
    d = C.RESULTS / "network"
    d.mkdir(parents=True, exist_ok=True)
    tag = network.replace(":", "-")
    hz = "" if C.HORIZONS == (0, 3, 6, 12) else "_h" + "-".join(map(str, C.HORIZONS))
    out.to_parquet(d / f"{tag}__{setting}__{'kr_cn' if foreign else 'kr'}__{scheme}__{phase}{hz}.parquet", index=False)
    return out


def conditions(p):
    """Masks fixed before 2024: all, high hour (truth >= HIGH_UG), high day (daily mean truth >= HIGH_UG), cold, westerly."""
    day = pd.DatetimeIndex(p.time_kst).normalize()
    daymean = p.groupby([p.station_key, day]).y.transform("mean")
    c = {"all": np.ones(len(p), bool), "high_hour": (p.y >= HIGH_UG).to_numpy(), "high_day": (daymean >= HIGH_UG).to_numpy()}
    if "season" in p:
        c["cold"] = p.season.eq("cold").to_numpy()
    if "wind_sector" in p:
        c["westerly"] = p.wind_sector.eq("W").to_numpy()
    return c


def compare_foreign(kr, krcn, n_boot=1000, seed=C.SEED):
    """Per condition x horizon: gain = 1 - MAE(+foreign)/MAE(domestic) with a 7-day block bootstrap CI, MBE change,
    and non-inferiority of domestic-only (upper CI of MAE(dom)/MAE(+foreign) <= 1 + NONINF_MARGIN)."""
    from final.evaluate import truth
    k = ["station_key", "time_kst", "h"]
    j = kr.merge(krcn[k + ["y_hat"]], on=k, suffixes=("_kr", "_cn"))
    j["y"] = truth(j)
    j = j.dropna(subset=["y", "y_hat_kr", "y_hat_cn"]).reset_index(drop=True)
    j["e_kr"], j["e_cn"] = (j.y_hat_kr - j.y).abs(), (j.y_hat_cn - j.y).abs()
    j["blk"] = pd.DatetimeIndex(j.time_kst).tz_convert("UTC").asi8 // (7 * 86400 * 10 ** 9)
    rng = np.random.default_rng(seed)
    rows = []
    for name, mask in conditions(j).items():
        for h, d in j[mask].groupby("h"):
            s = d.groupby("blk")[["e_kr", "e_cn"]].sum()
            if len(s) < 5:
                continue
            boot = np.array([(lambda r: r.e_kr.sum() / r.e_cn.sum())(s.iloc[rng.integers(0, len(s), len(s))])
                             for _ in range(n_boot)])
            ratio = s.e_kr.sum() / s.e_cn.sum()                       # > 1: foreign data help
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"condition": name, "h": h, "n": len(d), "mae_kr": d.e_kr.mean(), "mae_kr_cn": d.e_cn.mean(),
                         "gain_pct": 100 * (1 - 1 / ratio), "ratio_ci_lo": lo, "ratio_ci_hi": hi,
                         "mbe_kr": (d.y_hat_kr - d.y).mean(), "mbe_kr_cn": (d.y_hat_cn - d.y).mean(),
                         "domestic_noninferior": hi <= 1 + NONINF_MARGIN})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["groups", "subset", "run", "compare"])
    ap.add_argument("--diameter", type=float, default=20.0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--network", default="full")
    ap.add_argument("--setting", default="nearest_k8")
    ap.add_argument("--scheme", default="fold")
    ap.add_argument("--phase", default="val")
    ap.add_argument("--targets", nargs="*")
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
        d = C.RESULTS / "network"
        tag = a.network.replace(":", "-")
        kr = pd.read_parquet(d / f"{tag}__{a.setting}__kr__{a.scheme}__{a.phase}.parquet")
        cn = pd.read_parquet(d / f"{tag}__{a.setting}__kr_cn__{a.scheme}__{a.phase}.parquet")
        print(compare_foreign(kr, cn).round(3).to_string(index=False))
