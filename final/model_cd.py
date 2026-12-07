"""Models C (GCN-GRU) and D (DCRNN) as inductive estimators: the target is a node whose PM2.5 is always masked.

A sample = (target, origin t, selected neighbours from the FeatureStore selection). Node set = target + K slots.
Input per node and hour (48 h window): standardized log1p PM2.5 (0 where missing) and an observed mask; the target
node is always 0 / 0, and during training each neighbour is also hidden with probability NB_DROP so the model learns
to cope with missing neighbours. Per-sample graph from node coordinates:
  distance  A_ij = exp(-(d_ij / SIGMA_KM)^2)                      (C and D default, symmetric)
  wind      A_ij(j->i) = distance weight x max(0, cos(bearing_j->i - wind_to))   (D comparison only)
Globals (met, season, terrain, China block, density) are standardized and fed to the output head.
Output = IDW base of the neighbours at t (log space) + learned correction, for every horizon in HORIZONS.
"""
import numpy as np
import pandas as pd
import re
import torch
from torch import nn

from final import config as C
from final import data as D
from final import features as F

SIGMA_KM = 10.0          # (val)
NB_DROP = 0.2            # (val)
HID = 32


def _check_disk_space():
    # Even in-memory graph training can grow the OS page file. Check both
    # runtime destinations at bounded work boundaries without touching RNGs.
    from final.runtime import ensure_disk_space
    ensure_disk_space(C.WORK)
    ensure_disk_space(C.RESULTS)


# ------------------------------------------------------------------------------------------ data
def build_samples(store, targets, exclude, splits, drop_groups=()):
    """Arrays for all (target, origin) rows in `splits` with at least one label: node columns, labels, globals."""
    _check_disk_space()
    keys, pm = F.panel()
    col = {k: i for i, k in enumerate(keys)}
    o = C.origins()
    rows = []
    for t in targets:
        _check_disk_space()
        f = store.get(t, exclude=exclude(t))
        S = store.selection(t, exclude=exclude(t))
        if S is None or np.ndim(S) != 2 or len(S) != len(f):
            raise ValueError("graph models need a 2-D origin-aligned selection matrix, including Full")
        if not np.issubdtype(S.dtype, np.integer) or ((S < -1) | (S >= len(keys))).any():
            raise ValueError("graph selections must contain panel-column indices or -1 padding")
        keep = f.split.isin(splits).to_numpy() & np.isfinite(f[[f"y_h{h}" for h in C.HORIZONS]].to_numpy()).any(1)
        if keep.any():
            rows.append((t, f[keep], S[keep]))
    if not rows:
        raise ValueError(f"no labelled graph samples for targets={list(targets)} in splits={tuple(splits)}")
    _check_disk_space()
    # PM histories already enter as graph nodes. Do not duplicate full-pool/cell
    # concentrations in the global head, where unselected donors could re-enter.
    gcols = [c for c in D.model_columns(rows[0][1], drop_groups, representation="cells")
             if not re.match(r"^(slot\d+_|cell\d+_|idw_|nb_|group_)", c)]
    gcols = [c for c in gcols if rows[0][1][c].dtype.kind in "fiub"]
    width = max(S.shape[1] for _, _, S in rows)
    nodes = np.concatenate([np.c_[np.full(len(S), col[t]),
                            np.pad(S, ((0, 0), (0, width - S.shape[1])), constant_values=-1)]
                            for t, _, S in rows]).astype(np.int64)
    hour = np.concatenate([C.HOURS.get_indexer(pd.DatetimeIndex(f.time_kst)) for _, f, _ in rows])
    y = np.concatenate([f[[f"y_h{h}" for h in C.HORIZONS]].to_numpy(float) for _, f, _ in rows])
    g = np.concatenate([f[gcols].to_numpy(float) for _, f, _ in rows])
    wind = np.concatenate([np.radians(f["wd"].to_numpy(float)) if "wd" in f and "wind" not in drop_groups
                           else np.full(len(f), np.nan) for _, f, _ in rows])
    meta = pd.concat([f[["station_key", "time_kst"]] for _, f, _ in rows], ignore_index=True)
    return dict(nodes=nodes, hour=hour, y=y, g=g, wind=wind, meta=meta, gcols=gcols,
                current_only="nb_hist" in drop_groups)


class Scaler:
    def fit(self, pm_log, g):
        values = np.asarray(pm_log, dtype=float)
        good = values[np.isfinite(values)]
        self.mu = float(good.mean()) if len(good) else 0.0
        self.sd = float(good.std()) if len(good) else 1.0
        if not np.isfinite(self.sd) or self.sd < 1e-8:
            self.sd = 1.0
        g = np.asarray(g, dtype=float)
        finite = np.isfinite(g)
        n = finite.sum(0)
        self.gmu = np.where(n > 0, np.where(finite, g, 0).sum(0) / np.maximum(n, 1), 0)
        variance = np.where(finite, (g - self.gmu) ** 2, 0).sum(0) / np.maximum(n, 1)
        self.gsd = np.sqrt(variance)
        self.gsd = np.where(np.isfinite(self.gsd) & (self.gsd > 1e-8), self.gsd, 1.0)
        return self


# ------------------------------------------------------------------------------------------ models
def adjacency(xy, wind_to=None, mode="distance"):
    """xy [B x N x 2] km coordinates -> row-normalised A [B x N x N] (self loops added)."""
    d = torch.cdist(xy, xy)
    a = torch.exp(-(d / SIGMA_KM) ** 2)
    if mode == "wind":
        if wind_to is None:
            raise ValueError("wind graph requires wind angles; missing values fall back to distance")
        v = xy[:, None, :, :] - xy[:, :, None, :]                       # j -> i vector, indexed [b, i, j]
        bear = torch.atan2(-v[..., 0], -v[..., 1])                      # direction from j to i (east, north)
        directed = a * torch.clamp(torch.cos(bear - torch.nan_to_num(wind_to)[:, None, None]), min=0.0)
        a = torch.where(torch.isfinite(wind_to)[:, None, None], directed, a)
    a = a + torch.eye(a.shape[1], device=a.device)
    return a / a.sum(-1, keepdim=True)


class GCNGRU(nn.Module):
    def __init__(self, n_glob):
        super().__init__()
        self.w1, self.w2 = nn.Linear(2, 16), nn.Linear(16, 16)
        self.gru = nn.GRU(16, HID, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HID + n_glob, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, len(C.HORIZONS)))

    def forward(self, x, A, g):                                         # x [B, T, N, 2]
        B, T, N, _ = x.shape
        h = torch.relu(torch.einsum("bij,btjc->btic", A, self.w1(x)))
        h = torch.relu(torch.einsum("bij,btjc->btic", A, self.w2(h)))
        _, hn = self.gru(h.permute(0, 2, 1, 3).reshape(B * N, T, -1))
        hn = hn[-1].reshape(B, N, -1)
        return self.head(torch.cat([hn[:, 0], g], 1))                   # node 0 = target


class DCGRUCell(nn.Module):
    """GRU cell whose linear maps are K-step diffusion convolutions (forward + backward random walks)."""

    def __init__(self, c_in, hid, k=2):
        super().__init__()
        self.k = k
        n = c_in + hid
        self.gates = nn.Linear(n * (2 * k + 1), 2 * hid)
        self.cand = nn.Linear(n * (2 * k + 1), hid)

    def diffuse(self, z, P, Pb):
        out, zf, zb = [z], z, z
        for _ in range(self.k):
            zf, zb = P @ zf, Pb @ zb
            out += [zf, zb]
        return torch.cat(out, -1)

    def forward(self, x, h, P, Pb):
        r, u = torch.sigmoid(self.gates(self.diffuse(torch.cat([x, h], -1), P, Pb))).chunk(2, -1)
        c = torch.tanh(self.cand(self.diffuse(torch.cat([x, r * h], -1), P, Pb)))
        return u * h + (1 - u) * c


class DCRNN(nn.Module):
    def __init__(self, n_glob):
        super().__init__()
        self.cell = DCGRUCell(2, HID)
        self.head = nn.Sequential(nn.Linear(HID + n_glob, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, len(C.HORIZONS)))

    def forward(self, x, A, g):
        B, T, N, _ = x.shape
        P = A
        At = A.transpose(1, 2)
        Pb = At / At.sum(-1, keepdim=True)
        h = x.new_zeros(B, N, HID)
        for t in range(T):
            h = self.cell(x[:, t], h, P, Pb)
        return self.head(torch.cat([h[:, 0], g], 1))


# ------------------------------------------------------------------------------------------ training
class Runner:
    def __init__(self, kind, graph="distance", device=None):
        _check_disk_space()
        self.kind, self.graph = kind, graph
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        keys, pm = F.panel()
        xy = F.master().set_index("station_key").loc[keys, ["lon", "lat"]].to_numpy(float)
        self.xy = torch.tensor(np.c_[xy[:, 0] * 111.32 * np.cos(np.radians(36)), xy[:, 1] * 110.57], dtype=torch.float32,
                               device=self.dev)
        self.pm = torch.tensor(np.log1p(pm), dtype=torch.float32, device=self.dev)

    def batch(self, s, idx, train):
        _check_disk_space()
        nodes = torch.as_tensor(s["nodes"][idx], device=self.dev).long()
        hour = torch.as_tensor(s["hour"][idx], device=self.dev).long()
        hrs = hour[:, None] - torch.arange(C.WINDOW - 1, -1, -1, device=self.dev)[None]
        in_time = (hrs >= 0) & (hrs < len(self.pm))
        v = self.pm[hrs.clamp(min=0, max=len(self.pm) - 1)[:, :, None], nodes.clamp(min=0)[:, None, :]]
        ok = torch.isfinite(v) & (nodes >= 0)[:, None, :] & in_time[:, :, None]
        ok[:, :, 0] = False                                                    # target always masked
        if s.get("current_only", False):
            ok[:, :-1] = False
        if train:
            ok &= (torch.rand(ok.shape[0], 1, ok.shape[2], device=self.dev) > NB_DROP)
        z = torch.where(ok, (v - self.sc.mu) / self.sc.sd, torch.zeros_like(v))
        x = torch.stack([z, ok.float()], -1)
        xy = self.xy[nodes.clamp(min=0)]
        xy = torch.where((nodes >= 0)[..., None], xy, xy[:, :1] + 1e4)         # empty slot -> far away
        wind_to = torch.as_tensor(s["wind"][idx], device=self.dev).float() + np.pi
        A = adjacency(xy, wind_to, self.graph)
        glob = (s["g"][idx] - self.sc.gmu) / self.sc.gsd
        g = torch.as_tensor(np.nan_to_num(glob, nan=0.0, posinf=0.0, neginf=0.0), device=self.dev).float()
        d0 = torch.cdist(xy[:, :1], xy)[:, 0, 1:]                              # target -> neighbours
        w = torch.where(ok[:, -1, 1:], 1 / d0.clamp(min=0.1) ** 2, torch.zeros_like(d0))
        base = (w * torch.nan_to_num(v[:, -1, 1:])).sum(1) / w.sum(1).clamp(min=1e-9)
        base = torch.where(w.sum(1) > 0, (base - self.sc.mu) / self.sc.sd, torch.zeros_like(base))
        return x, A, g, base

    def fit(self, tr, va, seed, epochs=30, bs=256, patience=5, max_batches=0):
        _check_disk_space()
        if not len(tr["hour"]) or epochs < 1:
            raise ValueError("graph training requires nonempty samples and at least one epoch")
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        keys, pm = F.panel()
        trs = np.unique(tr["nodes"][:, 0])
        train_years = np.unique(C.HOURS[np.asarray(tr["hour"], dtype=np.int64)].year)
        if 2024 in train_years or np.max(train_years) > 2023:
            raise ValueError("2024+ samples may not be used to fit the graph model/scaler")
        train_time = np.isin(C.HOURS.year, train_years)
        self.scaler_years = tuple(int(y) for y in train_years)
        self.sc = Scaler().fit(np.log1p(pm[train_time][:, trs]), tr["g"])
        net = (GCNGRU if self.kind == "C" else DCRNN)(tr["g"].shape[1]).to(self.dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        ytr = torch.tensor((np.log1p(tr["y"]) - self.sc.mu) / self.sc.sd, dtype=torch.float32, device=self.dev)
        best, state, bad, best_ep = np.inf, None, 0, 0
        for ep in range(epochs):
            _check_disk_space()
            net.train()
            perm = rng.permutation(len(tr["hour"]))
            for b, i in enumerate(range(0, len(perm), bs)):
                if max_batches and b >= max_batches:
                    break
                idx = perm[i:i + bs]
                x, A, g, base = self.batch(tr, idx, True)
                pred = net(x, A, g) + base[:, None]
                y = ytr[idx]
                m = torch.isfinite(y)
                loss = ((pred - torch.nan_to_num(y)) ** 2 * m).sum() / m.sum().clamp(min=1)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite graph training loss; no checkpoint is valid")
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            _check_disk_space()
            self.net = net
            val = self.score(va) if va is not None else -ep
            if val < best - 1e-4:
                best, bad, best_ep, state = val, 0, ep, {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if state is None:
            raise FloatingPointError("no finite graph validation score; check labels and input availability")
        net.load_state_dict(state)
        self.net, self.epochs = net, best_ep + 1          # best epoch count: what phase "final" reuses
        return self

    @torch.no_grad()
    def predict(self, s, bs=1024):
        _check_disk_space()
        self.net.eval()
        if not len(s["hour"]):
            return np.empty((0, len(C.HORIZONS)))
        out = []
        for i in range(0, len(s["hour"]), bs):
            idx = np.arange(i, min(i + bs, len(s["hour"])))
            x, A, g, base = self.batch(s, idx, False)
            out.append((self.net(x, A, g) + base[:, None]).cpu().numpy())
        _check_disk_space()
        z = np.concatenate(out)
        return np.clip(np.expm1(z * self.sc.sd + self.sc.mu), 0, None)

    def score(self, s):
        _check_disk_space()
        from final.evaluate import station_equal_mean
        p = self.predict(s)
        errs = np.abs(p - s["y"])
        scores = [station_equal_mean(errs[:, j], s["meta"].station_key) for j in range(len(C.HORIZONS))]
        return float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan


def to_frame(s, pred, model):
    return pd.concat([s["meta"].assign(h=h, y_hat=pred[:, j], model=model) for j, h in enumerate(C.HORIZONS)], ignore_index=True)
