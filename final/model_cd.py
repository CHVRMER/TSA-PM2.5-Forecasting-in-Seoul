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
import warnings
import os
import torch
from torch import nn

from final import config as C
from final import data as D
from final import features as F

SIGMA_KM = 10.0          # (val)
NB_DROP = 0.2            # (val)
HID = 32


def select_device(device=None):
    """Explicit argument/env override, then CUDA -> Apple MPS -> CPU."""
    requested = device or os.environ.get("TSA_TORCH_DEVICE")
    if requested:
        selected = torch.device(requested)
        if selected.type not in ("cpu", "cuda", "mps"):
            raise ValueError("TSA_TORCH_DEVICE must be cpu, cuda or mps")
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if selected.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS was requested but is unavailable")
        return str(selected)
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _check_disk_space():
    # Even in-memory graph training can grow the OS page file. Check both
    # runtime destinations at bounded work boundaries without touching RNGs.
    from final.runtime import ensure_disk_space
    ensure_disk_space(C.WORK)
    ensure_disk_space(C.RESULTS)


# ------------------------------------------------------------------------------------------ data
def _global_candidates(frame, drop_groups=()):
    return [c for c in D.model_columns(frame, drop_groups, representation="cells")
            if not re.match(r"^(slot\d+_|cell\d+_|idw_|nb_|group_)", c)]


def _global_array(frame, columns):
    aligned = frame.reindex(columns=columns)
    # Plain object columns containing pd.NA do not honor DataFrame.to_numpy's
    # na_value during mixed-block conversion. Normalize just those columns.
    for c in columns:
        if aligned[c].dtype.kind in "OUS":
            aligned[c] = pd.to_numeric(aligned[c], errors="raise")
    return aligned.to_numpy(dtype=float, na_value=np.nan)


def _check_global_schema(samples, expected=None, width=None):
    values = np.asarray(samples["g"])
    names = samples.get("gcols")
    if values.ndim != 2 or (width is not None and values.shape[1] != width):
        raise ValueError("Graph global feature width does not match training")
    if names is not None and (len(names) != values.shape[1] or len(names) != len(set(names))):
        raise ValueError("Invalid graph global feature names/width")
    if expected is not None and (names is None or list(names) != list(expected)):
        raise ValueError("Graph global feature order does not match training")


def _horizons(horizons=None):
    values = tuple(C.HORIZONS if horizons is None else horizons)
    if (not values or any(type(h) is not int or h < 0 for h in values)
            or len(values) != len(set(values)) or not set(values) <= set(C.HORIZONS)):
        raise ValueError("Graph horizons must be a nonempty distinct subset of C.HORIZONS")
    return values


def _check_horizons(samples, horizons):
    actual = tuple(samples.get("horizons", C.HORIZONS))
    if actual != tuple(horizons):
        raise ValueError("Graph sample horizons do not match the fitted model")
    if "y" in samples:
        labels = np.asarray(samples["y"])
        if labels.ndim != 2 or labels.shape[1] != len(horizons):
            raise ValueError("Graph label width does not match its horizons")


def build_samples(store, targets, exclude, splits, drop_groups=(), *, gcols=None, horizons=None):
    """Build graph samples; infer global schema only from training frames.

    With ``gcols`` supplied, preserve the training schema/order and ignore extra
    evaluation-only columns. A missing station column is missing data (NaN), not
    a zero measurement. Existing feature caches are read without rewriting them.
    """
    _check_disk_space()
    hs = _horizons(horizons)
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
        keep = f.split.isin(splits).to_numpy() & np.isfinite(f[[f"y_h{h}" for h in hs]].to_numpy()).any(1)
        if keep.any():
            rows.append((t, f[keep], S[keep]))
    if not rows:
        raise ValueError(f"no labelled graph samples for targets={list(targets)} in splits={tuple(splits)}")
    _check_disk_space()
    # PM histories enter through graph nodes, never through a global shortcut.
    if gcols is None:
        numeric = set()
        for _, frame, _ in rows:
            for c in _global_candidates(frame, drop_groups):
                column = frame[c]
                if (pd.api.types.is_numeric_dtype(column.dtype)
                        or pd.api.types.is_bool_dtype(column.dtype)
                        # Fresh coastal metadata can be object(bool); cached tables infer bool.
                        or (c == "coastal" and column.notna().any()
                            and pd.api.types.is_bool_dtype(column.dropna().infer_objects().dtype))
                        or (column.dtype.kind == "O" and column.isna().all() and c not in D.CAT_COLS)):
                    numeric.add(c)
        gcols = sorted(numeric)
    else:
        gcols = list(gcols)
        if len(gcols) != len(set(gcols)) or set(gcols) - set(_global_candidates(pd.DataFrame(columns=gcols), drop_groups)):
            raise ValueError("Invalid or duplicate graph global feature schema")
    width = max(S.shape[1] for _, _, S in rows)
    nodes = np.concatenate([np.c_[np.full(len(S), col[t]),
                            np.pad(S, ((0, 0), (0, width - S.shape[1])), constant_values=-1)]
                            for t, _, S in rows]).astype(np.int64)
    hour = np.concatenate([C.HOURS.get_indexer(pd.DatetimeIndex(f.time_kst)) for _, f, _ in rows])
    y = np.concatenate([f[[f"y_h{h}" for h in hs]].to_numpy(float) for _, f, _ in rows])
    try:
        g = np.concatenate([_global_array(f, gcols) for _, f, _ in rows])
    except (TypeError, ValueError) as error:
        raise ValueError("Graph global features must be numeric or missing") from error
    wind = np.concatenate([np.radians(f["wd"].to_numpy(float)) if "wd" in f and "wind" not in drop_groups
                           else np.full(len(f), np.nan) for _, f, _ in rows])
    meta = pd.concat([f[["station_key", "time_kst"]] for _, f, _ in rows], ignore_index=True)
    result = dict(nodes=nodes, hour=hour, y=y, g=g, wind=wind, meta=meta, gcols=gcols,
                  current_only="nb_hist" in drop_groups)
    if horizons is not None:
        result["horizons"] = hs
    return result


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


def _global_values(samples, idx, columns=()):
    """Align evaluation globals to the fitted schema; absent channels stay missing."""
    values = samples["g"][idx]
    if not columns or tuple(samples.get("gcols", ())) == tuple(columns):
        return values
    source = {c: i for i, c in enumerate(samples.get("gcols", ()))}
    aligned = np.full((len(idx), len(columns)), np.nan)
    for j, c in enumerate(columns):
        if c in source:
            aligned[:, j] = values[:, source[c]]
    return aligned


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
    def __init__(self, n_glob, horizons=None):
        super().__init__()
        self.w1, self.w2 = nn.Linear(2, 16), nn.Linear(16, 16)
        self.gru = nn.GRU(16, HID, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HID + n_glob, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, len(_horizons(horizons))))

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
    def __init__(self, n_glob, horizons=None):
        super().__init__()
        self.cell = DCGRUCell(2, HID)
        self.head = nn.Sequential(nn.Linear(HID + n_glob, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, len(_horizons(horizons))))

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
    def __init__(self, kind, graph="distance", device=None, horizons=None):
        _check_disk_space()
        self.horizons = _horizons(horizons)
        self.kind, self.graph = kind, graph
        self.dev = select_device(device)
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
        wind_to = torch.as_tensor(s["wind"][idx], dtype=torch.float32, device=self.dev) + np.pi
        A = adjacency(xy, wind_to, self.graph)
        glob = (_global_values(s, idx, getattr(self, "gcols", ())) - self.sc.gmu) / self.sc.gsd
        g = torch.as_tensor(np.nan_to_num(glob, nan=0.0, posinf=0.0, neginf=0.0), dtype=torch.float32, device=self.dev)
        d0 = torch.cdist(xy[:, :1], xy)[:, 0, 1:]                              # target -> neighbours
        w = torch.where(ok[:, -1, 1:], 1 / d0.clamp(min=0.1) ** 2, torch.zeros_like(d0))
        base = (w * torch.nan_to_num(v[:, -1, 1:])).sum(1) / w.sum(1).clamp(min=1e-9)
        base = torch.where(w.sum(1) > 0, (base - self.sc.mu) / self.sc.sd, torch.zeros_like(base))
        return x, A, g, base

    def fit(self, tr, va, seed, epochs=30, bs=256, patience=5, max_batches=0,
            checkpoint_dir=None, checkpoint_context=None, resume=True, on_checkpoint=None):
        _check_disk_space()
        if not len(tr["hour"]) or epochs < 1 or bs < 1 or patience < 1 or max_batches < 0:
            raise ValueError("graph training requires nonempty samples, positive epochs/batch/patience and nonnegative max_batches")
        self.gcols = tr.get("gcols")
        _check_horizons(tr, self.horizons)
        if va is not None:
            _check_horizons(va, self.horizons)
        _check_global_schema(tr)
        if va is not None:
            _check_global_schema(va, self.gcols, tr["g"].shape[1])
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
        self.gcols = tuple(tr["gcols"]) if tr.get("gcols") is not None else None
        net = (GCNGRU if self.kind == "C" else DCRNN)(tr["g"].shape[1], horizons=self.horizons).to(self.dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        ytr = torch.tensor((np.log1p(tr["y"]) - self.sc.mu) / self.sc.sd, dtype=torch.float32, device=self.dev)
        best, state, bad, best_ep = np.inf, None, 0, 0
        start, store, restored, finished = 0, None, False, False
        if checkpoint_dir is not None:
            from final.graph_checkpoint import (EpochStore, capture_rng, content_hash, environment,
                                               restore_rng, samples_hash)
            from final.runtime import code_fingerprint
            identity = {"schema": "graph-fit-v1", "code": code_fingerprint(),
                        "model": self._checkpoint_model_config(),
                        "software": {"torch": str(torch.__version__).split("+", 1)[0],
                                     "numpy": np.__version__, "pandas": pd.__version__},
                        "context": checkpoint_context or {},
                        "params": dict(seed=int(seed), epochs=int(epochs), bs=int(bs),
                                       patience=int(patience), max_batches=int(max_batches)),
                        "train": samples_hash(tr), "validation": samples_hash(va),
                        "panel": content_hash(pm), "keys": list(keys),
                        "xy": content_hash(self.xy), "hours": content_hash(C.HOURS.astype(str).to_numpy())}
            store = EpochStore(checkpoint_dir, identity)
            self.checkpoint_identity = store.signature
            if not resume:
                store.start_fresh()
            saved, saved_path = store.load() if resume else (None, None)
            if saved is not None:
                if saved.get("environment") != environment(self.dev):
                    warnings.warn("Restoring graph training on different hardware/thread/backend settings; "
                                  "model and optimizer resume, but bitwise reproducibility is not guaranteed.", RuntimeWarning)
                net.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
                for item in opt.state.values():
                    for key, value in item.items():
                        if torch.is_tensor(value) and key != "step":
                            item[key] = value.to(self.dev)
                self._restore_scaler(saved["scaler"])
                self.scaler_years = tuple(saved["scaler_years"])
                best, bad, best_ep = saved["best"], saved["bad"], saved["best_ep"]
                state = {key: value.to(self.dev) for key, value in saved["best_model"].items()}
                start, finished, restored = saved["epoch"], saved["finished"], True
                restore_rng(saved["rng"], rng, self.dev)
                self.checkpoint_path = saved_path
                self.completed_epochs = start
                if on_checkpoint is not None:
                    on_checkpoint(saved_path, dict(epoch=start, finished=finished, restored=True))
                print(f"{self.kind}: restored graph training after epoch {start}; finished={finished}", flush=True)
        from final.failure_report import progress
        for ep in range(start, epochs) if not finished else ():
            if checkpoint_dir is not None:
                progress(epoch=ep + 1, batch=None)
            _check_disk_space()
            net.train()
            perm = rng.permutation(len(tr["hour"]))
            for b, i in enumerate(range(0, len(perm), bs)):
                if max_batches and b >= max_batches:
                    break
                if checkpoint_dir is not None:
                    progress(batch=b + 1)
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
            finished = bad >= patience or ep + 1 >= epochs
            if store is not None:
                payload = {"model": net.state_dict(), "optimizer": opt.state_dict(),
                           "best_model": state, "best": best, "bad": bad, "best_ep": best_ep,
                           "epoch": ep + 1, "finished": finished,
                           "scaler": dict(mu=self.sc.mu, sd=self.sc.sd, gmu=self.sc.gmu, gsd=self.sc.gsd),
                           "scaler_years": list(self.scaler_years), "rng": capture_rng(rng, self.dev),
                           "environment": environment(self.dev)}
                self.checkpoint_path = store.save(payload)
                self.completed_epochs = ep + 1
                if on_checkpoint is not None:
                    on_checkpoint(self.checkpoint_path, dict(epoch=ep + 1, finished=finished, restored=False))
            if finished:
                break
        if state is None:
            raise FloatingPointError("no finite graph validation score; check labels and input availability")
        net.load_state_dict(state)
        self.net, self.epochs = net, best_ep + 1          # best epoch count: what phase "final" reuses
        self.gcols = tr.get("gcols")
        return self

    def _checkpoint_model_config(self):
        return dict(kind=self.kind, graph=self.graph, hid=HID, sigma_km=SIGMA_KM,
                    neighbor_dropout=NB_DROP, window=C.WINDOW, horizons=list(self.horizons))

    def _restore_scaler(self, saved):
        self.sc = Scaler()
        self.sc.mu, self.sc.sd = saved["mu"], saved["sd"]
        self.sc.gmu, self.sc.gsd = saved["gmu"].cpu().numpy(), saved["gsd"].cpu().numpy()

    @classmethod
    def load_checkpoint(cls, path, device=None):
        """Load the best model for inference; prepared panel/master must match.

        An in-progress checkpoint may be used for best-so-far inference. To
        continue optimization use fit() with the original data and arguments.
        """
        from final.graph_checkpoint import content_hash, load_checkpoint_file
        from final.runtime import code_fingerprint
        payload = load_checkpoint_file(path)
        identity = payload["identity"]
        from final.resume_compat import compatible_graph_codes
        if identity["code"] not in compatible_graph_codes(identity["model"]["kind"]):
            raise ValueError("Inference checkpoint code version mismatch")
        config = identity["model"]
        runner = cls(config["kind"], config["graph"], device=device, horizons=config["horizons"])
        if runner._checkpoint_model_config() != config:
            raise ValueError("Inference graph model configuration mismatch")
        keys, pm = F.panel()
        if (identity["keys"] != list(keys) or identity["panel"] != content_hash(pm)
                or identity["xy"] != content_hash(runner.xy)
                or identity["hours"] != content_hash(C.HOURS.astype(str).to_numpy())):
            raise ValueError("Inference panel/master/time-axis does not match the checkpoint")
        runner._restore_scaler(payload["scaler"])
        runner.scaler_years = tuple(payload["scaler_years"])
        runner.net = (GCNGRU if runner.kind == "C" else DCRNN)(len(runner.sc.gmu), horizons=runner.horizons).to(runner.dev)
        runner.net.load_state_dict(payload["best_model"])
        runner.net.eval()
        runner.epochs = payload["best_ep"] + 1
        runner.completed_epochs = payload["epoch"]
        runner.gcols = identity["train"].get("gcols")
        runner.checkpoint_path = path
        return runner

    @torch.no_grad()
    def predict(self, s, bs=1024):
        _check_disk_space()
        self.net.eval()
        _check_horizons(s, self.horizons)
        _check_global_schema(s, getattr(self, "gcols", None), len(self.sc.gmu))
        if not len(s["hour"]):
            return np.empty((0, len(self.horizons)))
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
        scores = [station_equal_mean(errs[:, j], s["meta"].station_key) for j in range(len(self.horizons))]
        return float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan


def to_frame(s, pred, model, horizons=None):
    hs = _horizons(s.get("horizons") if horizons is None else horizons)
    _check_horizons(s, hs)
    if np.asarray(pred).shape != (len(s["meta"]), len(hs)):
        raise ValueError("Graph prediction shape does not match sample horizons")
    return pd.concat([s["meta"].assign(h=h, y_hat=pred[:, j], model=model)
                      for j, h in enumerate(hs)], ignore_index=True)
