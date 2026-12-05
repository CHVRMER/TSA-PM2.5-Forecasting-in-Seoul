"""Run one model x setting x spatial scheme x phase and save predictions in the common format.

Settings (E2 2x2, E3 ablation, E4 K, E5 optimised, E6 China):
  full                      all cells in 50 km (A: IDW over the whole pool; B: cells representation)
  nearest_k{K} / wind_k{K}  K selected neighbours (slots representation); *_nowind drops the wind feature group
  optimized_k{K}            neighbours restricted to the cells kept for the row's condition (needs s08 output)
  ablate_<group>            nearest_k8 without one feature group (data.GROUPS), e.g. ablate_china = Korea only
Schemes: loso (one round per target) | fold (N_TARGET_FOLDS rounds). Phases: val (2023) | final (2024, once).
Scenario: loso | sparse | buffer<r> | matched | drop<p>[_<rep>] - see data.eval_exclusion.

Usage: python -m final.experiments --model B --setting nearest_k8 --scheme fold --phase val [--quick]
"""
import argparse
import json
import re
import time

import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import features as F

COND_COLS = ["season", "wind_sector", "density_tier", "region_group", "coastal", "nearest_valid_km"]


def parse(setting):
    if setting == "full":
        return dict(method="full", k=C.K, rep="cells", drop=())
    m = re.match(r"^(nearest|wind|optimized)_k(\d+)(_nowind)?(?:_windgraph)?$", setting)   # _windgraph: D only
    if m:
        return dict(method=m[1], k=int(m[2]), rep="slots", drop=("wind",) if m[3] else ())
    m = re.match(r"^ablate_(\w+)$", setting)
    if m and m[1] in D.GROUPS:
        return dict(method="nearest", k=C.K, rep="slots", drop=(m[1],))
    raise ValueError(setting)


def store_for(cfg):
    if cfg["method"] == "optimized":
        from final.s08_optimize import allowed_fn_from
        opt = pd.read_parquet(C.RESULTS / "optimal_groups.parquet")
        return F.FeatureStore("optimized", cfg["k"], allowed_fn_from(opt))
    return F.FeatureStore(cfg["method"], cfg["k"])


def out_path(model, setting, scheme, phase, scenario):
    d = C.RESULTS / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{model}__{setting}__{scheme}__{phase}__{scenario}.parquet"


def run(model, setting, scheme, phase, scenario="loso", seeds=(11,), quick=False):
    cfg = parse(setting)
    store = store_for(cfg)
    rounds = D.rounds(scheme)[: 1 if quick else None]
    log_path = C.RESULTS / "runlog.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    preds = []
    for r, held in enumerate(rounds):
        tr_sub = F.train_targets(held)[:15] if quick else None
        ev = D.eval_table(store, held, phase, scenario)
        cond = ev[["station_key", "time_kst"] + [c for c in COND_COLS if c in ev]]
        key = f"{model}|{setting}|{scheme}|round{r}"
        t0 = time.time()
        if model == "A":
            from final import model_a as A
            p = [A.idw_persist(ev, cfg["method"] == "full")]
            if cfg["method"] != "full":
                sel = {k: store.selection(k, D.eval_exclusion(k, scenario)) for k in held}
                trs = tr_sub or F.train_targets(held)
                correl = {s: A.fit_correlogram(trs, s) for s in ("cold", "warm")}
                p.append(A.kriging(ev, sel, correl))
                if not quick:
                    fc = A.sarima_forecasts(sorted({F.panel()[0][i] for S in sel.values() for i in np.unique(S[S >= 0])}))
                    p.append(A.sarima_idw(ev, sel, fc))
            p = pd.concat(p, ignore_index=True).assign(seed=0)
        elif model == "B":
            from final import model_b as B
            tr = D.train_table(store, held, phase, tr_sub)
            cols = D.model_columns(tr, cfg["drop"], cfg["rep"])
            p = []
            for s in seeds:
                ps, used = B.fit_predict(tr, ev, cols, s, phase, rounds=log.get(key.replace("final", "val"), {}).get(str(s)),
                                         max_rounds=200 if quick else 2000)
                log.setdefault(key, {})[str(s)] = {str(h): v for h, v in used.items()}
                p.append(ps.assign(model="B_lgbm", seed=s))
            p = pd.concat(p, ignore_index=True)
        elif model in ("C", "D"):
            from final import model_cd as M
            splits = D.PHASE[phase][0]
            trs = tr_sub or F.train_targets(held)
            es = []
            if phase == "val":      # early stopping on held-back TRAINING stations (their 2021-22 rows), never on `held`
                es = sorted(np.random.default_rng(C.SEED + r).choice(trs, max(2, len(trs) // 6), replace=False))
            tr = M.build_samples(store, [k for k in trs if k not in es], lambda k: held, splits)
            va = M.build_samples(store, es, lambda k: held, splits) if es else None
            evs = M.build_samples(store, held, lambda k: D.eval_exclusion(k, scenario),
                                  (D.PHASE[phase][1],))
            p = []
            for s in seeds:
                graph = "wind" if setting.endswith("_windgraph") else "distance"
                run_ = M.Runner(model, graph)
                ep = log.get(key.replace("final", "val"), {}).get(str(s), {}).get("epochs", 30)
                run_.fit(tr, va, s, epochs=2 if quick else ep, max_batches=20 if quick else 0)
                log.setdefault(key, {})[str(s)] = {"epochs": run_.epochs}
                p.append(M.to_frame(evs, run_.predict(evs), "C_gcngru" if model == "C" else "D_dcrnn").assign(seed=s))
            p = pd.concat(p, ignore_index=True)
        else:
            raise ValueError(model)
        log.setdefault("seconds", {})[key] = round(time.time() - t0, 1)
        preds.append(p.merge(cond, on=["station_key", "time_kst"], how="left"))
    out = pd.concat(preds, ignore_index=True).assign(setting=setting, scheme=scheme, phase=phase, scenario=scenario)
    out.to_parquet(out_path(model, setting, scheme, phase, scenario), index=False)
    log_path.write_text(json.dumps(log, indent=1))
    return out


def time_inference(setting, n=5):
    """E4: wall time to select neighbours + build features for n targets from scratch (no cache), per target."""
    cfg = parse(setting)
    ts = F.master().station_key[F.master().is_target].tolist()[:n]
    t0 = time.time()
    for k in ts:
        F.target_table(k, frozenset([k]), cfg["method"], cfg["k"])
    return (time.time() - t0) / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["A", "B", "C", "D"])
    ap.add_argument("--setting", required=True)
    ap.add_argument("--scheme", default="fold", choices=["loso", "fold"])
    ap.add_argument("--phase", default="val", choices=["val", "final"])
    ap.add_argument("--scenario", default="loso", help="loso | sparse | buffer<r> | matched | drop<p>[_<rep>]")
    ap.add_argument("--seeds", nargs="+", type=int, default=[11])
    ap.add_argument("--quick", action="store_true", help="1 round, 15 training stations, few iterations (smoke test)")
    a = ap.parse_args()
    if a.phase == "final":
        print("phase 'final' reads 2024: run it once per setting, after every setting is fixed on 2023.")
    out = run(a.model, a.setting, a.scheme, a.phase, a.scenario, tuple(a.seeds), a.quick)
    from final.evaluate import score
    print(score(out).round(3).to_string(index=False))
