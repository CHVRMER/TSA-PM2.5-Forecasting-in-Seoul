"""ASOS sensorless experiments, strict LOSO by default, with completed-unit automatic resume.

Model A's default is the simple baseline only: IDW(t) for h=0, IDW(t) carried forward for h>0.
Full / Nearest-K / Wind-K / Optimized-K are INPUT SELECTION policies, not model baselines.
Primary B comparisons share one 32-cell representation. *_slots is an optional separate encoding experiment.
Internal unseen development stations' 2023 labels choose rounds; outer target labels are not consulted.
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
from final.runtime import RunCache, atomic_json, atomic_parquet, digest

COND_COLS = ["season", "wind_sector", "density_tier", "region_group", "coastal", "nearest_valid_km", "n_selected"]


def parse(setting):
    if setting == "full":
        return dict(method="full", k=C.K, rep="cells", drop=())
    m = re.fullmatch(r"(nearest|wind|optimized)_k(\d+)(_nowind)?(_windgraph)?(_slots)?", setting)
    if m:
        if int(m[2]) < 1:
            raise ValueError("K must be positive")
        return dict(method=m[1], k=int(m[2]), rep="slots" if m[5] else "cells", drop=("wind",) if m[3] else ())
    m = re.fullmatch(r"ablate_(\w+)", setting)
    if m and m[1] in D.GROUPS:
        return dict(method="nearest", k=C.K, rep="cells", drop=(m[1],))
    raise ValueError(setting)


def store_for(cfg, horizon=None):
    if cfg["method"] == "optimized":
        from final.s08_optimize import allowed_fn_from
        opt = pd.read_parquet(C.RESULTS / "optimal_groups.parquet")
        return F.FeatureStore("optimized", cfg["k"], allowed_fn_from(opt, horizon), horizon=horizon)
    return F.FeatureStore(cfg["method"], cfg["k"], horizon=horizon)


def scope_suffix(quick=False, targets=None):
    """Keep partial aggregates separate from the established full-run filename."""
    parts = ["quick"] if quick else []
    if targets is not None:
        parts.append("targets-" + digest(sorted(set(targets)))[:12])
    return "__" + "__".join(parts) if parts else ""


def out_path(model, setting, scheme, phase, scenario, quick=False, targets=None):
    d = C.RESULTS / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    hz = "_h" + "-".join(map(str, C.HORIZONS))
    scope = scope_suffix(quick, targets)
    return d / f"{model}__{setting}__{scheme}__{phase}__{scenario}{hz}{scope}.parquet"


def _validation_path(cache, unit):
    return cache.root / ("validation_" + digest(unit) + ".json")


def run(model, setting, scheme="loso", phase="val", scenario="loso", seeds=(11,), quick=False,
        targets=None, resume=True, a_extended=False):
    cfg = parse(setting)
    rounds = D.rounds(scheme)
    if targets is not None:
        target_set = set(targets)
        rounds = [[k for k in group if k in target_set] for group in rounds]
        rounds = [group for group in rounds if group]
        if set(k for group in rounds for k in group) != target_set:
            raise ValueError("--targets must be in the frozen evaluation target list")
    rounds = rounds[:1] if quick else rounds
    if not rounds:
        raise ValueError("No evaluation targets")
    context = {"model": model, "setting": setting, "method": cfg["method"], "scheme": scheme,
               "scenario": scenario, "horizons": C.HORIZONS, "quick": quick, "a_extended": a_extended}
    cache = RunCache(context, resume=resume)
    preds = []
    units = list(C.HORIZONS) if model == "B" or cfg["method"] == "optimized" else [None]
    for r, held in enumerate(rounds):
        tr_sub = F.train_targets(held)[:15] if quick else None
        for focus_h in units:
            store = store_for(cfg, horizon=focus_h)
            hs = tuple(C.HORIZONS) if focus_h is None else (focus_h,)
            for seed in ((0,) if model == "A" else seeds):
                unit = {"held": sorted(held), "h": focus_h, "seed": seed}
                saved = cache.load({**unit, "phase": phase})
                if saved is not None:
                    p, _ = saved
                    preds.append(p)
                    print(f"reused {model}/{setting} round {r + 1}/{len(rounds)} h={hs} seed={seed} {phase}")
                    continue
                started = time.perf_counter()
                ev = D.eval_table(store, held, phase, scenario)
                cond = ev[["station_key", "time_kst", *[c for c in COND_COLS if c in ev]]]
                validation_path = _validation_path(cache, unit)
                selected = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.exists() else None
                details = {}
                if model == "A":
                    from final import model_a as A
                    p = [A.idw_persist(ev, cfg["method"] == "full")]
                    if a_extended and cfg["method"] != "full":
                        sel = {k: store.selection(k, D.eval_exclusion(k, scenario)) for k in held}
                        trs = tr_sub or F.train_targets(held)
                        correl = {s: A.fit_correlogram(trs, s, phase=phase) for s in ("cold", "warm")}
                        p.append(A.kriging(ev, sel, correl))
                        donors = sorted({F.panel()[0][i] for S in sel.values() for i in np.unique(S[S >= 0])})
                        if donors and any(h > 0 for h in hs):
                            fc = A.sarima_forecasts(donors, phase=phase)
                            p.append(A.sarima_idw(ev, sel, fc))
                    p = pd.concat(p, ignore_index=True)
                elif model == "B":
                    from final import model_b as B
                    tr = D.train_table(store, held, phase, tr_sub)
                    cols = D.model_columns(tr, cfg["drop"], cfg["rep"])
                    if phase == "val":
                        tuning, iv, manifest = D.internal_validation_tables(store, held, tr_sub)
                        validation_scores = {}
                        p, used = B.fit_predict(tr, ev, cols, seed, phase, max_rounds=200 if quick else 2000,
                                               validation=iv, tuning_train=tuning, horizons=hs, diagnostics=validation_scores)
                        selected = {"rounds": {str(h): int(v) for h, v in used.items()},
                                    "internal_validation": manifest, "selection_scores": validation_scores}
                        atomic_json(validation_path, selected)
                    else:
                        if selected is None:
                            raise ValueError(f"No matching validation checkpoint: {validation_path}; run this configuration in val first")
                        p, used = B.fit_predict(tr, ev, cols, seed, phase, rounds=selected["rounds"], horizons=hs)
                    details = {"validated": selected, "actual_rounds": used, "representation": cfg["rep"]}
                    p["model"] = "B_lgbm"
                elif model in ("C", "D"):
                    from final import model_cd as M
                    trs = tr_sub or F.train_targets(held)
                    if phase == "val":
                        # Reuse exactly the same spatial split as B; no outer targets or future years.
                        _, _, manifest = D.internal_validation_tables(store, held, tr_sub)
                        ex = manifest["excluded"]
                        tt = M.build_samples(store, manifest["train_keys"], lambda k: ex, ("train",), cfg["drop"])
                        vv = M.build_samples(store, manifest["validation_keys"], lambda k: ex, ("validation",), cfg["drop"])
                        tune = M.Runner(model, "wind" if "_windgraph" in setting else "distance")
                        tune.fit(tt, vv, seed, epochs=2 if quick else 30, max_batches=20 if quick else 0)
                        selected = {"epochs": tune.epochs, "internal_validation": manifest,
                                    "note": "joint multi-horizon stopping criterion"}
                        atomic_json(validation_path, selected)
                    elif selected is None:
                        raise ValueError(f"No matching validated C/D epoch count: {validation_path}")
                    tr = M.build_samples(store, trs, lambda k: held, D.PHASE[phase][0], cfg["drop"])
                    es = M.build_samples(store, held, lambda k: D.eval_exclusion(k, scenario),
                                         (D.PHASE[phase][1],), cfg["drop"])
                    fitted = M.Runner(model, "wind" if "_windgraph" in setting else "distance")
                    fitted.fit(tr, None, seed, epochs=int(selected["epochs"]), max_batches=20 if quick else 0)
                    p = M.to_frame(es, fitted.predict(es), "C_gcngru" if model == "C" else "D_dcrnn")
                    details = {"validated": selected, "actual_epochs": fitted.epochs}
                else:
                    raise ValueError(model)
                p = p[p.h.isin(hs)].merge(cond, on=["station_key", "time_kst"], how="left", validate="many_to_one")
                p = p.assign(setting=setting, scheme=scheme, phase=phase, scenario=scenario, seed=seed,
                             protocol_version=C.PIPELINE_VERSION)
                details["seconds"] = round(time.perf_counter() - started, 3)
                cache.save({**unit, "phase": phase}, p, details)
                preds.append(p)
                print(f"completed {model}/{setting} round {r + 1}/{len(rounds)} h={hs} seed={seed} {phase}: {details['seconds']:.1f}s")
    out = pd.concat(preds, ignore_index=True)
    atomic_parquet(out_path(model, setting, scheme, phase, scenario, quick=quick, targets=targets), out)
    return out


def time_inference(setting, n=5, horizon=0):
    """Selection + feature generation; excludes training and disk-cache reuse, includes selection cost."""
    cfg = parse(setting)
    store = store_for(cfg, horizon=horizon)
    ts = F.master().station_key[F.master().is_target].tolist()[:n]
    started = time.perf_counter()
    for k in ts:
        F.target_table(k, frozenset([k]), cfg["method"], cfg["k"], store.allowed_fn)
    return (time.perf_counter() - started) / len(ts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["A", "B", "C", "D"])
    ap.add_argument("--setting", required=True)
    ap.add_argument("--scheme", default="loso", choices=["loso", "fold"])
    ap.add_argument("--phase", default="val", choices=["val", "final"])
    ap.add_argument("--scenario", default="loso")
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--quick", action="store_true", help="one LOSO round, 15 training sites, capped iterations")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--a-extended", action="store_true", help="also run optional kriging / SARIMA+IDW")
    a = ap.parse_args()
    if a.phase == "final":
        print("2024 re-evaluation: freeze all settings on internal 2023 validation before running final.")
    out = run(a.model, a.setting, a.scheme, a.phase, a.scenario, tuple(a.seeds), a.quick,
              targets=a.targets, resume=not a.no_resume, a_extended=a.a_extended)
    from final.evaluate import score
    print(score(out).round(3).to_string(index=False))
