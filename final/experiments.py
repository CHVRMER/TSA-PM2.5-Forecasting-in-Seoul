"""ASOS sensorless experiments, strict LOSO by default, with completed-unit automatic resume.

Model A's default is the simple baseline only: IDW(t) for h=0, IDW(t) carried forward for h>0.
Full / Nearest-K / Wind-K / Optimized-K are INPUT SELECTION policies, not model baselines.
Primary B comparisons share one 32-cell representation. *_slots is an optional separate encoding experiment.
Internal unseen development stations' 2023 labels choose rounds; outer target labels are not consulted.
"""
import argparse
import gc
import json
import re
import time

import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import features as F
from final.runtime import RunCache, atomic_json, atomic_parquet, digest, ensure_disk_space, LowDiskSpace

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
    return cache.validation_path(unit)


def _read_validation(path, model, hs, phase):
    if not path.exists():
        return None
    try:
        selected = json.loads(path.read_text(encoding="utf-8"))
        if model == "B":
            from final.model_b import rounds_for
            for h in hs:
                rounds_for(selected["rounds"], h)
        elif model in ("C", "D"):
            value = selected["epochs"]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("invalid graph epoch count")
        return selected
    except (OSError, ValueError, KeyError, TypeError):
        if phase == "val":
            print(f"invalid validation record; selecting again: {path.name}", flush=True)
            return None
        raise ValueError(f"Invalid validation record: {path}; run matching val again") from None


def _run_lightgbm(store, held, phase, tr_sub, ev, cfg, seed, hs, selected, validation_path, quick,
                  validation_identity=None):
    """Tune, free tuning data, then assemble outer training data; return only small predictions."""
    from final import model_b as B

    ensure_disk_space(C.WORK)
    ensure_disk_space(C.RESULTS)
    if phase != "val" and selected is None:
        raise ValueError(f"No matching validation checkpoint: {validation_path}; run this configuration in val first")
    print(f"reading B category metadata h={hs} seed={seed} {phase}", flush=True)
    schema = []
    categories = D.training_categories(store, held, phase, tr_sub, schema_out=schema)
    cols = D.model_columns(pd.DataFrame(columns=schema) if schema else ev, cfg["drop"], cfg["rep"])
    absent = [c for c in cols if c not in ev]
    if absent:
        ev = ev.reindex(columns=[*ev.columns, *absent])
    if phase == "val" and selected is None:
        print(f"preparing B internal validation h={hs} seed={seed}", flush=True)
        # Preserve the original categorical universe even though outer numeric rows
        # are deliberately not kept alive during tuning.
        tuning, iv, manifest = D.internal_validation_tables(store, held, tr_sub, columns=cols, horizons=hs,
                                                           label_horizon=hs[0] if len(hs) == 1 else None)
        if set(held) & (set(tuning.station_key) | set(iv.station_key)):
            raise ValueError("Outer target labels must not enter internal tuning")
        categories = B.category_levels((ev, iv), cols, categories)
        validation_scores = {}
        print(f"tuning B h={hs}: train_rows={len(tuning)} validation_rows={len(iv)} features={len(cols)}", flush=True)
        used = B.select_rounds(tuning, iv, cols, seed, max_rounds=200 if quick else 2000,
                               horizons=hs, diagnostics=validation_scores, categories=categories)
        selected = {"rounds": {str(h): int(v) for h, v in used.items()},
                    "internal_validation": manifest, "selection_scores": validation_scores,
                    "category_levels": categories}
        if validation_identity is not None:
            selected["identity"] = validation_identity
        atomic_json(validation_path, selected)
        del tuning, iv
        gc.collect()
    elif phase == "val" and selected is not None:
        categories = B.category_levels((ev,), cols, selected.get("category_levels", categories))
        print(f"reused B validation rounds h={hs} seed={seed}", flush=True)
    elif selected is None:
        raise ValueError(f"No matching validation checkpoint: {validation_path}; run this configuration in val first")
    print(f"preparing B outer training h={hs} seed={seed} {phase}", flush=True)
    tr = D.train_table(store, held, phase, tr_sub, columns=cols, horizons=hs,
                       label_horizon=hs[0] if len(hs) == 1 else None)
    print(f"fitting B h={hs}: train_rows={len(tr)} features={len(cols)} {phase}", flush=True)
    p, used = B.fit_predict(tr, ev, cols, seed, phase, rounds=selected["rounds"],
                            horizons=hs, categories=categories)
    details = {"validated": selected, "actual_rounds": used, "representation": cfg["rep"]}
    del tr
    gc.collect()
    p["model"] = "B_lgbm"
    return p, details


def _run(model, setting, scheme="loso", phase="val", scenario="loso", seeds=(11,), quick=False,
        targets=None, resume=True, a_extended=False, focus_horizon=None, release_internal_cache=False):
    if scheme == "common":
        from final.common_protocol import validate_targets
        targets = validate_targets(targets)
        if scenario != "loso":
            raise ValueError("Common mode evaluates one missing target at a time (scenario='loso')")
    ensure_disk_space(C.WORK)
    ensure_disk_space(C.RESULTS)
    cfg = parse(setting)
    if focus_horizon is not None:
        if (model not in ("C", "D") or cfg["method"] != "optimized"
                or type(focus_horizon) is not int or focus_horizon not in C.HORIZONS):
            raise ValueError("focus_horizon requires C/D Optimized-K and a configured horizon")
    if release_internal_cache and (model not in ("C", "D") or cfg["method"] != "optimized"
                                   or phase != "val" or focus_horizon is None):
        raise ValueError("Internal cache release requires focused C/D Optimized validation")
    # Only graph training opts into Drive. A/B/s08 remain unchanged.
    from final.drive_backup import DriveBackup
    drive = DriveBackup.from_env(C.RESULTS) if model in ("C", "D") else None
    if drive is not None:
        drive.preflight()  # fail before expensive feature assembly or training
    rounds = D.rounds(scheme)
    if targets is not None:
        target_set = set(targets)
        rounds = [[k for k in group if k in target_set] for group in rounds]
        rounds = [group for group in rounds if group]
        extra = target_set - set(k for group in rounds for k in group)
        if extra and scheme == "common" and len(targets) == 64:
            # TARGETS64 adds input stations outside the frozen list; all are held out of training.
            m = F.master()
            ok = set(m.station_key[m.country.eq("KR") & m.is_input])
            if not extra <= ok:
                raise ValueError(f"64-target stations are not domestic input stations: {sorted(extra - ok)}")
            rounds = [rounds[0] + sorted(extra)] if rounds else [sorted(extra)]
        elif extra:
            raise ValueError("--targets must be in the frozen evaluation target list")
    rounds = rounds[:1] if quick else rounds
    if not rounds:
        raise ValueError("No evaluation targets")
    context = {"model": model, "setting": setting, "method": cfg["method"], "scheme": scheme,
               "scenario": scenario, "horizons": C.HORIZONS, "quick": quick, "a_extended": a_extended}
    if scheme == "common":
        from final.common_protocol import design_for
        context.update(experiment_design=design_for(targets), common_targets=targets,
                       training_exclusion="all_common_targets", evaluation_exclusion="current_target_only")
        print(f"{model} COMMON: {len(targets)} training-held-out sites; one fit per setting/phase; evaluation hides only current target", flush=True)
    if model in ("C", "D"):
        from final import model_cd as M
        # Device arithmetic can differ: do not resume CPU results as an MPS/CUDA run.
        context["torch_device"] = M.select_device()
    cache = RunCache(context, resume=resume)
    preds = []
    units = list(C.HORIZONS) if model == "B" or cfg["method"] == "optimized" else [None]
    if focus_horizon is not None:
        units = [focus_horizon]
    for r, held in enumerate(rounds):
        from final.failure_report import progress
        if model in ("C", "D"):
            progress(stage="feature_store", held=sorted(held), round=r + 1, total_rounds=len(rounds))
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
                from final.failure_report import progress
                if model in ("C", "D"):
                    progress(stage="evaluation_inputs", held=sorted(held), round=r + 1, total_rounds=len(rounds),
                             horizons=list(hs), seed=seed, epoch=None, batch=None, last_completed_epoch=None)
                started = time.perf_counter()
                ensure_disk_space(C.WORK)
                ensure_disk_space(C.RESULTS)
                ev = D.eval_table(store, held, phase, scenario)
                cond = ev[["station_key", "time_kst", *[c for c in COND_COLS if c in ev]]]
                validation_path = _validation_path(cache, unit)
                selected = _read_validation(validation_path, model, hs, phase)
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
                    p, details = _run_lightgbm(store, held, phase, tr_sub, ev, cfg, seed, hs,
                                               selected, validation_path, quick)
                elif model in ("C", "D"):
                    from final import model_cd as M
                    from final.shared_graph_epochs import SharedGraphEpochSelection, fit_parameters
                    trs = tr_sub or F.train_targets(held)
                    # Optimized rules differ by horizon: train only that output.
                    # The existing Full/Nearest/Wind multi-output path is unchanged.
                    graph_options = {"horizons": hs} if cfg["method"] == "optimized" else {}
                    graph_context = {**context, **unit, "phase": phase}
                    def checkpoint_event(path, metadata):
                        progress(last_completed_epoch=metadata["epoch"], last_checkpoint=str(path.relative_to(C.RESULTS)))
                        if drive is not None:
                            drive.on_checkpoint(path, metadata)
                    graph_persistence = dict(checkpoint_dir=C.RESULTS / "graph_training",
                                             resume=resume,
                                             on_checkpoint=checkpoint_event)
                    shared = None
                    tuned_now = False
                    if phase == "val":
                        manifest = D.internal_validation_manifest(held, tr_sub)
                        graph_mode = "wind" if "_windgraph" in setting else "distance"
                        model_config = dict(kind=model, graph=graph_mode, hid=M.HID, sigma_km=M.SIGMA_KM,
                                            neighbor_dropout=M.NB_DROP, window=C.WINDOW, horizons=list(hs))
                        shared = SharedGraphEpochSelection(cache, manifest, model_config, seed, hs, quick, resume)
                        if selected is None:
                            selected = shared.load() or shared.import_existing(hs)
                    if phase == "val" and selected is None:
                        # Reuse exactly the same spatial split as B; no outer targets or future years.
                        ex = manifest["excluded"]
                        progress(stage="internal_validation_inputs")
                        tt = M.build_samples(store, manifest["train_keys"], lambda k: ex, ("train",), cfg["drop"], **graph_options)
                        vv = M.build_samples(store, manifest["validation_keys"], lambda k: ex, ("validation",), cfg["drop"], gcols=tt.get("gcols"), **graph_options)
                        tune = M.Runner(model, "wind" if "_windgraph" in setting else "distance", **graph_options)
                        progress(stage="internal_validation_fit", epoch=None, batch=None, last_completed_epoch=None, last_checkpoint=None)
                        tune.fit(tt, vv, seed, **fit_parameters(quick),
                                 checkpoint_context={**graph_context, "stage": "internal_validation"},
                                 **graph_persistence)
                        tuned_now = True
                        selected = {"epochs": tune.epochs, "internal_validation": manifest,
                                    "note": "single-horizon stopping criterion" if graph_options else "joint multi-horizon stopping criterion"}
                        atomic_json(validation_path, selected)
                        del tune, tt, vv
                        gc.collect()
                    elif selected is None:
                        raise ValueError(f"No matching validated C/D epoch count: {validation_path}")
                    if shared is not None:
                        # Keep each outer target's record independent for final/refit resume.
                        # Pre-existing target-specific choices are never overwritten by a shared choice.
                        atomic_json(validation_path, selected)
                        if (tuned_now or shared.load() is not None
                                or shared.legacy_fit_matches(selected, unit, cache.context)):
                            shared.save(selected, dict(kind="current-per-target-validation", unit=unit))
                        if shared.published and drive is not None:
                            drive.backup("shared-graph-epoch-selection")
                    if release_internal_cache:
                        from final.optimized_cache import release_internal_features
                        progress(stage="internal_cache_release")
                        release_internal_features(store, manifest, held, validation_path, drive)
                    progress(stage="outer_training_inputs")
                    tr = M.build_samples(store, trs, lambda k: held, D.PHASE[phase][0], cfg["drop"], **graph_options)
                    es = M.build_samples(store, held, lambda k: D.eval_exclusion(k, scenario),
                                         (D.PHASE[phase][1],), cfg["drop"], gcols=tr.get("gcols"), **graph_options)
                    fitted = M.Runner(model, "wind" if "_windgraph" in setting else "distance", **graph_options)
                    progress(stage="outer_training_fit", epoch=None, batch=None, last_completed_epoch=None, last_checkpoint=None)
                    fitted.fit(tr, None, seed, **dict(fit_parameters(quick), epochs=int(selected["epochs"])),
                               checkpoint_context={**graph_context, "stage": "outer_refit"},
                               **graph_persistence)
                    progress(stage="outer_prediction")
                    p = M.to_frame(es, fitted.predict(es), "C_gcngru" if model == "C" else "D_dcrnn")
                    details = {"validated": selected, "actual_epochs": fitted.epochs,
                               "torch_device": context["torch_device"]}
                    artifact = getattr(fitted, "checkpoint_path", None)
                    if artifact is not None:
                        details["training_checkpoint"] = str(artifact.relative_to(C.RESULTS))
                        details["training_identity"] = fitted.checkpoint_identity
                else:
                    raise ValueError(model)
                p = p[p.h.isin(hs)].merge(cond, on=["station_key", "time_kst"], how="left", validate="many_to_one")
                # Category-compressed assembly must not make fresh vs resumed Parquet
                # outputs disagree on the station key's string dtype.
                p["station_key"] = p.station_key.astype("string")
                p = p.assign(setting=setting, scheme=scheme, phase=phase, scenario=scenario, seed=seed,
                             protocol_version=C.PIPELINE_VERSION)
                details["seconds"] = round(time.perf_counter() - started, 3)
                if model in ("C", "D"):
                    progress(stage="save_completed_unit")
                cache.save({**unit, "phase": phase}, p, details)
                if drive is not None:
                    drive.backup("completed-experiment-unit")
                preds.append(p)
                print(f"completed {model}/{setting} round {r + 1}/{len(rounds)} h={hs} seed={seed} {phase}: {details['seconds']:.1f}s")
                del ev, cond
                if model in ("C", "D"):
                    del fitted, tr, es
                gc.collect()
    out = pd.concat(preds, ignore_index=True)
    # A focus call publishes only its checksummed unit, never a misleading all-h aggregate.
    # Calling without focus later loads all completed units and writes the full table.
    if focus_horizon is None:
        atomic_parquet(out_path(model, setting, scheme, phase, scenario, quick=quick, targets=targets), out)
    if drive is not None:
        drive.backup("completed-experiment-run")
    return out


def run(model, setting, scheme="loso", phase="val", scenario="loso", seeds=(11,), quick=False,
        targets=None, resume=True, a_extended=False, focus_horizon=None, release_internal_cache=False):
    if model not in ("C", "D"):
        return _run(model, setting, scheme, phase, scenario, seeds, quick, targets, resume, a_extended, focus_horizon=focus_horizon, release_internal_cache=release_internal_cache)
    from final.failure_report import failure_scope
    context = dict(model=model, setting=setting, scheme=scheme, phase=phase, scenario=scenario,
                   seeds=list(seeds), quick=quick, targets=targets, stage="startup")
    with failure_scope(context):
        return _run(model, setting, scheme, phase, scenario, seeds, quick, targets, resume, a_extended, focus_horizon=focus_horizon, release_internal_cache=release_internal_cache)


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
    ap.add_argument("--scheme", default="loso", choices=["loso", "fold", "common"])
    ap.add_argument("--phase", default="val", choices=["val", "final"])
    ap.add_argument("--scenario", default="loso")
    ap.add_argument("--seeds", nargs="+", type=int, default=[11])
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--quick", action="store_true", help="one LOSO round, 15 training sites, capped iterations")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--a-extended", action="store_true", help="also run optional kriging / SARIMA+IDW")
    a = ap.parse_args()
    if a.phase == "final":
        print("2024 re-evaluation: freeze all settings on internal 2023 validation before running final.")
    from final.drive_backup import DriveBackupError
    try:
        out = run(a.model, a.setting, a.scheme, a.phase, a.scenario, tuple(a.seeds), a.quick,
                  targets=a.targets, resume=not a.no_resume, a_extended=a.a_extended)
    except (LowDiskSpace, DriveBackupError) as error:
        print(f"STOPPED: {error}")
        raise SystemExit(3)
    from final.evaluate import score
    print(score(out).round(3).to_string(index=False))
