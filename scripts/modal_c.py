"""Model C (GCN-GRU) LOSO on Modal. Inputs/results live on the Modal volume `tsa-c`, not Drive.

    modal run scripts/modal_c.py::prepare                     # once: cohort .. checks on CPU
    modal run scripts/modal_c.py::train --setting nearest_k8 --targets KR:111151   # timing check
    modal run --detach scripts/modal_c.py::train --setting nearest_k8 --chunks 8   # all 120 targets
    modal run --detach scripts/modal_c.py::common               # 12-site common model, 5 settings in parallel
    modal volume get tsa-c results_common12/predictions ./results/modal_c_common12   # fetch predictions
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
GPU = os.environ.get("TSA_MODAL_GPU", "L40S,L4").split(",")   # L40S (~$1.95/h) first, L4 if busy
HOURS = float(os.environ.get("TSA_MODAL_HOURS", "2.2"))   # hard per-container limit; budget cap is $30 total
ENV = {"TSA_WORK": "/vol/work", "TSA_RESULTS": "/vol/results", "TSA_HORIZONS": "0,3,6,12",
       "PYTHONPATH": "/repo", "PYTHONUTF8": "1"}

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy", "pandas", "pyarrow", "scipy", "torch>=2.1", "tabulate", "lightgbm",
                      "statsmodels", "scikit-learn")
         .env(ENV)
         .add_local_dir(REPO / "final", "/repo/final", ignore=["__pycache__", "*.pyc"])
         .add_local_dir(REPO / "scripts", "/repo/scripts", ignore=["__pycache__"])
         .add_local_dir(REPO / "datasets", "/repo/datasets", ignore=["__pycache__"])
         .add_local_dir(REPO / "cohorts", "/repo/cohorts")
         .add_local_dir(REPO / "service", "/repo/service", ignore=["__pycache__", "store"]))
vol = modal.Volume.from_name("tsa-c", create_if_missing=True)
app = modal.App("tsa-model-c", image=image)


@app.function(cpu=8, memory=65536, timeout=4 * 3600, volumes={"/vol": vol})
def prepare():
    os.chdir("/repo")
    for module, extra in [("cohort", []), ("s01_data", []), ("s04_terrain", []), ("s03_met", []),
                          ("features", ["--pairs"]), ("checks", [])]:
        t = time.time()
        subprocess.run([sys.executable, "-u", "-X", "utf8", "-m", "final." + module, *extra], check=True)
        print(f"== {module} done in {time.time() - t:.0f}s", flush=True)
        vol.commit()


def _run(model, setting, targets, phases, scheme, a_extended=False):
    os.chdir("/repo")
    if scheme == "common":   # separate namespace: never mix with the earlier LOSO checkpoints
        os.environ["TSA_RESULTS"] = "/vol/results_common12"
    from final.experiments import run
    from final.evaluate import score
    took = {}
    for phase in phases:
        t = time.time()
        out = run(model, setting, scheme=scheme, phase=phase, scenario="loso", seeds=(11,), targets=targets,
                  a_extended=a_extended)
        vol.commit()
        took[phase] = round(time.time() - t)
        print(f"== {model} {setting} {phase} done in {took[phase]}s", flush=True)
        print(score(out).round(3).to_string(index=False), flush=True)
    return {"model": model, "setting": setting, "seconds": took}


@app.function(gpu=GPU, cpu=4, memory=49152, timeout=int(HOURS * 3600), volumes={"/vol": vol})
def run_c(setting, targets=None, phases=("val",), scheme="loso"):
    import torch
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader",
                      "-l", "60"])   # one GPU-usage line per minute in the log
    return _run("C", setting, targets, phases, scheme)


@app.function(gpu=GPU, cpu=4, memory=49152, timeout=int(float(os.environ.get("TSA_MODAL_OPT_HOURS", "3")) * 3600),
              volumes={"/vol": vol})
def run_c_opt(setting, h, targets, model="C"):
    """One Optimized horizon (single-output fit, frozen s08 rules): val then final. Resumes from epoch checkpoints."""
    import torch
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    os.chdir("/repo")
    os.environ["TSA_RESULTS"] = "/vol/results_common12"
    from final.experiments import run
    took = {}
    for phase in ("val", "final"):
        t = time.time()
        run(model, setting, scheme="common", phase=phase, scenario="loso", seeds=(11,), targets=targets, focus_horizon=h)
        vol.commit()
        took[phase] = round(time.time() - t)
        print(f"== {model} {setting} h={h} {phase} done in {took[phase]}s", flush=True)
    return {"model": model, "setting": setting, "h": h, "seconds": took}


@app.local_entrypoint()
def d_opt(units: str = "optimized_k64:6,optimized_k32:12"):
    """D Optimized, one container per setting:horizon (val then final); resumes from epoch checkpoints."""
    sys.path.insert(0, str(REPO))
    from final.common_protocol import DEFAULT_TARGETS
    args = [(u.split(":")[0], int(u.split(":")[1]), list(DEFAULT_TARGETS), "D") for u in units.split(",")]
    for r in run_c_opt.starmap(args, return_exceptions=True):
        print(r, flush=True)


@app.local_entrypoint()
def common_c_opt(settings: str = "optimized_k64,optimized_k32"):
    """C Optimized: one GPU container per (K, horizon), then a reuse-only pass writes each setting's 4-horizon file."""
    sys.path.insert(0, str(REPO))
    from final.common_protocol import DEFAULT_TARGETS
    targets, names = list(DEFAULT_TARGETS), settings.split(",")
    for r in run_c_opt.starmap([(s, h, targets) for s in names for h in (0, 3, 6, 12)], return_exceptions=True):
        print(r, flush=True)
    for r in run_c.starmap([(s, targets, ("val", "final"), "common") for s in names], return_exceptions=True):
        print("aggregate", r, flush=True)


@app.function(cpu=8, memory=32768, timeout=int(float(os.environ.get("TSA_MODAL_CPU_HOURS", "2")) * 3600), volumes={"/vol": vol})   # ~$0.64/h each
def run_cpu(model, setting, targets, phases=("val", "final"), scheme="common", a_extended=False):
    """A (no training) and B (LightGBM) need no GPU."""
    return _run(model, setting, targets, phases, scheme, a_extended)


@app.function(cpu=4, memory=32768, timeout=3600, volumes={"/vol": vol})
def a_donors(settings, targets):
    """Union of neighbour stations that the selected settings use for the twelve targets (SARIMA fit list)."""
    os.chdir("/repo")
    from final import data as D
    from final import features as F
    from final.experiments import parse, store_for
    keys = F.panel()[0]
    used = set()
    for setting in settings:
        store = store_for(parse(setting))
        for k in targets:
            S = store.selection(k, D.eval_exclusion(k, "loso"))
            used |= {keys[i] for i in set(S[S >= 0].ravel().tolist())}
    vol.commit()
    return sorted(used)


@app.function(cpu=2, memory=8192, timeout=3 * 3600, volumes={"/vol": vol})
def sarima_chunk(stations, phase):
    os.chdir("/repo")
    from final import model_a as A
    t = time.time()
    A.sarima_forecasts(stations, phase=phase)
    vol.commit()
    return len(stations), phase, round(time.time() - t)


@app.local_entrypoint()
def a_extended(settings: str = "nearest_k64,wind_k64,nearest_k32,wind_k32", per: int = 4):
    """A's optional kriging (h=0) and SARIMA+IDW (h>0) on the twelve-site common protocol.
    Run with MODAL_PROFILE=<workspace>; prepares inputs on that workspace's volume if missing."""
    sys.path.insert(0, str(REPO))
    from final.common_protocol import DEFAULT_TARGETS
    targets, names = list(DEFAULT_TARGETS), settings.split(",")
    if not (_has(vol, "work") and any(e.path.endswith("panel.npz") for e in vol.listdir("work"))):
        print("preparing inputs on this workspace", flush=True)
        prepare.remote()
    donors = a_donors.remote(names, targets)
    print(f"SARIMA donors: {len(donors)} stations x 2 phases", flush=True)
    jobs = [(donors[i:i + per], ph) for ph in ("val", "final") for i in range(0, len(donors), per)]
    for r in sarima_chunk.starmap(jobs, return_exceptions=True):
        print("sarima", r, flush=True)
    for r in run_cpu.starmap([("A", s, targets, ("val", "final"), "common", True) for s in names],
                             return_exceptions=True):
        print(r, flush=True)


def _has(volume, path):
    try:
        return bool(list(volume.listdir(path)))
    except Exception:
        return False


@app.local_entrypoint()
def common_ab(settings: str = "full,nearest_k64,wind_k64,nearest_k32,wind_k32"):
    """A and B on the same twelve-site common protocol as C; one CPU container per (model, setting)."""
    sys.path.insert(0, str(REPO))
    from final.common_protocol import DEFAULT_TARGETS
    jobs = [(m, s, list(DEFAULT_TARGETS)) for m in ("A", "B") for s in settings.split(",")]
    for r in run_cpu.starmap(jobs, return_exceptions=True):
        print(r, flush=True)


@app.local_entrypoint()
def common(settings: str = "full,nearest_k64,wind_k64,nearest_k32,wind_k32"):
    """Model C, twelve training-held-out sites, one model per setting: val then final, settings in parallel."""
    sys.path.insert(0, str(REPO))
    from final.common_protocol import DEFAULT_TARGETS
    jobs = [(s, list(DEFAULT_TARGETS), ("val", "final"), "common") for s in settings.split(",")]
    for r in run_c.starmap(jobs, return_exceptions=True):
        print(r, flush=True)


@app.local_entrypoint()
def train(setting: str = "nearest_k8", targets: str = "", chunks: int = 1, phase: str = "val"):
    if targets:
        print(run_c.remote(setting, targets.split(","), (phase,)))
        return
    import csv
    with open(REPO / "cohorts/pre2024-station-cohort-v1/evaluation_targets_kr.csv", encoding="utf-8-sig") as f:
        keys = [row["station_key"] for row in csv.DictReader(f)]
    parts = [keys[i::chunks] for i in range(chunks)]
    # ponytail: chunks share the volume's feature caches; prepare() must have built them first.
    for r in run_c.starmap([(setting, p, (phase,)) for p in parts]):
        print(r)


@app.function(cpu=8, memory=32768, timeout=3600, volumes={"/vol": vol}, retries=3)
def map_step(step, part="0/1", start="2024-12-18", end="2024-12-31", km=10.0):
    """One service.build step on the volume store /vol/service_store (model, grid, fields --part, merge, stations)."""
    os.chdir("/repo")
    env = {**os.environ, "TSA_SERVICE_STORE": "/vol/service_store"}
    t = time.time()
    subprocess.run([sys.executable, "-m", "service.build", step, "--workers", "7", "--km", str(km),
                    "--start", start, "--end", end, "--part", part], check=True, env=env)
    vol.commit()
    return {"step": step, "part": part, "seconds": round(time.time() - t)}


@app.local_entrypoint()
def map_store(start: str = "2024-12-18", end: str = "2024-12-31", km: float = 10.0, parts: int = 12):
    """Grid fields in short parallel parts (a preempted part reruns alone), then merge + stations.
    Needs model.pkl and grid.parquet on the volume (map_step model / grid). Then:
    modal volume get tsa-c service_store service/store"""
    args = [("fields", f"{i}/{parts}", start, end, km) for i in range(parts)]
    for r in map_step.starmap(args):
        print(r, flush=True)
    for step in ("merge", "stations"):
        print(map_step.remote(step, "0/1", start, end, km), flush=True)
