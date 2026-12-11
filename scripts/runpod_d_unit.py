"""One D Optimized unit (K, h): val then final, shared work/results (same as the Modal C Optimized runs)."""
import sys, time
sys.path.insert(0, "/workspace/TSA")
from final.experiments import run
from final.common_protocol import DEFAULT_TARGETS
k, h = int(sys.argv[1]), int(sys.argv[2])
for phase in ("val", "final"):
    t = time.time()
    run("D", f"optimized_k{k}", scheme="common", phase=phase, scenario="loso", seeds=(11,),
        targets=list(DEFAULT_TARGETS), focus_horizon=h)
    print(f"== D optimized_k{k} h={h} {phase} done in {time.time() - t:.0f}s", flush=True)
