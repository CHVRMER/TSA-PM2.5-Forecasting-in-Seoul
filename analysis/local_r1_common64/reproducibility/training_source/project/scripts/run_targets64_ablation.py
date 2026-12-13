"""Run from the repository or from any working directory."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from final.ablation import main

if __name__=='__main__':
    raise SystemExit(main())
