"""Standalone schedule overlay. Never edits the running project's source files."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ablation48_controller import main

if __name__ == '__main__':
    raise SystemExit(main())
