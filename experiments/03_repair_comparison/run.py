"""Run this experiment without changing frozen inputs or published results."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.conflicts.workflow import main
if __name__ == "__main__":
    main(Path(__file__).resolve().parent)
