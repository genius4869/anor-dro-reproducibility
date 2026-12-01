from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/"src"/"robustness"))
from runner import main
if __name__ == "__main__":
    main(ROOT,"reliability")
