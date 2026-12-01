"""Independent entry point; all inputs resolve relative to this package."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from main_experiments.runner import main
if __name__=='__main__': main('sensitivity',Path(__file__).resolve().parent)
