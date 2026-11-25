"""Run composition-aware materials regression and SHAP analysis."""
from pathlib import Path
from threadpoolctl import threadpool_limits
from src.trainer import run

if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(Path(__file__).resolve().parent)
