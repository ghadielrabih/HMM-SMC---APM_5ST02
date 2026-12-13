"""Command-line options and exports shared by the experiment entry points."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--out", type=Path, default=HERE / "outputs",
                        help="Output root (default: outputs beside these scripts).")
    result.add_argument("--quick", action="store_true", help="Reduced settings for a functional check.")
    result.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of an existing experiment."
    )
    return result


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot encode {type(value).__name__}")


class Output:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def json(self, value, name):
        target = self.directory / f"{name}.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(value, default=json_value, ensure_ascii=False,
                                        indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, target)

    def table(self, value, name, index=True):
        if isinstance(value, pd.Series):
            value = value.to_frame()
        target = self.directory / f"{name}.csv"
        temporary = target.with_suffix(".csv.tmp")
        value.to_csv(temporary, index=index, encoding="utf-8")
        os.replace(temporary, target)

    def arrays(self, name, **arrays):
        target = self.directory / f"{name}.npz"
        temporary = target.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, target)

    def figure(self, figure, name):
        import matplotlib.pyplot as plt
        figure.savefig(self.directory / f"{name}.pdf", bbox_inches="tight")
        figure.savefig(self.directory / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(figure)


def begin_stage(args, name, settings, backend=None):
    output = Output(args.out / name)
    metadata = output.directory / "run.json"
    if metadata.exists() and not args.overwrite:
        raise FileExistsError(f"{metadata} exists. Choose a new --out directory or use --overwrite.")
    versions = {}
    for package in [
        "numpy",
        "pandas",
        "matplotlib",
        "contourpy",
        "particles",
        "joblib",
        "scipy",
        "numba",
        "cupy-cuda12x"
    ]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    record = {"experiment": name, "status": "running", "quick_test": args.quick,
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(), "platform": platform.platform(),
              "cpu": platform.processor(), "logical_cpu_count": os.cpu_count(),
              "packages": versions, "settings": settings, "backend": backend,
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in HERE.glob("*.py")}}
    output.json(record, "run")
    if args.quick:
        print("QUICK TEST: reduced settings for functional checks.", flush=True)
    return output, record


def complete_stage(output, record):
    record["status"] = "complete"
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    output.json(record, "run")
    print(f"Saved: {output.directory.resolve()}", flush=True)


def set_plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6"})
