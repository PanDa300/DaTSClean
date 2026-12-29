"""Figure 6 layout for measured results only. No manuscript values are read."""

import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

from check_fig56 import (COLUMNS, FIG6_DECIMALS, METHODS, PREDICTION_KEYS,
                         audit, check_numbers, read_csv)

LABELS = {
    "MAE": "Average MAE",
    "MAPE_pct": "Average MAPE (%)",
    "MSE_x100": "Average MSE (×100)",
    "RMSE": "Average RMSE",
}
BLUE = "#0052cc"
GREY = "#b0bec5"


def calibrated_table(run, control, main, floor):
    """Verify six calibrated baselines against the same observations as the main run."""
    observed = read_csv(run / "predictions.csv.gz").set_index(PREDICTION_KEYS)
    other = read_csv(control / "predictions.csv.gz").set_index(PREDICTION_KEYS)
    if not other.index.equals(observed.index) or not other.actual.equals(observed.actual):
        raise ValueError("The control and main experiment use different observations")
    errors = other[METHODS[1:]].sub(other.actual, axis=0).abs()
    squared = errors ** 2
    groups = ["seed", "rate_pct"]
    mse = squared.groupby(level=groups).mean()
    calculated = pd.DataFrame({
        "MAE": errors.mean(),
        "MAPE_pct": 100 * errors.div(other.actual.abs().clip(lower=floor), axis=0).mean(),
        "MSE_x100": 100 * mse.mean(),
        "RMSE": np.sqrt(mse).mean(),
    })
    calculated.loc["DaTSClean"] = main.loc["DaTSClean", COLUMNS]
    means = read_csv(control / "comparison.csv").set_index("method")
    check_numbers(means, calculated, COLUMNS)
    return means


def format_values(key, values):
    """Preserve the paper's decimal places unless the data require more precision."""
    digits = FIG6_DECIMALS[key]
    if max(values) >= 1e5:
        return [f"{v:.3e}" for v in values]
    while digits < 8 and len({round(float(v), digits) for v in values}) < len(set(values)):
        digits += 1
    return [f"{v:.{digits}f}" for v in values]


def build_figure(means, note):
    table = means.loc[METHODS, COLUMNS]
    if table.shape != (7, 4) or not np.isfinite(table.to_numpy()).all() or (table < 0).any().any():
        raise ValueError("Expected four finite nonnegative errors for each of the seven methods")
    fig = Figure(figsize=(13.6, 8.6), dpi=110, facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.075, right=.985, bottom=.153, top=.973, wspace=.195, hspace=.44)
    for ax, key in zip(axes.flat, COLUMNS):
        values = table[key].to_numpy(dtype=float)
        positions = np.arange(len(values))
        bars = ax.bar(positions, values, width=.79, color=[BLUE] + [GREY] * 6,
                      edgecolor="#172126", linewidth=1.05, zorder=3)
        ax.set_xlim(-.65, len(values) - .35)
        ax.set_ylim(0, (values.max() or 1.) * 1.19)
        ax.set_xticks(positions, METHODS, rotation=20, ha="right", rotation_mode="anchor")
        ax.set_ylabel(LABELS[key], fontsize=14, fontweight="bold", labelpad=8)
        ax.set_xlabel("Algorithm", fontsize=13, fontweight="bold", labelpad=5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        if values.max() >= 1e5:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}" if v else "0"))
        ax.tick_params(axis="x", length=0, pad=8, labelsize=11.5)
        ax.tick_params(axis="y", length=0, pad=6, labelsize=11)
        ax.grid(axis="y", color="#cfd6db", linestyle=(0, (3, 3)), linewidth=.7, zorder=0)
        for side, spine in ax.spines.items():
            spine.set_color("#aab4bb" if side in ("bottom", "left") else "#e0e4e7")
            spine.set_linewidth(.75)
        labels = format_values(key, values)
        size = min(12., 85 / max(map(len, labels)))
        ax.bar_label(bars, labels=labels, padding=4, fontsize=size, fontweight="bold")
    fig.text(.53, .028, note, fontsize=11.5, ha="center", va="center", color="#42515e")
    return fig


def export_figure6(run, data_dir, *, control=None, destination=None):
    """Render a four-panel figure from a checked experiment or its matched control."""
    run = Path(run)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    source, means, zero_count, _, _ = audit(run, Path(data_dir))
    mode = "Adaptive DaTSClean and six fixed baselines"
    if config.get("strategy", "mse") == "mse":
        mode = "MSE-based selection"
    if control is not None:
        control = Path(control)
        means = calibrated_table(run, control, means, config["mape_floor"])
        mode = "Same forecast calibration for all methods"
    folder = Path(destination) if destination else (control or run) / "figure6"
    folder.mkdir(parents=True, exist_ok=True)
    dataset = Path(source).stem
    n = len(config["seeds"])
    note = (f"{dataset}   /   {mode}   /   0–70% injected errors   /   "
            f"{n} random seed{'s' if n != 1 else ''}")
    if zero_count:
        note += f"   /   {zero_count} zero targets, MAPE floor {config['mape_floor']:g}"
    style = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
             "text.color": "#141a20", "axes.labelcolor": "#141a20",
             "pdf.fonttype": 42, "svg.fonttype": "none", "text.parse_math": False}
    with mpl.rc_context(style):
        fig = build_figure(means, note)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(folder / f"Figure6.{ext}", dpi=300, facecolor="white")
        fig.clear()
    means.loc[METHODS, COLUMNS].to_csv(folder / "Figure6.csv", index_label="method")
    print(f"Figure 6: {folder.resolve()}")
    return folder

