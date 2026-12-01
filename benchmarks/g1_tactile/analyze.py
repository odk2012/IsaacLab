"""Summarize measured forces by physical case, then plot time histories. Requires NumPy."""
import argparse
import csv
from pathlib import Path
import numpy as np

CASES = ("center", "edge", "two_cell_gap", "four_cell_corner")
CELLS = ([50], [50, 56], [50, 56], [50, 51, 56, 57])

def analyze(root, case):
    with np.load(root / case / "sensor-data.npz", allow_pickle=False) as a:
        valid = a["valid"].astype(bool)
        t = a["time_s"][valid]
        left = a["force_w_N"][valid, 0, :, 2].astype(np.float64)
        applied = a["net_applied_N"][valid]
        centers = a["cell_centers_ankle_m"]
    assert centers.shape == (left.shape[1], 3) and np.isfinite(left).all()
    hold = (t > 3.25) & (t <= 3.75)
    assert hold.any() and np.all(np.diff(t) > 0) and np.allclose(applied[hold], 5., atol=1e-4)
    error = left[hold].sum(axis=1) - 5.
    return t, left, applied, centers, hold, error

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--other", type=Path, help="Optional second method in the same four-case file format and grid")
    parser.add_argument("--out", type=Path, default=Path("comparison-output"))
    parser.add_argument("--plot", action="store_true", help="Also write PNG (requires matplotlib)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True, constrained_layout=True)
    roots = [("pad102", args.ours)] + ([("other", args.other)] if args.other else [])
    with (args.out / "hold-metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "case", "samples", "mean_total_Fz_N", "bias_vs_5N_N", "rmse_vs_5N_N"])
        for j, case in enumerate(CASES):
            reference_grid = None
            for method, root in roots:
                t, left, applied, centers, hold, error = analyze(root, case)
                if reference_grid is None:
                    reference_grid = centers
                elif centers.shape != reference_grid.shape or not np.allclose(centers, reference_grid, atol=1e-6, rtol=0):
                    raise ValueError("Different grids: compare matched physical regions before overlaying cells.")
                assert left.shape[1] == 102
                writer.writerow([method, case, int(hold.sum()), 5. + error.mean(), error.mean(), np.sqrt(np.mean(error**2))])
                if args.plot:
                    style = "-" if method == "pad102" else "--"
                    axes[0,j].plot(t, left.sum(1), style, label=method, lw=1.6)
                    if method == "pad102":
                        axes[0,j].plot(t, applied, "k:", label="Net applied", lw=1.2)
                    for cell in CELLS[j]:
                        axes[1,j].plot(t, left[:,cell], style, label=f"{method} · {cell}", lw=1.4)
            if args.plot:
                axes[0,j].set_title(case.replace("_", " "))
                axes[1,j].set_xlabel("Time (s)")
                for ax in axes[:,j]:
                    ax.legend(fontsize=8)
                    ax.grid(alpha=.18)
    if args.plot:
        axes[0,0].set_ylabel("Total vertical force (N)")
        axes[1,0].set_ylabel("Cell vertical force (N)")
        fig.savefig(args.out / "probe-profiles.png", dpi=180)
        plt.close(fig)

if __name__ == "__main__":
    main()
