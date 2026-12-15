"""Plot WHAM free energies and relative permeability from one CG sweep."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def log_relative_permeability(energy_kbt):
    # At constant diffusivity, P/P_flat = 1 / mean(exp(G/kBT)).
    if not np.isfinite(energy_kbt).all():
        return np.nan
    return (np.log(len(energy_kbt)) - logsumexp(energy_kbt)) / np.log(10)


def plot_sweep(folder):
    summary = pd.read_csv(folder / "summary.csv").set_index("case", verify_integrity=True)
    if summary.empty or "core_transfer_energy" not in summary:
        raise ValueError("This sweep has no reconstructed CG free-energy profiles.")

    profiles = pd.read_csv(folder / "profiles.csv", usecols=["case", "depth", "free_energy_kBT"]).round({"depth": 8})
    settings = json.loads((folder / "settings.json").read_text())
    summary = summary.sort_values(["snapshot_step", "solute_size", "tail_attraction"])
    summary["quality_passed"] = summary["quality_passed"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])

    # Keep every expected depth bin. A missing membrane bin leaves the permeability score blank.
    bin_edges = np.asarray(settings["histogram_edges"], dtype=float)
    bin_widths = np.diff(bin_edges)
    if not bin_widths.size or not np.isfinite(bin_widths).all() or bin_widths.min() <= 0 or not np.allclose(bin_widths, bin_widths[0]):
        raise ValueError("Expected increasing, equally spaced depth bins.")

    depth_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    free_energy_by_case = profiles.pivot(index="depth", columns="case", values="free_energy_kBT")
    free_energy_by_case = free_energy_by_case.reindex(index=depth_centers.round(8), columns=summary.index)
    membrane_energy = free_energy_by_case.loc[np.abs(depth_centers) <= settings["analysis_half_width"]]
    if membrane_energy.empty:
        raise ValueError("No depth bins inside the analysis region.")
    summary["log10_relative_permeability"] = membrane_energy.apply(log_relative_permeability)

    energy_titles = {"core_transfer_energy": "Core transfer free energy", "minimum_free_energy": "Minimum membrane free energy",
                     "maximum_uphill_cost": "Maximum uphill cost from bulk"}
    plot_titles = {"log10_relative_permeability": "Relative permeability (constant diffusivity)"}
    for name, title in energy_titles.items():
        summary[name + "_kBT"] = summary[name] / summary["thermal_energy"]
        plot_titles[name + "_kBT"] = title

    output = folder / "plots" / "property_trends"
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "cg_property_summary.csv")
    probe_sizes = sorted(summary["solute_size"].unique())
    attractions = sorted(summary["tail_attraction"].unique())
    snapshots = summary.groupby("snapshot_step")

    # One free-energy figure per snapshot. Each panel holds probe size fixed.
    for snapshot_step, snapshot in snapshots:
        fig, axes = plt.subplots(1, len(probe_sizes), figsize=(4 * len(probe_sizes), 3.5), sharey=True, squeeze=False, constrained_layout=True)
        for ax, size in zip(axes[0], probe_sizes):
            for case_name, row in snapshot[snapshot["solute_size"] == size].iterrows():
                energy = free_energy_by_case[case_name]
                if np.isfinite(energy).any():
                    strength = row["tail_attraction"]
                    ax.plot(energy.index, energy, "-" if row["quality_passed"] else "--",
                            color=f"C{attractions.index(strength)}", label=f"{strength:g}")
            if ax.lines:
                ax.legend(title="Tail attraction", frameon=False, fontsize=8)
            ax.axhline(0, color="0.75", lw=0.8, zorder=0)
            ax.set(title=f"Probe size {size:g}", xlabel=r"Depth from midplane ($\sigma_{\rm lipid}$)")
        axes[0, 0].set_ylabel(r"Free energy relative to bulk ($k_BT$)")
        fig.suptitle(f"WHAM profiles at step {snapshot_step:,}  (dashed = flagged)")
        fig.savefig(output / f"free_energy_profiles_{snapshot_step}.png", dpi=300)
        plt.close(fig)

    # One figure per property. Each panel holds the snapshot fixed.
    for column, title in plot_titles.items():
        fig, axes = plt.subplots(1, len(snapshots), figsize=(4 * len(snapshots), 3.5), sharey=True, squeeze=False, constrained_layout=True)
        for ax, (snapshot_step, snapshot) in zip(axes[0], snapshots):
            for index, size in enumerate(probe_sizes):
                size_results = snapshot[snapshot["solute_size"] == size].set_index("tail_attraction").reindex(attractions)
                values, passed = size_results[column], size_results["quality_passed"].eq(True)
                color = f"C{index}"
                ax.plot(attractions, values.where(passed), color=color, label=f"{size:g}")
                ax.scatter(attractions, values, edgecolors=color, facecolors=np.where(passed, color, "white"), s=25, zorder=3)
            ax.axhline(0, color="0.75", lw=0.8, zorder=0)
            ax.set(title=f"Snapshot {snapshot_step:,}", xlabel=r"Tail attraction ($\epsilon_{\rm lipid}$)", xticks=attractions)
        axes[0, 0].set_ylabel(r"$\log_{10}(P/P_{\rm flat})$" if column == "log10_relative_permeability" else r"Free energy ($k_BT$)")
        axes[0, -1].legend(title="Probe size", frameon=False, fontsize=8)
        fig.suptitle(f"{title}  (filled = passed, open = flagged)")
        fig.savefig(output / f"{column}.png", dpi=300)
        plt.close(fig)

    scored = summary["log10_relative_permeability"].notna()
    print(f"{scored.sum()}/{len(summary)} permeability scores available, {(scored & summary['quality_passed']).sum()} passed sampling.")
    print(f"Saved plots and summary to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed CG sweep folder")
    plot_sweep(parser.parse_args().folder)
