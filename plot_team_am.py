import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize(data):
    molecules = data.drop_duplicates(["ligand", "model"]).copy()
    molecules["passed"] = (
        molecules.ready & molecules.WHAM_converged
        & molecules.min_overlap.ge(0.10)
        & molecules.min_effective_samples.ge(30)
        & molecules.split_core_RMSE.le(0.5)
    )
    return molecules


def plot_profiles(data, molecules, output):
    for family, rows in data.groupby("family"):
        fig, ax = plt.subplots(figsize=(8, 5))
        for (name, model), profile in rows.groupby(["ligand", "model"]):
            profile = profile.sort_values("z")
            passed = molecules.loc[(name, model), "passed"]
            label = name if passed else f"{name} *"
            ax.plot(profile.z, profile.PMF, "-" if passed else "--", label=label)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set(xlabel="Depth from midplane (Å)", ylabel="PMF (kcal/mol)",
               title=f"{family}   (* below sampling criteria)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / f"pmf_{family}.png", dpi=220)
        plt.close(fig)


def plot_permeability(molecules, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (column, label) in zip(axes, [
        ("cLogP", "Calculated octanol/water log P"),
        ("TPSA", "Polar surface area (Å²)"),
        ("PyPermm_logP_BLM", "PyPermm predicted log₁₀ P"),
    ]):
        for passed, group in molecules.groupby("passed"):
            ax.scatter(group[column], group.logP_BLM, s=22,
                       color="tab:blue" if passed else "silver",
                       label="Passed" if passed else "Below criteria")
        ax.set_xlabel(label)
        if column == "PyPermm_logP_BLM":
            values = molecules[[column, "logP_BLM"]].to_numpy()
            limits = [np.nanmin(values), np.nanmax(values)]
            ax.plot(limits, limits, "k:", linewidth=1)
    axes[0].set_ylabel("MC predicted log₁₀ P (P in cm/s)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / "permeability.png", dpi=220)
    plt.close(fig)


def main(folder):
    data = pd.read_csv(folder / "PerMM_team_results.csv")
    output = folder / "am_plots"
    output.mkdir(exist_ok=True)
    molecules = summarize(data).drop(columns=[
        "z", "PMF", "PyPermm_energy_interp", "matched_PyPermm_energy_interp"
    ])
    molecules.to_csv(output / "molecule_summary.csv", index=False)
    plot_profiles(data, molecules.set_index(["ligand", "model"]), output)
    plot_permeability(molecules, output)
    print(f"{molecules.passed.sum()}/{len(molecules)} passed. Figures in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
