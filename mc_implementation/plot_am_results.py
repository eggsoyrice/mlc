#!/usr/bin/env python3
"""Plot saved atomistic membrane permeation results."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROFILE_FILES = ["profiles.csv", "pmf.csv"]

METRICS = {
    "core_transfer_energy": "Mean core transfer free energy",
    "minimum_free_energy": "Minimum membrane free energy",
    "maximum_uphill_cost": "Largest uphill cost from bulk"
}


# Load and organize the simulation results.
class Results:
    def __init__(self, folder, profiles, summary, diagnostics, settings):
        self.folder = folder
        self.profiles = profiles
        self.summary = summary
        self.diagnostics = diagnostics
        self.settings = settings

    def metadata(self, case):
        data = {}
        for table in [self.profiles, self.diagnostics, self.summary]:
            if "case" in table:
                rows = table[table["case"] == case]
                if not rows.empty:
                    for key, value in rows.iloc[0].items():
                        if not pd.isna(value):
                            data[key] = value
        return data


def safe_name(name):
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._")
    suffix = hashlib.sha256(str(name).encode()).hexdigest()[:7]
    return f"{clean[:100] or 'case'}_{suffix}"


def quality_passed(metadata):
    value = metadata.get("quality_passed")

    if value is None or pd.isna(value):
        return False
    if isinstance(value, str):
        return value.lower().strip() in ["true", "1", "yes"]

    return bool(value)


def read_table(path):
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def find_folders(paths):
    folders = set()

    for path in paths:
        path = Path(path).expanduser().resolve()

        if path.is_file() and path.name in PROFILE_FILES:
            folders.add(path.parent)
        elif path.is_dir():
            for filename in PROFILE_FILES:
                for file in path.rglob(filename):
                    if "plots" not in file.relative_to(path).parts:
                        folders.add(file.parent)
        else:
            print(f"Not found: {path}", file=sys.stderr)

    return sorted(folders)


# Use the same column names for both atomistic models.
def normalize_columns(table):
    table = table.copy()
    if table.empty:
        return table

    column_names = {
        "ligand": "solute", "z": "depth", "PMF": "free_energy",
        "min_overlap": "minimum_overlap", "min_effective_samples": "minimum_effective_samples",
        "water_delta": "bulk_difference", "symmetry_RMSE": "symmetry_error",
        "quality": "quality_notes"
    }

    for old, new in column_names.items():
        if old in table and new not in table:
            table.rename(columns={old: new}, inplace=True)

    if "model" in table:
        models = table["model"].dropna().astype(str).str.lower()

        if models.str.startswith("cg").any():
            raise ValueError("This script only supports atomistic results.")

        if not models.empty and models.isin(["rigid", "flexible"]).all():
            if "sampling_model" not in table:
                table.rename(columns={"model": "sampling_model"}, inplace=True)
            table["model"] = "atomistic_implicit_membrane"

    if "sampling_model" not in table:
        table["sampling_model"] = "unspecified"
    if "solute" not in table and "case" in table:
        table["solute"] = table["case"].astype(str)
    if "case" not in table and "solute" in table:
        table["case"] = table["solute"].astype(str) + "_" + table["sampling_model"].astype(str)

    if "quality_passed" not in table and "quality_notes" in table:
        table["quality_passed"] = table["quality_notes"].fillna("").str.lower().isin(
            ["screening checks passed", "preliminary checks passed"])

    return table


def calculate_metrics(profiles, summary, settings):
    rows = []
    membrane_width = float(settings.get("analysis_half_width", 25.0))
    core_width = float(settings.get("core_half_width", 2.0))

    for case, group in profiles.groupby("case", sort=False):
        row = {"case": case, "solute": group["solute"].iloc[0],
               "sampling_model": group["sampling_model"].iloc[0]}

        if not summary.empty and "case" in summary:
            existing = summary[summary["case"] == case]
            if not existing.empty:
                row.update(existing.iloc[0].to_dict())

        core_energy = group.loc[abs(group["depth"]) <= core_width, "free_energy"]
        membrane_energy = group.loc[abs(group["depth"]) <= membrane_width, "free_energy"]

        metrics = {
            "core_transfer_energy": core_energy.mean() if len(core_energy) and core_energy.notna().all() else np.nan,
            "minimum_free_energy": membrane_energy.min() if len(membrane_energy) and membrane_energy.notna().all() else np.nan,
            "maximum_uphill_cost": max(0, membrane_energy.max()) if len(membrane_energy) and membrane_energy.notna().all() else np.nan
        }

        derived = False
        for name, value in metrics.items():
            if name not in row:
                row[name] = value
                derived = True

        row["metric_source"] = (f"derived missing metrics: |z|<={core_width:g} A core, "
                                f"|z|<={membrane_width:g} A path") if derived else "exported summary"
        rows.append(row)

    return pd.DataFrame(rows)


def load_results(folder):
    profile_file = None

    for filename in PROFILE_FILES:
        if (folder / filename).exists():
            profile_file = folder / filename
            break

    if profile_file is None:
        raise ValueError("No profile file found.")

    settings_file = folder / "settings.json"
    settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}

    if "profile_format" not in settings:
        settings["profile_format"] = "team_permm" if profile_file.name == "pmf.csv" else "standalone_am"

    profiles = normalize_columns(read_table(profile_file))

    if profiles.empty or not {"case", "depth", "free_energy"}.issubset(profiles):
        raise ValueError("Missing case, depth, or free energy.")

    for column in ["depth", "free_energy", "ci_low", "ci_high"]:
        if column in profiles:
            profiles[column] = pd.to_numeric(profiles[column], errors="coerce")

    if profiles.duplicated(["case", "depth"]).any():
        raise ValueError("Duplicate depth values for the same case.")

    summary_file = folder / "summary.csv"
    diagnostics_file = folder / "diagnostics.csv"

    if not summary_file.exists():
        summary_file = folder / "permeability.csv"
    if not diagnostics_file.exists():
        diagnostics_file = folder / "pmf_diagnostics.csv"

    summary = normalize_columns(read_table(summary_file))
    diagnostics = normalize_columns(read_table(diagnostics_file))
    summary = calculate_metrics(profiles, summary, settings)

    return Results(folder, profiles, summary, diagnostics, settings)


# RT in kcal/mol.
def thermal_energy(results, metadata):
    if "thermal_energy" in metadata:
        energy = float(metadata["thermal_energy"])
    elif "thermal_energy" in results.settings:
        energy = float(results.settings["thermal_energy"])
    else:
        temperature = results.settings.get("temperature_kelvin", results.settings.get("temperature", 298.0))
        energy = 0.001987204 * float(temperature)

    if energy <= 0:
        raise ValueError("Thermal energy must be positive.")

    return energy


def energy_scale(results, metadata, thermal_units):
    return thermal_energy(results, metadata) if thermal_units else 1.0


def molecule_label(metadata):
    molecule = metadata.get("solute", metadata.get("case", "Molecule"))
    model = metadata.get("sampling_model", "unspecified")
    return f"{molecule} ({model})"


def energy_label(thermal_units):
    return "Free energy / RT" if thermal_units else "Free energy (kcal/mol)"


def format_pmf(axis, thermal_units):
    axis.axhline(0, color="gray", linewidth=0.8)
    axis.set(xlabel="Heavy-atom center depth (Å)", ylabel=energy_label(thermal_units))
    axis.grid(alpha=0.15)


def add_pmf(axis, group, metadata, results, label, thermal_units, color=None):
    group = group.sort_values("depth")
    scale = energy_scale(results, metadata, thermal_units)

    depth = group["depth"].to_numpy(float)
    energy = group["free_energy"].to_numpy(float) / scale
    passed = quality_passed(metadata)

    line_style = "-" if passed else "--"
    label = label if passed else label + " *"

    line, = axis.plot(depth, energy, line_style, color=color, linewidth=1.7, label=label)

    if "ci_low" in group and "ci_high" in group:
        lower = group["ci_low"].to_numpy(float) / scale
        upper = group["ci_high"].to_numpy(float) / scale
        valid = np.isfinite(lower) & np.isfinite(upper)

        if valid.any():
            axis.fill_between(depth, lower, upper, where=valid, color=line.get_color(), alpha=0.18)

    return line


class FigureWriter:
    def __init__(self, formats, dpi):
        self.formats = formats
        self.dpi = dpi
        self.paths = []

    def save(self, fig, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()

        for extension in self.formats:
            path = f"{destination}.{extension}"
            fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
            self.paths.append(path)

        plt.close(fig)


# Individual PMF plots.
def plot_individual_pmfs(results, writer, thermal_units):
    for case, group in results.profiles.groupby("case", sort=False):
        metadata = results.metadata(case)
        fig, ax = plt.subplots(figsize=(7.5, 5))

        add_pmf(ax, group, metadata, results, "WHAM PMF", thermal_units)
        format_pmf(ax, thermal_units)
        ax.set_title(molecule_label(metadata))
        ax.legend(fontsize=9)

        notes = metadata.get("quality_notes", "Quality metadata unavailable")
        has_interval = ("ci_low" in group and "ci_high" in group
                        and group["ci_low"].notna().any() and group["ci_high"].notna().any())

        interval_note = "Shading: approximate 95% block-bootstrap interval."
        if not has_interval:
            interval_note = "Confidence interval not available."

        fig.text(0.02, -0.015, f"Sampling: {notes}\n{interval_note}", fontsize=8, color="0.3")
        writer.save(fig, results.folder / "plots" / "cases" / safe_name(case) / "pmf")


# Compare PMFs for different molecules.
def plot_all_molecules(results, writer, thermal_units):
    profiles = results.profiles
    destination = results.folder / "plots" / "comparisons"
    quality_note = "* Sampling checks failed or unavailable."

    for model, table in profiles.groupby("sampling_model", sort=False):
        fig, ax = plt.subplots(figsize=(10, 6))

        for case, group in table.groupby("case", sort=False):
            metadata = results.metadata(case)
            add_pmf(ax, group, metadata, results, str(metadata["solute"]), thermal_units)

        format_pmf(ax, thermal_units)
        ax.set_title(f"Membrane insertion profiles: {model}")
        ax.legend(fontsize=8, ncol=2)
        fig.text(0.02, -0.015, quality_note, fontsize=8)
        writer.save(fig, destination / safe_name(f"all_molecules_{model}"))

    molecules = list(profiles["solute"].dropna().unique())

    for start in range(0, len(molecules), 9):
        selected_molecules = molecules[start:start + 9]
        columns = min(3, len(selected_molecules))
        rows = int(np.ceil(len(selected_molecules) / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.8 * rows), squeeze=False)

        for ax, molecule in zip(axes.flat, selected_molecules):
            selected = profiles[profiles["solute"] == molecule]

            for case, group in selected.groupby("case", sort=False):
                metadata = results.metadata(case)
                add_pmf(ax, group, metadata, results, str(metadata["sampling_model"]), thermal_units)

            format_pmf(ax, thermal_units)
            ax.set_title(str(molecule))
            ax.legend(fontsize=8)

        for ax in axes.flat[len(selected_molecules):]:
            ax.set_visible(False)

        fig.text(0.02, -0.015, quality_note, fontsize=8)
        writer.save(fig, destination / f"molecule_panels_{start // 9 + 1}")

    # Difference between flexible and rigid PMFs.
    for molecule, table in profiles.groupby("solute", sort=False):
        if not {"flexible", "rigid"}.issubset(table["sampling_model"]):
            continue

        flexible = table.loc[table["sampling_model"] == "flexible", ["depth", "free_energy"]]
        rigid = table.loc[table["sampling_model"] == "rigid", ["depth", "free_energy"]]

        combined = flexible.merge(rigid, on="depth", how="outer",
                                  suffixes=("_flexible", "_rigid")).sort_values("depth")

        metadata = results.metadata(table["case"].iloc[0])
        scale = energy_scale(results, metadata, thermal_units)
        difference = (combined["free_energy_flexible"] - combined["free_energy_rigid"]) / scale

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(combined["depth"], difference, color="tab:purple")
        format_pmf(ax, thermal_units)

        units = " / RT" if thermal_units else " (kcal/mol)"
        ax.set(ylabel="Flexible − rigid transfer free energy" + units, title=str(molecule))

        fig.text(0.02, -0.015, "Difference of independently bulk-referenced PMFs; no difference CI inferred.", fontsize=8)
        writer.save(fig, destination / safe_name(f"flexible_minus_rigid_{molecule}"))


# Compare core energy, minimum energy, and uphill energy cost.
def plot_metric_comparison(results, writer, thermal_units):
    table = results.summary
    metrics = [name for name in METRICS if name in table]

    if table.empty or not metrics:
        return

    molecules = list(table["solute"].dropna().unique())
    models = list(table["sampling_model"].dropna().unique())
    width = 0.8 / len(models)
    x = np.arange(len(molecules))

    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(9, len(molecules)), 3.4 * len(metrics)), squeeze=False)

    for ax, metric in zip(axes.flat, metrics):
        for model_index, model in enumerate(models):
            positions, values, passed = [], [], []
            lower_errors, upper_errors = [], []

            for molecule_index, molecule in enumerate(molecules):
                selected = table[(table["solute"] == molecule) & (table["sampling_model"] == model)]
                if selected.empty:
                    continue

                row = selected.iloc[0]
                metadata = results.metadata(row["case"])
                scale = energy_scale(results, metadata, thermal_units)
                value = float(row[metric]) / scale

                position = molecule_index + (model_index - (len(models) - 1) / 2) * width
                positions.append(position)
                values.append(value)
                passed.append(quality_passed(metadata))

                lower = pd.to_numeric(row.get(metric + "_ci_low", np.nan), errors="coerce") / scale
                upper = pd.to_numeric(row.get(metric + "_ci_high", np.nan), errors="coerce") / scale
                lower_errors.append(value - lower)
                upper_errors.append(upper - value)

            bars = ax.bar(positions, values, width=width, label=model, alpha=0.85)

            for bar, valid in zip(bars, passed):
                if not valid:
                    bar.set(hatch="///", edgecolor="darkorange", linewidth=1.7)

            lower_errors = np.array(lower_errors)
            upper_errors = np.array(upper_errors)
            valid = np.isfinite(lower_errors) & np.isfinite(upper_errors) & (lower_errors >= 0) & (upper_errors >= 0)

            if valid.any():
                ax.errorbar(np.array(positions)[valid], np.array(values)[valid],
                            yerr=[lower_errors[valid], upper_errors[valid]], fmt="none", ecolor="black", capsize=3)

        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(x, molecules, rotation=35, ha="right")
        ax.set(ylabel=energy_label(thermal_units), title=METRICS[metric])
        ax.legend(fontsize=8)

    fig.text(0.02, -0.015, "Hatched orange outlines: sampling checks failed or unavailable.", fontsize=8)
    writer.save(fig, results.folder / "plots" / "comparisons" / "free_energy_metrics")


# Check sampling quality.
def plot_diagnostics(results, writer):
    table = results.diagnostics

    if table.empty or "case" not in table:
        return

    fields = ["minimum_overlap", "minimum_effective_samples", "bulk_difference",
              "symmetry_error", "split_core_RMSE"]

    fields = [field for field in fields if field in table]
    if not fields:
        return

    fig, axes = plt.subplots(len(fields), 1, figsize=(max(9, len(table) * 0.6), 2.8 * len(fields)), squeeze=False)

    x = np.arange(len(table))
    labels, colors = [], []

    for case in table["case"]:
        metadata = results.metadata(case)
        labels.append(molecule_label(metadata))
        colors.append("tab:blue" if quality_passed(metadata) else "darkorange")

    for ax, field in zip(axes.flat, fields):
        values = pd.to_numeric(table[field], errors="coerce").to_numpy(float)
        energy_field = field in ["bulk_difference", "symmetry_error", "split_core_RMSE"]

        if energy_field:
            thermal_values = np.array([thermal_energy(results, results.metadata(case)) for case in table["case"]])
            values = values / thermal_values

        ax.bar(x, values, color=colors)

        if field == "minimum_overlap":
            threshold = 0.1
        elif field == "minimum_effective_samples":
            threshold = results.settings.get("effective_sample_target", 30)
        else:
            threshold = 1.0

        # PerMM uses 1 kcal/mol, while standalone MC uses 1 RT.
        if energy_field and results.settings.get("profile_format") == "team_permm":
            thresholds = 1.0 / thermal_values
            ax.plot(x, thresholds, "k--", linewidth=0.9)

            if field == "bulk_difference":
                ax.plot(x, -thresholds, "k--", linewidth=0.9)
        else:
            ax.axhline(threshold, color="black", linestyle="--", linewidth=0.9)

            if field == "bulk_difference":
                ax.axhline(-threshold, color="black", linestyle="--", linewidth=0.9)

        ax.set_ylabel(field.replace("_", " ") + (" / RT" if energy_field else ""))
        ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.15)

    fig.suptitle("Sampling diagnostics — orange bars need review", y=1.01)
    writer.save(fig, results.folder / "plots" / "diagnostics")


def load_samples(results, case):
    manifest_file = results.folder / "window_manifest.json"
    if not manifest_file.exists():
        return []

    manifest = json.loads(manifest_file.read_text())
    samples = []

    for entry in manifest:
        if entry.get("case") != case:
            continue

        sample_file = results.folder / entry.get("npz_file", "window_samples.npz")
        if not sample_file.exists():
            continue

        sample = entry.copy()

        with np.load(sample_file, allow_pickle=False) as archive:
            for field in ["depths", "physical_energies", "bias_energies", "lateral_x", "lateral_y"]:
                key = f"{entry['prefix']}_{field}"
                if key in archive:
                    sample[field] = archive[key].copy()

        if "depths" in sample:
            samples.append(sample)

    return samples


# Umbrella sampling histograms, overlap, and MC traces.
def plot_sampling(results, writer):
    overlap_rows, acceptance_rows = [], []

    for case in results.profiles["case"].dropna().unique():
        samples = load_samples(results, case)
        if not samples:
            continue

        centers = sorted(set(sample["window_center"] for sample in samples))
        edges = np.array(results.settings.get("histogram_edges", np.arange(-45, 45.01, 0.5)))
        destination = results.folder / "plots" / "cases" / safe_name(case)
        label = molecule_label(results.metadata(case))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        histograms = []

        for center in centers:
            depths = np.concatenate([sample["depths"] for sample in samples if sample["window_center"] == center])
            counts = np.histogram(depths, bins=edges)[0].astype(float)

            if counts.sum() == 0:
                raise ValueError(f"No histogram samples for {case}, center {center}")

            probability = counts / counts.sum()
            histograms.append(probability)
            axes[0].stairs(probability / np.diff(edges), edges, linewidth=0.8, alpha=0.6)

        # Shared probability between adjacent umbrella windows.
        histograms = np.array(histograms)
        overlap = np.minimum(histograms[:-1], histograms[1:]).sum(axis=1)

        axes[1].plot(centers[:-1], overlap, "o-", markersize=3)
        axes[1].axhline(0.1, color="gray", linestyle="--")
        axes[0].set(xlabel="Depth (Å)", ylabel="Biased probability density")
        axes[1].set(xlabel="Window center (Å)", ylabel="Neighbor overlap")
        fig.suptitle(label, y=1.03)
        writer.save(fig, destination / "window_overlap")

        for center, value in zip(centers[:-1], overlap):
            overlap_rows.append({"case": case, "window_center": center, "neighbor_overlap": value})

        # MC trajectories from the central umbrella window.
        central_window = min(centers, key=abs)
        save_interval = int(results.settings.get("save_every_steps", 1))
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

        for sample in samples:
            if sample["window_center"] != central_window:
                continue

            stride = max(1, len(sample["depths"]) // 5000)
            steps = np.arange(len(sample["depths"]))[::stride] * save_interval
            replica = int(sample["replica"]) + 1

            axes[0].plot(steps, sample["depths"][::stride], linewidth=0.8, alpha=0.7, label=f"replica {replica}")

            if "physical_energies" in sample:
                axes[1].plot(steps, sample["physical_energies"][::stride], linewidth=0.8, alpha=0.7)

        axes[0].set_ylabel("Depth (Å)")
        axes[1].set(xlabel="Production MC move index", ylabel="Physical energy (kcal/mol)")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{label}: center {central_window:g} Å", y=1.02)
        writer.save(fig, destination / "central_window_trace")

        # Acceptance rate for each type of MC move.
        moves = sorted(set(move for sample in samples for move in sample.get("acceptance_by_move", {})))
        fig, ax = plt.subplots(figsize=(8, 4))
        has_data = False

        for move in moves:
            rates = []

            for center in centers:
                values = []

                for sample in samples:
                    if sample["window_center"] == center:
                        value = sample.get("acceptance_by_move", {}).get(move)
                        if value is not None and np.isfinite(value):
                            values.append(float(value))

                rate = np.mean(values) if values else np.nan
                rates.append(rate)

                acceptance_rows.append({"case": case, "window_center": center,
                                        "move": move, "mean_acceptance": rate})

            if np.isfinite(rates).any():
                ax.plot(centers, rates, "o-", markersize=3, label=move)
                has_data = True

        if has_data:
            ax.set(xlabel="Window center (Å)", ylabel="Acceptance fraction", ylim=(0, 1.05), title=label)
            ax.legend(fontsize=8)
            writer.save(fig, destination / "acceptance_by_move")
        else:
            plt.close(fig)

    if overlap_rows:
        pd.DataFrame(overlap_rows).to_csv(results.folder / "plots" / "window_overlap.csv", index=False)

    if acceptance_rows:
        pd.DataFrame(acceptance_rows).to_csv(results.folder / "plots" / "acceptance_by_move.csv", index=False)


# Compare runs with the same nominal physical conditions.
def compare_runs(all_results, writer, thermal_units, destination):
    groups = {}

    for results in all_results:
        settings = results.settings

        for case, table in results.profiles.groupby("case", sort=False):
            metadata = results.metadata(case)
            molecule = str(metadata.get("solute", case))

            smiles = settings.get("selected_smiles", settings.get("smiles", {}))
            identity = smiles.get(molecule, molecule)
            thickness = settings.get("membrane_core_thickness", settings.get("dmembr", 30.0))
            hydration = settings.get("hydration", settings.get("umbrella", {}).get("hydration", "unknown"))

            key = (identity, metadata.get("sampling_model", "unspecified"),
                   thermal_energy(results, metadata), float(thickness), str(hydration))

            if key not in groups:
                groups[key] = []

            groups[key].append((results, table, metadata))

    for key, entries in groups.items():
        if len(set(entry[0].folder for entry in entries)) < 2:
            continue

        fig, ax = plt.subplots(figsize=(9, 5))

        for results, table, metadata in entries:
            settings = results.settings
            steps = settings.get("production_steps", "?")
            replicas = settings.get("replica_count", settings.get("replicas", "?"))
            surface_points = settings.get("surface_point_count", settings.get("umbrella", {}).get("n_asa_points", "?"))

            label = f"{results.folder.name}: moves={steps}, replicas={replicas}, ASA points={surface_points}"
            add_pmf(ax, table, metadata, results, label, thermal_units)

        format_pmf(ax, thermal_units)
        ax.set_title(molecule_label(entries[0][2]))
        ax.legend(fontsize=7)

        fig.text(0.02, -0.015, "* Sampling checks failed/unavailable. Initial conformers may differ between runs.", fontsize=8)
        writer.save(fig, destination / safe_name("_".join(map(str, key))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", default=["atomistic_results"])
    parser.add_argument("--formats", nargs="+", choices=["png", "pdf", "svg"], default=["png", "pdf"])
    parser.add_argument("--dpi", type=int, default=250)
    parser.add_argument("--energy-units", choices=["kcal", "thermal"], default="kcal")
    parser.add_argument("--skip-sampling", action="store_true")
    parser.add_argument("--no-run-comparison", action="store_true")
    args = parser.parse_args(argv)

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11})

    folders = find_folders(args.paths)
    writer = FigureWriter(args.formats, args.dpi)
    thermal_units = args.energy_units == "thermal"
    all_results, errors = [], []

    if not folders:
        parser.error("No result folders found.")

    for folder in folders:
        print(f"Plotting: {folder}", flush=True)

        try:
            results = load_results(folder)

            plot_individual_pmfs(results, writer, thermal_units)
            plot_all_molecules(results, writer, thermal_units)
            plot_metric_comparison(results, writer, thermal_units)
            plot_diagnostics(results, writer)

            if not args.skip_sampling:
                plot_sampling(results, writer)

            quality_rows = []

            for case in results.profiles["case"].unique():
                metadata = results.metadata(case)
                quality_rows.append({"case": case, "quality_passed": quality_passed(metadata),
                                     "quality_notes": metadata.get("quality_notes", "unknown")})

            plot_folder = folder / "plots"
            pd.DataFrame(quality_rows).to_csv(plot_folder / "quality_report.csv", index=False)
            results.summary.to_csv(plot_folder / "metrics_for_plotting.csv", index=False)

            figures = [path for path in writer.paths if str(plot_folder) in path]
            report = {"source_folder": str(folder), "figures": figures}
            (plot_folder / "plot_manifest.json").write_text(json.dumps(report, indent=2))

            all_results.append(results)

        except (ValueError, KeyError, OSError, json.JSONDecodeError) as error:
            errors.append((folder, str(error)))
            print(f"ERROR: {error}", file=sys.stderr)

    if len(all_results) > 1 and not args.no_run_comparison:
        parents = set(results.folder.parent for results in all_results)
        destination = (next(iter(parents)) if len(parents) == 1 else Path.cwd()) / "am_run_comparison_plots"

        compare_runs(all_results, writer, thermal_units, destination)
        print(f"Run comparisons: {destination.resolve()}")

    print(f"Created {len(writer.paths)} figure files in {len(all_results)} result folders.")

    if errors:
        print(f"{len(errors)} folder(s) need attention.", file=sys.stderr)

    return 0 if all_results and not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
