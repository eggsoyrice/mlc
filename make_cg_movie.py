"""Create a three-panel movie from a completed CG simulation sweep."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter

HEAD_COLOR = "#39829A"
TAIL_COLOR = "#D4AA72"
PROBE_COLOR = "#CE4938"
PROFILE_COLOR = "#293F50"


def load_membrane(trajectory_path, snapshot_step):
    with trajectory_path.open() as file:
        while file.readline().strip() == "ITEM: TIMESTEP":
            step = int(file.readline())
            file.readline()
            bead_count = int(file.readline())
            file.readline()

            bounds = np.array([file.readline().split() for _ in range(3)], dtype=float)
            columns = file.readline().split()[2:]

            if step != snapshot_step:
                for _ in range(bead_count):
                    file.readline()
                continue

            atoms = np.loadtxt([file.readline() for _ in range(bead_count)], ndmin=2)
            bead_types = atoms[:, columns.index("type")].astype(int)
            positions = atoms[:, [columns.index(axis) for axis in ("x", "y", "z")]]

            box_lower = bounds[:, 0]
            box_lengths = bounds[:, 1] - box_lower
            positions = (positions - box_lower) % box_lengths

            # Center the membrane using the periodic mean of tail bead positions.
            tail_depths = positions[bead_types == 2, 2]
            angles = 2 * np.pi * tail_depths / box_lengths[2]
            mean_angle = np.angle(np.exp(1j * angles).mean())
            membrane_center = (mean_angle / (2 * np.pi) % 1) * box_lengths[2]

            positions[:, 2] -= membrane_center
            positions[:, 2] -= box_lengths[2] * np.round(positions[:, 2] / box_lengths[2])

            return positions, bead_types, box_lower, box_lengths

    raise ValueError(f"Snapshot {snapshot_step} not found in {trajectory_path}")


def load_probe_frames(folder, case_name, box_lower, box_lengths, frames_per_window):
    manifest = json.loads((folder / "window_manifest.json").read_text())
    chains = [entry for entry in manifest if entry["case"] == case_name]

    if not chains:
        raise ValueError(f"No saved chains found for {case_name}")

    replica = min(entry["replica"] for entry in chains)
    chains = sorted([entry for entry in chains if entry["replica"] == replica],
                    key=lambda entry: entry["window_center"])

    frames = []

    with np.load(folder / chains[0]["npz_file"], allow_pickle=False) as archive:
        for chain in chains:
            prefix = chain["prefix"]
            x = archive[f"{prefix}_lateral_x"]
            y = archive[f"{prefix}_lateral_y"]
            z = archive[f"{prefix}_depths"]

            # Select consecutive samples from the middle of each umbrella window.
            count = min(frames_per_window, len(z))
            start = (len(z) - count) // 2
            selected = slice(start, start + count)

            x = (x[selected] - box_lower[0]) % box_lengths[0]
            y = (y[selected] - box_lower[1]) % box_lengths[1]
            frames.extend(np.column_stack([x, y, z[selected]]))

    if not frames:
        raise ValueError(f"No probe coordinates found for {case_name}")

    return np.asarray(frames)


def make_movie(folder, trajectory, size, attraction, step, fps, frames_per_window):
    case_name = f"size_{size:g}_attraction_{attraction:g}_frame_{step}"

    profiles = pd.read_csv(folder / "profiles.csv")
    profile = profiles[profiles["case"] == case_name].sort_values("depth")

    if profile.empty or not np.isfinite(profile["free_energy_kBT"]).any():
        raise ValueError(f"No usable free-energy profile for {case_name}")

    positions, bead_types, box_lower, box_lengths = load_membrane(trajectory, step)
    frames = load_probe_frames(folder, case_name, box_lower, box_lengths, frames_per_window)

    fig = plt.figure(figsize=(12, 7), facecolor="white")
    membrane_axis = fig.add_axes([0.015, 0.035, 0.455, 0.93])
    zoom_axis = fig.add_axes([0.505, 0.515, 0.48, 0.46])
    energy_axis = fig.add_axes([0.505, 0.045, 0.48, 0.39])

    for axis in (membrane_axis, zoom_axis, energy_axis):
        axis.set_axis_off()

    # Left panel: full membrane and moving probe.
    for bead_type, color in [(2, TAIL_COLOR), (1, HEAD_COLOR)]:
        beads = positions[bead_types == bead_type]
        membrane_axis.scatter(beads[:, 0], beads[:, 2], s=8, color=color, alpha=0.40, edgecolors="none")

    depth_limit = max(10, np.max(np.abs(frames[:, 2])) + 0.5)
    membrane_axis.set(xlim=(0, box_lengths[0]), ylim=(-depth_limit, depth_limit))
    membrane_axis.axhline(0, color="#A5ADB0", linewidth=0.7, linestyle=":")
    moving_probe, = membrane_axis.plot([], [], "o", color=PROBE_COLOR, markersize=10, zorder=5)

    # Upper-right panel: local environment around the probe.
    radius = 3.0
    zoom_axis.set(xlim=(-radius, radius), ylim=(-radius, radius), aspect="equal")
    nearby_beads = zoom_axis.scatter([], [], s=48, edgecolors="none")
    zoom_axis.plot(0, 0, "o", color=PROBE_COLOR, markersize=11, zorder=5)
    bead_colors = np.where(bead_types == 1, HEAD_COLOR, TAIL_COLOR)

    # Lower-right panel: free-energy profile and current probe depth.
    energy_axis.plot(profile["depth"], profile["free_energy_kBT"], color=PROFILE_COLOR, linewidth=2.5)
    energy_axis.axhline(0, color="#A5ADB0", linewidth=0.8)
    depth_marker = energy_axis.axvline(frames[0, 2], color=PROBE_COLOR, linewidth=2)

    output_path = folder / f"{case_name}_title.mp4"
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])

    try:
        with writer.saving(fig, str(output_path), dpi=120):
            for probe_position in frames:
                x, _, z = probe_position
                moving_probe.set_data([x], [z])
                depth_marker.set_xdata([z, z])

                # Find nearby beads using periodic boundary conditions.
                displacement = positions - probe_position
                displacement -= box_lengths * np.round(displacement / box_lengths)
                nearby = np.sum(displacement**2, axis=1) <= radius**2

                nearby_beads.set_offsets(displacement[nearby][:, [0, 2]])
                nearby_beads.set_facecolors(bead_colors[nearby])
                writer.grab_frame()
    finally:
        plt.close(fig)

    print(f"Saved {output_path.resolve()} ({len(frames) / fps:.1f} seconds)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed CG sweep folder")
    parser.add_argument("trajectory", type=Path, help="Original bilayer.lammpstrj")
    parser.add_argument("--size", type=float, default=0.7)
    parser.add_argument("--attraction", type=float, default=1.0)
    parser.add_argument("--step", type=int, default=100000)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--frames-per-window", type=int, default=8)
    args = parser.parse_args()

    if args.fps < 1 or args.frames_per_window < 1:
        parser.error("--fps and --frames-per-window must be positive")

    make_movie(args.folder, args.trajectory, args.size, args.attraction,
               args.step, args.fps, args.frames_per_window)
