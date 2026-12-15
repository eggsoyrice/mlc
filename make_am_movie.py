"""Create a label-free atomistic movie using the PerMM movie engine."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")

import pandas as pd
from matplotlib.animation import FFMpegWriter


def format_three_panels(fig):
    if len(fig.axes) != 3:
        raise ValueError(f"Expected three panels, found {len(fig.axes)}")

    membrane_axis, molecule_axis, energy_axis = fig.axes

    for text in fig.texts:
        text.set_visible(False)

    # Remove labels and legends while preserving the water background.
    for axis in fig.axes:
        axis.set(title="", xlabel="", ylabel="")

        for text in axis.texts:
            text.set_visible(False)

        if axis.get_legend() is not None:
            axis.get_legend().remove()

        if axis.name == "3d":
            axis.set_axis_off()
        else:
            axis.set(xticks=[], yticks=[])
            axis.grid(False)
            for spine in axis.spines.values():
                spine.set_visible(False)

    membrane_axis.set_position([0.015, 0.035, 0.455, 0.93])
    molecule_axis.set_position([0.505, 0.515, 0.48, 0.46])
    energy_axis.set_position([0.505, 0.045, 0.48, 0.39])


def make_movie(team_folder, molecule, output_path, fps, frames_per_window):
    team_folder = team_folder.resolve()

    if not (team_folder / "permm_movie_flexible.py").is_file():
        raise FileNotFoundError("Cannot find permm_movie_flexible.py")

    sys.path.insert(0, str(team_folder))
    import permm_movie_flexible as movie

    free_energy_profile = pd.read_csv(team_folder / "saved_run" / "pmf.csv")
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    original_grab_frame = FFMpegWriter.grab_frame
    layout_formatted = False

    # Apply the label-free layout when the first movie frame is generated.
    def grab_clean_frame(writer, **kwargs):
        nonlocal layout_formatted
        if not layout_formatted:
            format_three_panels(writer.fig)
            layout_formatted = True
        return original_grab_frame(writer, **kwargs)

    with patch.object(FFMpegWriter, "grab_frame", grab_clean_frame):
        movie.make_molecule_movie(name=molecule, study_pmf=free_energy_profile,
                                  output=str(output_path), fps=fps, frames_per_window=frames_per_window,
                                  root=str(team_folder / "permm_movie_runs"))

    print(f"Saved {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("team_folder", type=Path, help="Path to all_atom_model/PerMM_team_results")
    parser.add_argument("--molecule", default="Ibuprofen")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--frames-per-window", type=int, default=8)
    args = parser.parse_args()

    output_path = args.output or Path(f"{args.molecule}_title.mp4")

    if args.fps < 1 or args.frames_per_window < 1:
        parser.error("--fps and --frames-per-window must be positive")

    if output_path.suffix.lower() != ".mp4":
        parser.error("Use an .mp4 output filename")

    make_movie(args.team_folder, args.molecule, output_path, args.fps, args.frames_per_window)
