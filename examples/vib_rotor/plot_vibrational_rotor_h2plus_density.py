"""Animate saved H2+ density planes and their alignment and field traces."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import animation, pyplot as plt
from matplotlib.colors import Normalize, PowerNorm


def _increasing_axis(values, name, minimum_size):
    axis = np.asarray(values)
    if (
        axis.ndim != 1
        or len(axis) < minimum_size
        or axis.dtype.kind not in "iuf"
        or not np.all(np.isfinite(axis))
        or np.any(axis[1:] <= axis[:-1])
    ):
        raise ValueError(f"{name} must be a finite, strictly increasing 1D array.")
    return axis.astype(float, copy=False)


def _finite_array(values, name, shape):
    array = np.asarray(values)
    if (
        array.shape != shape
        or array.dtype.kind not in "iuf"
        or not np.all(np.isfinite(array))
    ):
        raise ValueError(f"{name} must be a finite real array of shape {shape}.")
    return array


def _pixel_edges(centers):
    half_steps = np.diff(centers) / 2
    return np.r_[
        centers[0] - half_steps[0],
        centers[:-1] + half_steps,
        centers[-1] + half_steps[-1],
    ]


def render_density_movie(input_path, output_path, *, fps=15):
    """Render an NPZ frame archive to MOV, MP4, or GIF at a fixed playback rate."""
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1:
        raise ValueError("fps must be a positive integer.")
    output_path = Path(output_path)
    extension = output_path.suffix.lower()
    writer_settings = {}
    if extension == ".gif":
        writer = animation.PillowWriter(fps=fps)
    elif extension in (".mov", ".mp4"):
        if not animation.writers.is_available("ffmpeg"):
            try:
                from imageio_ffmpeg import get_ffmpeg_exe

                writer_settings["animation.ffmpeg_path"] = get_ffmpeg_exe()
            except (ImportError, RuntimeError) as error:
                raise ValueError(
                    "MOV and MP4 output require FFmpeg on PATH or imageio-ffmpeg. "
                    "Use .gif for Pillow output."
                ) from error
        writer = animation.FFMpegWriter(
            fps=fps,
            codec="h264",
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
    else:
        raise ValueError("Output path must end in .mov, .mp4, or .gif.")

    with np.load(input_path, allow_pickle=False) as frames:
        times = _increasing_axis(frames["times_fs"], "times_fs", 1)
        field_times = _increasing_axis(frames["field_times_fs"], "field_times_fs", 2)
        pulse_end = float(_finite_array(frames["pulse_end_fs"], "pulse_end_fs", ()))
        response_label = ""
        if "response_frequency_au" in frames:
            omega = float(
                _finite_array(frames["response_frequency_au"], "response_frequency_au", ())
            )
            response = "static" if omega == 0 else "dynamic"
            response_label = f"  ·  {response} polarizability"
        field = _finite_array(frames["electric_field"], "electric_field", field_times.shape)
        alignment = _finite_array(
            frames["expectation_cos_theta_squared"],
            "expectation_cos_theta_squared",
            field_times.shape,
        )
        x = _increasing_axis(frames["x"], "x", 2)
        z = _increasing_axis(frames["z"], "z", 2)
        proton_x = _increasing_axis(frames["proton_x"], "proton_x", 2)
        proton_z = _increasing_axis(frames["proton_z"], "proton_z", 2)
        electron = _finite_array(
            frames["electronic_density"], "electronic_density", (len(times), len(z), len(x))
        )
        proton = _finite_array(
            frames["proton_density"], "proton_density", (len(times), len(proton_z), len(proton_x))
        )
    if np.min(electron) < 0 or np.min(proton) < 0:
        raise ValueError("Densities must be nonnegative.")

    # Fixed figure coordinates keep the panels and their tick marks stationary
    # as the timestamp and pulse status in the title change.
    fig = plt.figure(figsize=(10, 6.6), layout="none")
    electron_axis = fig.add_axes([0.075, 0.405, 0.32, 0.485])
    proton_axis = fig.add_axes([0.565, 0.405, 0.32, 0.485])
    alignment_axis = fig.add_axes([0.075, 0.11, 0.84, 0.21])
    field_axis = alignment_axis.twinx()
    title = fig.suptitle("", y=0.974)

    panels = (
        (electron_axis, x, z, electron, "Electron density", "magma"),
        (proton_axis, proton_x, proton_z, proton, "Proton density (both nuclei)", "viridis"),
    )
    image_data = []
    for axis, x_centers, z_centers, density, name, cmap in panels:
        vmax = float(np.max(density)) or 1.0
        if axis is proton_axis:
            norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)
            colorbar_label = r"Density (bohr$^{-3}$, square-root scale)"
        else:
            norm = Normalize(vmin=0.0, vmax=vmax)
            colorbar_label = r"Density (bohr$^{-3}$)"
        x_edges = _pixel_edges(x_centers)
        z_edges = _pixel_edges(z_centers)
        image = axis.pcolormesh(
            x_edges,
            z_edges,
            density[0],
            cmap=cmap,
            norm=norm,
            shading="flat",
        )
        axis.set_title(name)
        axis.set_aspect("equal")
        axis.set_xlim(x_edges[0], x_edges[-1])
        axis.set_ylim(z_edges[0], z_edges[-1])
        axis.set_xlabel(r"Laboratory $x$ (bohr)")
        axis.set_ylabel(r"Laboratory $z$ (bohr)")
        colorbar_axis = axis.inset_axes([1.045, 0.0, 0.055, 1.0])
        fig.colorbar(image, cax=colorbar_axis, label=colorbar_label)
        image_data.append((image, density))

    alignment_color, field_color = "#194973", "#a63d20"
    alignment_line, = alignment_axis.plot(field_times, alignment, color=alignment_color)
    field_line, = field_axis.plot(field_times, field, color=field_color, linewidth=0.8, alpha=0.75)
    alignment_axis.set_ylabel(r"$\langle\cos^2\theta\rangle$", color=alignment_color)
    field_axis.set_ylabel(r"$E_z$ (a.u.)", color=field_color)
    alignment_axis.tick_params(axis="y", colors=alignment_color)
    field_axis.tick_params(axis="y", colors=field_color)
    pulse_line = alignment_axis.axvline(pulse_end, color="0.5", linestyle="--")
    time_line = field_axis.axvline(times[0], color="0.1", linewidth=1.6)
    first_time = min(times[0], field_times[0], pulse_end)
    last_time = max(times[-1], field_times[-1], pulse_end)
    padding = 0.015 * (last_time - first_time)
    alignment_axis.set_xlim(first_time - padding, last_time + padding)
    alignment_axis.set_ylim(alignment_axis.get_ylim())
    field_axis.set_ylim(field_axis.get_ylim())
    alignment_axis.set_xlabel("Physical time (fs)")
    alignment_axis.grid(axis="y", color="0.92")
    alignment_axis.legend(
        (alignment_line, field_line, pulse_line, time_line),
        ("Alignment", "Electric field", "Pulse end", "Frame time"),
        loc="upper right",
        ncols=2,
        fontsize="small",
    )

    spacing = np.diff(times)
    irregular_times = len(spacing) > 1 and not np.allclose(spacing, spacing[0], rtol=1e-6)
    if irregular_times:
        fig.text(
            0.5, 0.020, "Physical time between frames varies.",
            ha="center", fontsize=9, color="0.4",
        )

    def draw(index):
        time = times[index]
        phase = "during pulse" if time < pulse_end else "after pulse"
        title.set_text(f"H₂⁺ densities{response_label}  ·  {time:.3f} fs  ·  {phase}")
        time_line.set_xdata([time, time])
        for image, density in image_data:
            image.set_array(density[index].ravel())

    try:
        with matplotlib.rc_context(writer_settings), writer.saving(fig, output_path, dpi=100):
            for index in range(len(times)):
                draw(index)
                writer.grab_frame()
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="Input NPZ frame archive")
    parser.add_argument("output", type=Path, help="Output .mov, .mp4, or .gif")
    parser.add_argument("--fps", type=int, default=15, help="Playback frames per second")
    args = parser.parse_args()
    try:
        render_density_movie(args.frames, args.output, fps=args.fps)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
