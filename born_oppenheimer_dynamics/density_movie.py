"""Laboratory-frame H2+ density movies from stored wavefunction snapshots."""

from pathlib import Path

import numpy as np
from scipy.constants import physical_constants
from scipy.special import sph_harm_y

from ._density_movie_electrons import electron_frames
from ._density_movie_render import (
    _increasing_axis,
    available_movie_formats,
    render_density_movie,
)
from ._diatomic_grid import _finite_real, _integer
from .born_huang.result import BornHuangResult
from .vibrational_rotor.result import VibrationalRotorResult


__all__ = [
    "available_movie_formats",
    "density_frames",
    "density_movie",
    "render_density_movie",
]

_AU_TO_FS = physical_constants["atomic unit of time"][0] * 1e15


def _plane_axis(axis, name):
    axis = _increasing_axis(axis, name, 2)
    if not np.allclose(axis, -axis[::-1], rtol=0, atol=1e-12):
        raise ValueError(f"{name} must be symmetric about zero.")
    return axis


def _proton_frames(snapshots, grid, axis, j, projection, electronic_channel):
    x, z = np.meshgrid(axis, axis)
    radius = np.hypot(x, z).ravel()
    cos_theta = np.divide(z.ravel(), radius, out=np.ones_like(radius), where=radius > 0)
    # Each proton lies at ±R/2. At the origin use the small-R limit of u(R)/R.
    bond_length = np.where(radius > 0, 2 * radius, 1e-6)
    radial = grid.interpolation_matrix(bond_length)[:, 1:-1] / bond_length[:, None]
    harmonics = sph_harm_y(
        j[:, None], projection[:, None], np.arccos(cos_theta), 0.0
    ).real
    harmonics[:, radius == 0] = (j[:, None] == 0) / np.sqrt(4 * np.pi)
    parity = (-1.0) ** (j + projection)
    channel_rows = [
        np.flatnonzero(electronic_channel == channel)
        for channel in np.unique(electronic_channel)
    ]

    density = np.zeros((len(snapshots), radius.size))
    for index, snapshot in enumerate(snapshots):
        amplitudes = (snapshot.nuclear_state @ radial.T) * harmonics
        for rows in channel_rows:
            plus = amplitudes[rows].sum(axis=0)
            minus = (parity[rows, None] * amplitudes[rows]).sum(axis=0)
            # The Jacobian is 8 for each proton. Trace over electronic channels.
            density[index] += 8 * (np.abs(plus) ** 2 + np.abs(minus) ** 2)
    return density.reshape(len(snapshots), len(axis), len(axis))


def density_frames(
    result,
    *,
    grid,
    pulse_end,
    electron_axis=None,
    proton_axis=None,
    n_theta=None,
    n_phi=16,
    response_frequency_au=None,
):
    """Reconstruct electron and two-proton number densities in the lab x-z plane.

    ``result`` is a Born–Huang or vibrational-rotor result for H2+ with
    wavefunction snapshots and phase-matched electronic orbitals. Pass the
    propagation FEM-DVR ``grid`` for proton interpolation and ``pulse_end``
    in atomic units. The symmetric axes are in bohr and apply to both x and z
    in their respective panels. The returned mapping uses the renderer's
    frame-archive keys, with densities in bohr**-3 and times in femtoseconds.
    Supply ``response_frequency_au`` to label the movie's polarizability.
    """
    if not isinstance(result, (BornHuangResult, VibrationalRotorResult)):
        raise TypeError("result must be a BornHuangResult or VibrationalRotorResult.")
    snapshots = result.snapshots
    if not snapshots:
        raise ValueError("Density frames require wavefunction snapshots.")
    pulse_end = _finite_real(pulse_end, "pulse_end")
    if response_frequency_au is not None:
        response_frequency_au = _finite_real(
            response_frequency_au, "response_frequency_au"
        )
    if not (
        np.array_equal(result.radial_grid, grid.r[1:-1])
        and np.array_equal(result.radial_weights, grid.weights[1:-1])
    ):
        raise ValueError("The FEM-DVR grid must match the saved radial nodes and weights.")

    if isinstance(result, BornHuangResult):
        j = result.j
        electronic_channel = result.electronic_channel
        projection = np.asarray(result.lambda_values)[electronic_channel]
        orbitals = result.electronic_orbitals
        if orbitals is not None and orbitals.state_labels != result.state_labels[1:]:
            raise ValueError("Stored orbitals must match the Born–Huang channel labels.")
    else:
        j = result.ell
        projection = electronic_channel = np.zeros_like(j)
        orbitals = snapshots[0].electronic_orbitals
        if orbitals is not None:
            for snapshot in snapshots:
                if snapshot.electronic_orbitals is not orbitals:
                    raise ValueError("Vibrational-rotor snapshots must share their orbitals.")
                if (
                    snapshot.dressing_coefficients is not None
                    and snapshot.dressing_state_labels != orbitals.state_labels
                ):
                    raise ValueError("Stored orbitals must match the dressing state labels.")
    if orbitals is None:
        raise ValueError("Density frames require saved electronic orbital coefficients.")
    orbitals = orbitals.on_grid(result.radial_grid)

    if electron_axis is None:
        electron_axis = np.linspace(-4.0, 4.0, 49)
    if proton_axis is None:
        proton_extent = grid.r[-1] / 2
        proton_axis = np.linspace(-proton_extent, proton_extent, 101)
    electron_axis = _plane_axis(electron_axis, "electron_axis")
    proton_axis = _plane_axis(proton_axis, "proton_axis")
    if n_theta is None:
        n_theta = max(24, int(j.max()) + 4)
    n_theta = _integer(n_theta, "n_theta", 1)
    n_phi = _integer(n_phi, "n_phi", 1)

    electrons = electron_frames(
        snapshots, orbitals, result.radial_weights, electron_axis, electron_axis,
        n_theta=n_theta, n_phi=n_phi,
    )
    protons = _proton_frames(snapshots, grid, proton_axis, j, projection, electronic_channel)
    frames = dict(
        times_fs=_AU_TO_FS * np.asarray([snapshot.time for snapshot in snapshots]),
        pulse_end_fs=_AU_TO_FS * pulse_end,
        field_times_fs=_AU_TO_FS * result.times,
        electric_field=result.electric_field,
        expectation_cos_theta_squared=result.expectation_cos_theta_squared,
        x=electron_axis,
        z=electron_axis,
        proton_x=proton_axis,
        proton_z=proton_axis,
        electronic_density=electrons,
        proton_density=protons,
    )
    if response_frequency_au is not None:
        frames["response_frequency_au"] = response_frequency_au
    return frames


def density_movie(
    result, output_path, *, grid, pulse_end, fps=15, frames_path=None, **options
):
    """Save a density movie and optionally the reconstructed NPZ frames.

    The output suffix selects GIF, MP4, or MOV. Pass optional axes and
    quadrature sizes through to :func:`density_frames`. MP4 and MOV require
    FFmpeg. Returns the movie path.
    """
    frames = density_frames(result, grid=grid, pulse_end=pulse_end, **options)
    if frames_path is not None:
        frames_path = Path(frames_path)
        frames_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(frames_path, **frames)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_density_movie(frames, output_path, fps=fps)
    return output_path
