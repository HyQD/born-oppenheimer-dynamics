"""Results of Born–Huang channel propagation."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from ..electronic_structure.results import ElectronicOrbitals
from ..electronic_structure.sigma_channels import H2PlusSigmaChannels
from .angular import angular_values


_KINETIC_OPTIONS = {"dboc", "non_adiabatic"}
_LEGACY_KINETIC_OPTIONS = {"radial_kinetic", "rotational"}


def _archive_boolean(archive, key):
    value = archive[key]
    if value.shape != () or value.dtype.kind != "b":
        raise ValueError(f"Born–Huang archive has an invalid {key} option.")
    return value.item()


@dataclass(frozen=True)
class BornHuangSnapshot:
    """Unweighted reduced amplitudes at a propagation step.

    Each row of ``nuclear_state`` belongs to the electronic channel indicated
    by ``electronic_channel`` and has angular momentum ``j``. The electronic
    labels and Lambda values are in channel order.
    """

    time: float
    nuclear_state: np.ndarray
    radial_grid: np.ndarray
    j: np.ndarray
    electronic_channel: np.ndarray
    state_labels: tuple[str, ...] = H2PlusSigmaChannels.state_labels
    lambda_values: tuple[int, ...] = (0, 0)

    def born_huang_channels(self, theta):
        """Return physical channel amplitudes with shape (n_states, n_R, n_theta).

        The molecular frame has zero roll and its x axis lies in the plane
        containing the internuclear axis and laboratory z.
        """
        projection = np.asarray(self.lambda_values)[self.electronic_channel]
        harmonics = angular_values(self.j, projection, theta)
        channels = []
        for electronic_index in range(len(self.state_labels)):
            rows = self.electronic_channel == electronic_index
            reduced = self.nuclear_state[rows].T @ harmonics[rows]
            channels.append(reduced / self.radial_grid[:, None])
        return np.asarray(channels)


@dataclass(frozen=True)
class BornHuangResult:
    """Observables and propagated channel amplitudes for H2+.

    ``electronic_populations`` has one column per ``state_labels`` entry, and
    their sum is the surviving nuclear norm. ``radial_probability`` integrates to that
    norm with ``radial_weights``. ``final_state`` and snapshots contain physical
    reduced amplitudes without the DVR square-root quadrature weights.
    Optional ``electronic_orbitals`` holds the phase-matched GTO coefficients
    once for the entire trajectory, on the interior radial nodes.
    ``dboc`` records the diagonal electronic kinetic correction and
    ``non_adiabatic`` records the off-diagonal couplings. Both options apply
    to the radial and rotational operators. Older archives retain their
    original ``radial_kinetic`` and ``rotational`` settings. A correction
    present in only one operator in an older archive has an option of ``None``.
    """

    times: np.ndarray
    electric_field: np.ndarray
    norms: np.ndarray
    electronic_populations: np.ndarray
    expectation_r: np.ndarray
    expectation_cos_theta_squared: np.ndarray
    electronic_dipole: np.ndarray
    radial_probability: np.ndarray
    solver_iterations: np.ndarray
    residual_norms: np.ndarray
    solver_methods: np.ndarray
    final_state: np.ndarray
    radial_grid: np.ndarray
    radial_weights: np.ndarray
    j: np.ndarray
    electronic_channel: np.ndarray
    time_step: float
    n_steps: int
    snapshots: tuple[BornHuangSnapshot, ...] = ()
    electronic_orbitals: ElectronicOrbitals | None = None
    state_labels: tuple[str, ...] = H2PlusSigmaChannels.state_labels
    lambda_values: tuple[int, ...] = (0, 0)
    radial_kinetic: str | None = None
    rotational: bool | None = None
    dboc: bool | None = False
    non_adiabatic: bool | None = False

    def save(self, path):
        """Save observables, snapshots, and optional orbitals without pickle."""
        payload = {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name not in (
                {"snapshots", "electronic_orbitals"}
                | _KINETIC_OPTIONS
                | _LEGACY_KINETIC_OPTIONS
            )
        }
        if self.radial_kinetic is not None or self.rotational is not None:
            payload.update(
                radial_kinetic=(
                    "uncoupled" if self.radial_kinetic is None else self.radial_kinetic
                ),
                rotational=False if self.rotational is None else self.rotational,
            )
        else:
            if not all(
                isinstance(option, (bool, np.bool_))
                for option in (self.dboc, self.non_adiabatic)
            ):
                raise ValueError("dboc and non_adiabatic must be booleans.")
            payload.update(dboc=self.dboc, non_adiabatic=self.non_adiabatic)
        if self.snapshots:
            payload["snapshot_times"] = np.asarray([s.time for s in self.snapshots])
            payload["snapshot_nuclear_states"] = np.stack(
                [s.nuclear_state for s in self.snapshots]
            )
        if self.electronic_orbitals is not None:
            orbitals = self.electronic_orbitals
            payload.update(
                orbital_radial_grid=orbitals.internuclear_distance,
                orbital_coefficients=orbitals.coefficients,
                orbital_state_labels=np.asarray(orbitals.state_labels),
                orbital_basis_text=np.asarray(orbitals.basis_text),
            )
        np.savez_compressed(path, **payload)

    @classmethod
    def from_npz(cls, path):
        """Load a saved trajectory, including snapshots and orbitals when present."""
        with np.load(path, allow_pickle=False) as archive:
            channel_keys = {"state_labels", "lambda_values"}
            optional_fields = (
                {"snapshots", "electronic_orbitals"}
                | _KINETIC_OPTIONS
                | _LEGACY_KINETIC_OPTIONS
                | channel_keys
            )
            required = {
                field.name for field in fields(cls) if field.name not in optional_fields
            }
            snapshot_keys = {"snapshot_times", "snapshot_nuclear_states"}
            orbital_keys = {
                "orbital_radial_grid",
                "orbital_coefficients",
                "orbital_state_labels",
                "orbital_basis_text",
            }
            present = set(archive.files)
            for optional in (snapshot_keys, orbital_keys, channel_keys):
                if optional & present:
                    required |= optional
            missing = required - present
            if missing:
                raise ValueError(
                    "Born–Huang archive is missing: " + ", ".join(sorted(missing))
                )

            payload = {key: archive[key] for key in required}
            payload["time_step"] = float(payload["time_step"].item())
            payload["n_steps"] = int(payload["n_steps"].item())
            if _KINETIC_OPTIONS & present:
                if _LEGACY_KINETIC_OPTIONS & present or not _KINETIC_OPTIONS <= present:
                    raise ValueError("Born–Huang archive has inconsistent kinetic options.")
                payload.update(
                    {key: _archive_boolean(archive, key) for key in _KINETIC_OPTIONS}
                )
            else:
                radial_mode = "uncoupled"
                if "radial_kinetic" in present:
                    mode = archive["radial_kinetic"]
                    if mode.shape != () or mode.item() not in (
                        "uncoupled", "dboc", "coupled"
                    ):
                        raise ValueError(
                            "Born–Huang archive has an invalid radial kinetic mode."
                        )
                    radial_mode = mode.item()
                rotational = False
                if "rotational" in present:
                    rotational = _archive_boolean(archive, "rotational")
                radial_dboc = radial_mode in ("dboc", "coupled")
                radial_coupling = radial_mode == "coupled"
                payload.update(
                    radial_kinetic=radial_mode,
                    rotational=rotational,
                    dboc=radial_dboc if radial_dboc == rotational else None,
                    non_adiabatic=radial_coupling if radial_coupling == rotational else None,
                )
            channel_metadata = {}
            if channel_keys <= present:
                labels = payload["state_labels"]
                projection = payload["lambda_values"]
                populations = payload["electronic_populations"]
                if (
                    labels.ndim != 1
                    or labels.dtype.kind != "U"
                    or populations.ndim != 2
                    or len(labels) != populations.shape[1]
                    or projection.shape != labels.shape
                    or projection.dtype.kind not in "iu"
                    or not np.all(np.isin(projection, (0, 1, 2)))
                ):
                    raise ValueError("Born–Huang archive has invalid channel metadata.")
                channel_metadata.update(
                    state_labels=tuple(labels.tolist()),
                    lambda_values=tuple(projection.tolist()),
                )
                payload.update(channel_metadata)
            if snapshot_keys <= present:
                times = payload.pop("snapshot_times")
                states = payload.pop("snapshot_nuclear_states")
                grid, j = payload["radial_grid"], payload["j"]
                if times.ndim != 1 or states.shape != (len(times), len(j), len(grid)):
                    raise ValueError("Born–Huang archive has invalid snapshot shapes.")
                payload["snapshots"] = tuple(
                    BornHuangSnapshot(
                        float(time), state, grid, j, payload["electronic_channel"],
                        **channel_metadata,
                    )
                    for time, state in zip(times, states)
                )
            if orbital_keys <= present:
                payload["electronic_orbitals"] = ElectronicOrbitals(
                    payload.pop("orbital_radial_grid"),
                    payload.pop("orbital_coefficients"),
                    payload.pop("orbital_state_labels"),
                    payload.pop("orbital_basis_text").item(),
                )
        return cls(**payload)
