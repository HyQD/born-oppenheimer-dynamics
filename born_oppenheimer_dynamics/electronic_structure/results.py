"""Backend-neutral electronic-structure results for diatomic molecules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np


_ARCHIVE_FORMAT = "born-oppenheimer-dynamics.diatomic-electronic-data"
_ARCHIVE_VERSION = 3
_FREQUENCY_MATCH_RTOL = 1e-12
_FREQUENCY_MATCH_ATOL = 1e-14


def _readonly_real_array(values, name, shape=None):
    array = np.asarray(values)
    if np.iscomplexobj(array) or array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numeric values.")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, not {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    result = np.array(array, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _readonly_numeric_array(values, name, shape=None):
    array = np.asarray(values)
    if array.dtype.kind not in "biufc":
        raise ValueError(f"{name} must contain numeric values.")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, not {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    dtype = np.complex128 if np.iscomplexobj(array) else np.float64
    result = np.array(array, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _radial_grid(values):
    distance = _readonly_real_array(values, "internuclear_distance")
    if distance.ndim != 1 or len(distance) == 0:
        raise ValueError(
            "internuclear_distance must be a non-empty one-dimensional array."
        )
    if np.any(distance <= 0) or np.any(np.diff(distance) <= 0):
        raise ValueError(
            "internuclear_distance must be positive and strictly increasing."
        )
    return distance


def _state_labels(values, *, allow_empty=False):
    labels = tuple(values)
    if (
        isinstance(values, str)
        or (not labels and not allow_empty)
        or not all(isinstance(label, str) and label for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("state_labels must contain distinct nonempty strings.")
    return labels


def _freeze_json(value):
    if isinstance(value, dict):
        return MappingProxyType(
            {key: _freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value):
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _metadata(metadata):
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping.")
    try:
        encoded = json.dumps(
            _thaw_json(metadata),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "metadata must contain only JSON-compatible values."
        ) from error
    decoded = json.loads(encoded)
    return _freeze_json(decoded)


def _diagnostics(diagnostics):
    if not isinstance(diagnostics, Mapping):
        raise TypeError("diagnostics must be a mapping.")
    result = {}
    for name, values in diagnostics.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Every diagnostic name must be a non-empty string.")
        array = np.asarray(values)
        if array.dtype.kind not in "biufc":
            raise ValueError(
                f"diagnostics[{name!r}] must contain numeric values."
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"diagnostics[{name!r}] must contain only finite values."
            )
        values_copy = np.array(array, copy=True)
        values_copy.setflags(write=False)
        result[name] = values_copy
    return MappingProxyType(result)


@dataclass(frozen=True)
class ElectronicTransitions:
    """Phase-consistent ground-to-excited transitions in atomic units.

    Excitation energies have shape ``(n_R, n_states)``. Transition dipoles
    are ground-to-excited matrix elements ``<n|mu|0>`` with shape
    ``(n_R, n_states, 3)``, in the molecular Cartesian frame with z along
    the bond. Each label identifies a channel throughout the radial grid.
    """

    internuclear_distance: np.ndarray
    excitation_energies: np.ndarray
    transition_dipoles: np.ndarray
    state_labels: tuple[str, ...]

    def __post_init__(self):
        distance = _radial_grid(self.internuclear_distance)
        labels = _state_labels(self.state_labels)
        shape = (len(distance), len(labels))
        excitation_energies = _readonly_real_array(
            self.excitation_energies, "excitation_energies", shape
        )
        if np.any(excitation_energies <= 0):
            raise ValueError("excitation_energies must be positive.")
        transition_dipoles = _readonly_numeric_array(
            self.transition_dipoles, "transition_dipoles", (*shape, 3)
        )
        object.__setattr__(self, "internuclear_distance", distance)
        object.__setattr__(self, "excitation_energies", excitation_energies)
        object.__setattr__(self, "transition_dipoles", transition_dipoles)
        object.__setattr__(self, "state_labels", labels)

    def on_grid(self, internuclear_distance) -> ElectronicTransitions:
        """Linearly interpolate the transition data without extrapolating."""
        points = _radial_grid(internuclear_distance)
        source = self.internuclear_distance
        if np.array_equal(points, source):
            return self
        tolerance = 100 * np.finfo(float).eps * max(1.0, source[-1])
        if points[0] < source[0] - tolerance or points[-1] > source[-1] + tolerance:
            raise ValueError(
                "The electronic transition data must cover the nuclear radial "
                f"grid. Data span [{source[0]:.12g}, {source[-1]:.12g}] bohr, "
                f"grid spans [{points[0]:.12g}, {points[-1]:.12g}] bohr."
            )

        def interpolate(values):
            columns = values.reshape(len(source), -1).T
            interpolated = np.column_stack(
                [np.interp(points, source, column) for column in columns]
            )
            return interpolated.reshape(len(points), *values.shape[1:])

        return ElectronicTransitions(
            points,
            interpolate(self.excitation_energies),
            interpolate(self.transition_dipoles),
            self.state_labels,
        )


@dataclass(frozen=True)
class ElectronicOrbitals:
    """H2+ body-fixed orbital coefficients in a spherical Gaussian AO basis.

    ``coefficients`` has shape ``(n_R, n_AO, 1 + n_excited)`` in PySCF AO
    order. The first orbital at each radius is the ground state. Excited
    columns correspond to ``state_labels``, which may be empty for a
    ground-only calculation. An all-zero excited-state column marks a
    channel absent from the retained space at that geometry. ``basis_text``
    is the hydrogen basis definition in NWChem format used for the solve.
    """

    internuclear_distance: np.ndarray
    coefficients: np.ndarray
    state_labels: tuple[str, ...]
    basis_text: str

    def __post_init__(self):
        distance = _radial_grid(self.internuclear_distance)
        labels = _state_labels(self.state_labels, allow_empty=True)
        coefficients = _readonly_numeric_array(self.coefficients, "coefficients")
        if (
            coefficients.ndim != 3
            or coefficients.shape[0] != len(distance)
            or coefficients.shape[1] == 0
            or coefficients.shape[2] != 1 + len(labels)
        ):
            raise ValueError(
                "coefficients must have shape (n_R, n_AO, 1 + n_excited)."
            )
        if np.any(~np.any(coefficients[:, :, 0], axis=1)):
            raise ValueError("Each geometry must have ground-state coefficients.")
        if not isinstance(self.basis_text, str) or not self.basis_text.strip():
            raise ValueError("basis_text must contain the hydrogen GTO basis definition.")
        object.__setattr__(self, "internuclear_distance", distance)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "state_labels", labels)

    def _indices(self, points):
        source = self.internuclear_distance
        upper = np.minimum(np.searchsorted(source, points), len(source) - 1)
        lower = np.maximum(upper - 1, 0)
        indices = np.where(
            np.abs(source[lower] - points) < np.abs(source[upper] - points),
            lower,
            upper,
        )
        tolerance = 100 * np.finfo(float).eps * np.maximum(1.0, np.abs(points))
        missing = np.abs(source[indices] - points) > tolerance
        if np.any(missing):
            missing_radius = points[np.flatnonzero(missing)[0]]
            raise ValueError(
                f"No stored electronic orbital coefficients at R={missing_radius:.12g} "
                "bohr. Include the rotor's interior radial nodes in the electronic "
                "radial_grid."
            )
        return indices

    def on_grid(self, internuclear_distance) -> ElectronicOrbitals:
        """Select coefficients at stored internuclear distances without interpolation."""
        points = _radial_grid(internuclear_distance)
        if np.array_equal(points, self.internuclear_distance):
            return self
        indices = self._indices(points)
        return ElectronicOrbitals(
            self.internuclear_distance[indices],
            self.coefficients[indices],
            self.state_labels,
            self.basis_text,
        )

    def molecule_at_radius(self, distance):
        """Rebuild the body-fixed PySCF molecule at a stored radius for AO evaluation."""
        from .pyscf_gto import _molecule_from_basis_text

        value = _readonly_real_array(distance, "distance", shape=())
        if value <= 0:
            raise ValueError("distance must be a positive scalar.")
        index = self._indices(value.reshape(1))[0]
        molecule = _molecule_from_basis_text(
            self.internuclear_distance[index], self.basis_text
        )
        if molecule.nao != self.coefficients.shape[1]:
            raise ValueError("The stored coefficients do not match the PySCF AO basis.")
        return molecule


@dataclass(frozen=True)
class DiatomicElectronicData:
    """Electronic energies and response tensors sampled for a diatomic.

    The polarizability tensor has shape (n_frequency, n_R, 3, 3).
    Backend-specific numerical information is stored as named, numeric arrays
    in diagnostics. Human-readable provenance and calculation settings are
    stored as JSON-compatible metadata.
    """

    internuclear_distance: np.ndarray
    frequencies: np.ndarray
    electronic_energy: np.ndarray
    polarizability: np.ndarray
    diagnostics: Mapping[str, np.ndarray] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)
    transitions: ElectronicTransitions | None = None
    orbitals: ElectronicOrbitals | None = None

    def __post_init__(self):
        distance = _radial_grid(self.internuclear_distance)
        if self.transitions is not None:
            if not isinstance(self.transitions, ElectronicTransitions):
                raise TypeError(
                    "transitions must be an ElectronicTransitions instance."
                )
            if not np.array_equal(distance, self.transitions.internuclear_distance):
                raise ValueError("transitions must use the same internuclear_distance.")
        if self.orbitals is not None:
            if not isinstance(self.orbitals, ElectronicOrbitals):
                raise TypeError("orbitals must be an ElectronicOrbitals instance.")
            if not np.array_equal(distance, self.orbitals.internuclear_distance):
                raise ValueError("orbitals must use the same internuclear_distance.")
            if (
                self.transitions is None
                or self.orbitals.state_labels != self.transitions.state_labels
            ):
                raise ValueError("orbitals must use the same state labels as transitions.")

        frequencies = _readonly_real_array(self.frequencies, "frequencies")
        if frequencies.ndim != 1 or len(frequencies) == 0:
            raise ValueError("frequencies must be a non-empty one-dimensional array.")
        if np.any(frequencies < 0) or np.any(np.diff(frequencies) <= 0):
            raise ValueError(
                "frequencies must be non-negative and strictly increasing."
            )

        energy = _readonly_real_array(
            self.electronic_energy,
            "electronic_energy",
            shape=(len(distance),),
        )
        polarizability = _readonly_numeric_array(
            self.polarizability,
            "polarizability",
            shape=(len(frequencies), len(distance), 3, 3),
        )

        object.__setattr__(self, "internuclear_distance", distance)
        object.__setattr__(self, "frequencies", frequencies)
        object.__setattr__(self, "electronic_energy", energy)
        object.__setattr__(self, "polarizability", polarizability)
        object.__setattr__(self, "diagnostics", _diagnostics(self.diagnostics))
        object.__setattr__(self, "metadata", _metadata(self.metadata))

    @property
    def polarizability_parallel(self) -> np.ndarray:
        """Return the body-fixed parallel polarizability."""
        return self.polarizability[..., 2, 2]

    @property
    def polarizability_perpendicular(self) -> np.ndarray:
        """Return the average of the two body-fixed perpendicular components."""
        return 0.5 * (
            self.polarizability[..., 0, 0]
            + self.polarizability[..., 1, 1]
        )

    def to_diatomic_surfaces(self, *, frequency=None):
        """Select one response frequency and return rotor-ready surfaces.

        If the result stores one frequency, omitting ``frequency`` selects it.
        Results with multiple frequencies require an explicit selection. A
        requested value is matched with relative tolerance ``1e-12`` and
        absolute tolerance ``1e-14`` atomic units.

        Complex response tensors cannot be represented by the current real
        rotor Hamiltonians and are rejected rather than silently truncated.
        """
        from ..vibrational_rotor.surfaces import DiatomicSurfaces

        if frequency is None:
            if len(self.frequencies) != 1:
                raise ValueError(
                    "frequency is required when electronic data contain "
                    "multiple response frequencies."
                )
            frequency_index = 0
        else:
            if isinstance(frequency, (bool, np.bool_)):
                raise TypeError("frequency must be a finite non-negative scalar.")
            frequency_array = np.asarray(frequency)
            if frequency_array.ndim != 0 or np.iscomplexobj(frequency_array):
                raise TypeError("frequency must be a finite non-negative scalar.")
            try:
                frequency_value = float(frequency_array)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "frequency must be a finite non-negative scalar."
                ) from error
            if not np.isfinite(frequency_value) or frequency_value < 0:
                raise ValueError(
                    "frequency must be a finite non-negative scalar."
                )
            matches = np.flatnonzero(
                np.isclose(
                    self.frequencies,
                    frequency_value,
                    rtol=_FREQUENCY_MATCH_RTOL,
                    atol=_FREQUENCY_MATCH_ATOL,
                )
            )
            if len(matches) == 0:
                available = ", ".join(f"{value:.12g}" for value in self.frequencies)
                raise ValueError(
                    f"frequency={frequency_value:.12g} was not calculated; "
                    f"available frequencies are [{available}] atomic units."
                )
            if len(matches) > 1:
                raise ValueError(
                    f"frequency={frequency_value:.12g} matches multiple stored "
                    "frequencies within the selection tolerance."
                )
            frequency_index = int(matches[0])

        selected_frequency = float(self.frequencies[frequency_index])
        selected_tensor = self.polarizability[frequency_index]
        if np.iscomplexobj(selected_tensor):
            raise ValueError(
                "DiatomicSurfaces supports only real response curves; the "
                f"selected polarizability at frequency={selected_frequency:.12g} "
                "atomic units is complex."
            )

        system = str(self.metadata.get("system", "diatomic"))
        backend = self.metadata.get("backend")
        basis_metadata = self.metadata.get("basis")
        if isinstance(basis_metadata, Mapping):
            basis = basis_metadata.get("name")
        else:
            basis = basis_metadata
        if not basis:
            settings = self.metadata.get("settings")
            if isinstance(settings, Mapping):
                basis = settings.get("basis")
        label_parts = [system]
        if basis:
            label_parts.append(str(basis))
        label_parts.append(f"omega={selected_frequency:.12g} a.u.")
        if backend:
            label_parts.append(str(backend))

        surface_metadata = {
            "selected_frequency_au": selected_frequency,
            "electronic_structure": self.metadata,
        }
        return DiatomicSurfaces(
            self.internuclear_distance,
            self.electronic_energy,
            polarizability_parallel=selected_tensor[:, 2, 2],
            polarizability_perpendicular=0.5
            * (selected_tensor[:, 0, 0] + selected_tensor[:, 1, 1]),
            dipole=None,
            label=", ".join(label_parts),
            metadata=surface_metadata,
            transitions=self.transitions,
            orbitals=self.orbitals,
            response_frequency=selected_frequency,
        )

    def save(self, path):
        """Save the result to a compressed, non-pickled NPZ archive."""
        names = list(self.diagnostics)
        archive_version = 1
        if self.transitions is not None:
            archive_version = 2
        if self.orbitals is not None:
            archive_version = _ARCHIVE_VERSION
        payload = {
            "archive_format": np.asarray(_ARCHIVE_FORMAT),
            "archive_version": np.asarray(archive_version),
            "internuclear_distance": self.internuclear_distance,
            "frequencies": self.frequencies,
            "electronic_energy": self.electronic_energy,
            "polarizability": self.polarizability,
            "metadata_json": np.asarray(
                json.dumps(
                    _thaw_json(self.metadata),
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
            "diagnostic_names_json": np.asarray(json.dumps(names)),
        }
        payload.update(
            {
                f"diagnostic_{index}": self.diagnostics[name]
                for index, name in enumerate(names)
            }
        )
        if self.transitions is not None:
            payload.update(
                transition_energies=self.transitions.excitation_energies,
                transition_dipoles=self.transitions.transition_dipoles,
                transition_state_labels=np.asarray(self.transitions.state_labels),
            )
        if self.orbitals is not None:
            payload.update(
                orbital_coefficients=self.orbitals.coefficients,
                orbital_basis_text=np.asarray(self.orbitals.basis_text),
            )
        np.savez_compressed(Path(path), **payload)

    @classmethod
    def from_npz(cls, path):
        """Load a result written by save without enabling pickle."""
        with np.load(Path(path), allow_pickle=False) as archive:
            required = {
                "archive_format",
                "archive_version",
                "internuclear_distance",
                "frequencies",
                "electronic_energy",
                "polarizability",
                "metadata_json",
                "diagnostic_names_json",
            }
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(
                    "Electronic-data archive is missing: "
                    + ", ".join(sorted(missing))
                )
            archive_format = str(np.asarray(archive["archive_format"]).item())
            version = int(np.asarray(archive["archive_version"]).item())
            if archive_format != _ARCHIVE_FORMAT:
                raise ValueError(
                    f"Unsupported electronic-data archive format {archive_format!r}."
                )
            if version not in (1, 2, _ARCHIVE_VERSION):
                raise ValueError(
                    f"Unsupported electronic-data archive version {version}."
                )

            try:
                metadata = json.loads(
                    str(np.asarray(archive["metadata_json"]).item())
                )
                names = json.loads(
                    str(np.asarray(archive["diagnostic_names_json"]).item())
                )
            except (json.JSONDecodeError, ValueError) as error:
                raise ValueError(
                    "Electronic-data archive contains invalid JSON metadata."
                ) from error
            if (
                not isinstance(names, list)
                or not all(isinstance(name, str) and name for name in names)
                or len(names) != len(set(names))
            ):
                raise ValueError(
                    "Electronic-data archive has invalid diagnostic names."
                )

            diagnostic_keys = {
                f"diagnostic_{index}" for index in range(len(names))
            }
            missing_diagnostics = diagnostic_keys.difference(archive.files)
            if missing_diagnostics:
                raise ValueError(
                    "Electronic-data archive is missing: "
                    + ", ".join(sorted(missing_diagnostics))
                )
            diagnostics = {
                name: np.array(archive[f"diagnostic_{index}"], copy=True)
                for index, name in enumerate(names)
            }
            distance = archive["internuclear_distance"]
            transitions = None
            if version >= 2:
                transition_keys = {
                    "transition_energies",
                    "transition_dipoles",
                    "transition_state_labels",
                }
                missing_transitions = transition_keys.difference(archive.files)
                if missing_transitions:
                    raise ValueError(
                        "Electronic-data archive is missing: "
                        + ", ".join(sorted(missing_transitions))
                    )
                transitions = ElectronicTransitions(
                    distance,
                    archive["transition_energies"],
                    archive["transition_dipoles"],
                    archive["transition_state_labels"],
                )
            orbitals = None
            if version >= 3:
                missing_orbitals = {"orbital_coefficients", "orbital_basis_text"}.difference(
                    archive.files
                )
                if missing_orbitals:
                    raise ValueError(
                        "Electronic-data archive is missing: "
                        + ", ".join(sorted(missing_orbitals))
                    )
                orbitals = ElectronicOrbitals(
                    distance,
                    archive["orbital_coefficients"],
                    transitions.state_labels,
                    archive["orbital_basis_text"].item(),
                )
            return cls(
                internuclear_distance=distance,
                frequencies=np.array(archive["frequencies"], copy=True),
                electronic_energy=np.array(
                    archive["electronic_energy"], copy=True
                ),
                polarizability=np.array(archive["polarizability"], copy=True),
                diagnostics=diagnostics,
                metadata=metadata,
                transitions=transitions,
                orbitals=orbitals,
            )
