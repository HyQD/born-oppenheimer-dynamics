"""Phase and channel tracking for dipole-allowed H2+ electronic states."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .results import ElectronicOrbitals, ElectronicTransitions


# Real cylindrical harmonics fixed to the body-frame Cartesian axes.
_DIPOLE_SYMMETRIES = {
    "A1u": ("Sigma_u+", 2),
    "E1ux": ("Pi_u,x", 0),
    "E1uy": ("Pi_u,y", 1),
}


class _H2PlusTransitionTracker:
    """Follow states within each symmetry using adjacent-geometry overlaps."""

    def __init__(self, cross_integral, *, include_orbitals=False):
        self.cross_integral = cross_integral
        self.previous_point = None
        self.previous_channels = {}
        self.previous_phases = None
        self.channel_names = []
        self.channel_counts = dict.fromkeys(_DIPOLE_SYMMETRIES, 0)
        self.rows = []
        self.orbital_rows = [] if include_orbitals else None
        self.minimum_overlaps = []

    def record(self, point):
        coefficients = point.coefficients
        pivots = np.argmax(np.abs(coefficients), axis=0)
        phases = np.sign(coefficients[pivots, np.arange(len(pivots))])
        previous = self.previous_point
        overlap = None
        minimum_overlap = 1.0
        if previous is not None:
            cross = self.cross_integral(
                "int1e_ovlp", previous.molecule, point.molecule
            )
            overlap = previous.coefficients.T @ cross @ coefficients
            phases[0] = self.previous_phases[0] * (-1 if overlap[0, 0] < 0 else 1)
            minimum_overlap = abs(overlap[0, 0])

        row = []
        channels = {}
        for symmetry, (name, axis) in _DIPOLE_SYMMETRIES.items():
            indices = np.flatnonzero(point.symmetry_labels == symmetry)
            slots = np.full(len(indices), -1)
            if overlap is not None:
                old_indices, old_slots = self.previous_channels[symmetry]
                block = overlap[np.ix_(old_indices, indices)]
                old, new = linear_sum_assignment(np.abs(block), maximize=True)
                matches = block[old, new]
                if matches.size:
                    minimum_overlap = min(minimum_overlap, np.min(np.abs(matches)))
                    slots[new] = old_slots[old]
                    phases[indices[new]] = (
                        self.previous_phases[old_indices[old]]
                        * np.where(matches < 0, -1, 1)
                    )

            for index, orbital in enumerate(indices):
                if slots[index] == -1:
                    self.channel_counts[symmetry] += 1
                    slots[index] = len(self.channel_names)
                    self.channel_names.append(f"{name} {self.channel_counts[symmetry]}")
                gap = point.orbital_energies[orbital] - point.orbital_energies[0]
                dipole = (
                    point.dipole_matrix[axis, orbital, 0] * phases[orbital] * phases[0]
                )
                row.append((slots[index], gap, axis, dipole))
            channels[symmetry] = (indices, slots)

        self.previous_point = point
        self.previous_channels = channels
        self.previous_phases = phases
        self.minimum_overlaps.append(minimum_overlap)
        self.rows.append(row)
        if self.orbital_rows is not None:
            orbital_row = {0: coefficients[:, 0] * phases[0]}
            for indices, slots in channels.values():
                for orbital, slot in zip(indices, slots):
                    orbital_row[slot + 1] = coefficients[:, orbital] * phases[orbital]
            self.orbital_rows.append(orbital_row)

    def transitions(self, distance):
        if not self.channel_names:
            raise ValueError("No dipole-allowed symmetry sectors survive AO filtering.")
        shape = (len(distance), len(self.channel_names))
        gaps = np.full(shape, np.nan)
        dipoles = np.zeros((*shape, 3))
        for radial_index, row in enumerate(self.rows):
            for slot, gap, axis, dipole in row:
                gaps[radial_index, slot] = gap
                dipoles[radial_index, slot, axis] = dipole

        # The retained AO rank can change with R. Absent channels have zero
        # dipole, so extending their gaps only permits interpolation and has
        # no effect on the response at a tabulated geometry.
        for column in gaps.T:
            present = np.isfinite(column)
            column[~present] = np.interp(
                distance[~present], distance[present], column[present]
            )
        return ElectronicTransitions(distance, gaps, dipoles, self.channel_names)

    def orbitals(self, distance, basis_text):
        n_ao = len(self.orbital_rows[0][0])
        coefficients = np.zeros((len(distance), n_ao, 1 + len(self.channel_names)))
        for radial_index, row in enumerate(self.orbital_rows):
            for slot, vector in row.items():
                coefficients[radial_index, :, slot] = vector
        return ElectronicOrbitals(distance, coefficients, self.channel_names, basis_text)
