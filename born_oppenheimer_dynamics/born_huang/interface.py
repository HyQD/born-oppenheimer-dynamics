"""Length-gauge Born–Huang channel dynamics for H2+."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from matter_field_params import reduced_mass
from scipy.linalg import eigh
from scipy.sparse import block_diag, csr_matrix, diags

from .._diatomic_grid import (
    _finite_real,
    _integer,
    _positive_real,
    evaluate_radial_cap,
    make_radial_grid,
    radial_kinetic_matrix,
)
from .._propagator import SplitCrankNicolson, StepDiagnostics
from ..electronic_structure import H2PlusElectronicChannels, H2PlusSigmaChannels
from .angular import build_angular_basis
from .radial import project_radial_kinetic
from .result import BornHuangResult, BornHuangSnapshot
from .rotational import rotational_kinetic_operator
from .rotational_electronic import project_rotational_electronic


def _length_gauge_fields(fields):
    if fields is None:
        return ()
    if callable(fields):
        fields = (fields,)
    elif isinstance(fields, Iterable) and not isinstance(fields, (str, bytes)):
        fields = tuple(fields)
    else:
        raise TypeError("fields must be a callable or an iterable of callables.")
    for field in fields:
        if not callable(field):
            raise TypeError("Every field must be callable.")
        if getattr(field, "gauge", "length") != "length":
            raise ValueError("BornHuangDiatomic supports length-gauge fields only.")
    return fields


class BornHuangDiatomic:
    r"""Propagate explicitly retained H2+ Sigma, Pi, and Delta channels.

    ``surfaces`` accepts either ``H2PlusElectronicChannels`` or the original
    ``H2PlusSigmaChannels``. The field is real, polarized along laboratory z,
    and in the length gauge. The initial state is the lowest J=0 eigenstate
    of the selected field-free Hamiltonian without absorption.

    Each internal row is a pair (J, electronic channel) in the M=0,
    exchange-even and reflection-even sector. The quadrature-weighted reduced
    radial amplitudes evolve with the full retained electronic dipole matrix.
    The centrifugal term uses J(J+1) minus the squared electronic projection.
    With ``dboc=True`` the radial operator uses its channel-diagonal projection
    to include the radial diagonal Born–Oppenheimer correction (DBOC).
    ``full_radial=True`` uses the full radial projection, including the DBOC
    and couplings within each electronic symmetry at fixed J. Both modes
    use stored electronic orbitals at the active radial nodes. The default
    radial operator is channel independent. Independently, ``rotational=True``
    uses the same orbitals to add the transverse electronic angular momentum
    and Coriolis terms of the spin-free rotational kinetic energy.

    The reduced mass defaults to the isotope-derived H-1 nuclear value.
    An explicit ``reduced_mass_override`` in electron masses can reproduce
    a reference calculation's mass convention.
    """

    make_radial_grid = staticmethod(make_radial_grid)

    def __init__(
        self,
        surfaces,
        *,
        r_max=None,
        nodes=None,
        n_elements=None,
        element_size=None,
        n_points=15,
        j_max=12,
        fields=None,
        cap=None,
        dboc=False,
        full_radial=False,
        rotational=False,
        reduced_mass_override=None,
        initial_time=0.0,
        final_time=None,
        time_step=None,
        integrator_options=None,
        sample_interval=1,
    ):
        if not isinstance(surfaces, (H2PlusSigmaChannels, H2PlusElectronicChannels)):
            raise TypeError(
                "surfaces must be H2PlusSigmaChannels or H2PlusElectronicChannels."
            )
        self.surfaces = surfaces
        channels = (
            H2PlusElectronicChannels.from_sigma_channels(surfaces)
            if isinstance(surfaces, H2PlusSigmaChannels)
            else surfaces
        )
        self.state_labels = channels.state_labels
        self.lambda_values = tuple(channels.lambda_values.tolist())
        for name, value in (
            ("dboc", dboc), ("full_radial", full_radial), ("rotational", rotational),
        ):
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a boolean.")
        self.dboc = bool(dboc)
        self.full_radial = bool(full_radial)
        self.rotational = bool(rotational)
        self._coupled_field_free = self.full_radial or self.rotational
        self.radial_kinetic = "uncoupled"
        if self.full_radial:
            self.radial_kinetic = "coupled"
        elif self.dboc:
            self.radial_kinetic = "dboc"
        self.fields = _length_gauge_fields(fields)
        self.initial_time = _finite_real(initial_time, "initial_time")
        if final_time is None:
            support_ends = [
                getattr(field, "time_support", (None, None))[1] for field in self.fields
            ]
            if not support_ends or None in support_ends:
                raise ValueError("final_time is required without a finite pulse end time.")
            final_time = max(support_ends)
        self.final_time = _finite_real(final_time, "final_time")
        if self.final_time <= self.initial_time:
            raise ValueError("final_time must be larger than initial_time.")
        if time_step is None:
            raise ValueError("time_step is required.")
        self.requested_time_step = _positive_real(time_step, "time_step")
        duration = self.final_time - self.initial_time
        self.n_steps = int(np.ceil(duration / self.requested_time_step))
        self.time_step = duration / self.n_steps
        self.sample_interval = _integer(sample_interval, "sample_interval", 1)

        electronic_r_max = surfaces.internuclear_distance[-1]
        if r_max is None and nodes is None:
            r_max = electronic_r_max
        self.grid = make_radial_grid(
            r_max=r_max,
            nodes=nodes,
            n_elements=n_elements,
            element_size=element_size,
            n_points=n_points,
        )
        if self.grid.r[-1] > electronic_r_max + 1e-12:
            raise ValueError("The radial boundary exceeds the electronic-surface limit.")
        self.r = np.asarray(self.grid.r[1:-1], dtype=float)
        self.radial_weights = np.asarray(self.grid.weights[1:-1], dtype=float)
        self._sqrt_weights = np.sqrt(self.radial_weights)
        self.electronic_energy, self.dipole_matrix = channels.interpolate(self.r)
        if isinstance(surfaces, H2PlusSigmaChannels):
            self.transition_dipole = self.dipole_matrix[:, 0, 1, 2]
        orbitals = channels.electronic_orbitals
        if (self.radial_kinetic != "uncoupled" or self.rotational) and orbitals is None:
            raise ValueError(
                "dboc, full_radial, and rotational require electronic orbitals "
                "at the active radial nodes. "
                "Compute the channels with include_orbitals=True."
            )
        self.electronic_orbitals = None if orbitals is None else orbitals.on_grid(self.r)
        self.cap_potential = evaluate_radial_cap(cap, self.r, self.grid.r[-1])
        self.reduced_mass = (
            reduced_mass(("H-1", "H-1"), units="electron_mass", mass_kind="nuclear")
            if reduced_mass_override is None
            else _positive_real(reduced_mass_override, "reduced_mass_override")
        )

        self.j_max = _integer(j_max, "j_max")
        angular = build_angular_basis(
            self.j_max, self.lambda_values, channels.inversion_parity
        )
        self.j = angular.j
        self.electronic_channel = angular.electronic_channel
        self._angular_alignment = angular.cos2
        self._dipole_operator = self._make_dipole_operator(angular)
        # The lab dipole is real symmetric, so the maximum row sum bounds its 2-norm.
        self._dipole_norm = float(np.max(abs(self._dipole_operator).sum(axis=1)))

        field_free = self._prepare_field_free(angular, channels.inversion_parity)
        self.propagator = SplitCrankNicolson(
            field_free,
            state_shape=self.initial_state.shape if self._coupled_field_free else None,
            time_step=self.time_step,
            field=self.electric_field,
            interaction=self._interaction,
            interaction_bound=lambda field: abs(field) * self._dipole_norm,
            **dict(integrator_options or {}),
        )

    def _prepare_field_free(self, angular, inversion_parity):
        """Build the zero-field Hamiltonian and its unabsorbed J=0 ground state."""
        n_r = len(self.r)
        diagonal = np.arange(n_r)
        radial = radial_kinetic_matrix(self.grid, self.reduced_mass)
        if self.radial_kinetic != "uncoupled":
            radial = project_radial_kinetic(
                radial, self.electronic_orbitals, self.lambda_values, inversion_parity,
                full_radial=self.full_radial,
            )

        angular_kinetic = self.j * (self.j + 1) - angular.lambda_values**2
        centrifugal = angular_kinetic[:, None] / (2 * self.reduced_mass * self.r**2)
        potential = self.electronic_energy[:, self.electronic_channel].T + centrifugal
        n_j0 = np.count_nonzero(self.j == 0)
        self.initial_state = np.zeros((len(self.j), n_r), dtype=complex)

        if self._coupled_field_free:
            if self.full_radial:
                # Each J selects a subset of the electronic channels in row order.
                blocks = []
                for j in np.unique(self.j):
                    channels = self.electronic_channel[self.j == j]
                    indices = (n_r * channels[:, None] + diagonal).ravel()
                    blocks.append(radial[indices, :][:, indices])
            elif self.dboc:
                by_channel = [csr_matrix(block) for block in radial]
                blocks = [by_channel[channel] for channel in self.electronic_channel]
            else:
                blocks = [csr_matrix(radial)] * len(self.j)
            self.field_free_matrix = block_diag(blocks, format="csr") + diags(
                potential.ravel(), format="csr"
            )
            if self.rotational:
                l_perp_squared, k_y = project_rotational_electronic(
                    self.electronic_orbitals, self.lambda_values, inversion_parity
                )
                radial_scale = 1 / (2 * self.reduced_mass * self.r**2)
                self.field_free_matrix += rotational_kinetic_operator(
                    angular, l_perp_squared, k_y, radial_scale
                )
            ground_size = n_j0 * n_r
            j0 = self.field_free_matrix[:ground_size, :ground_size].toarray()
            energies, eigenvectors = eigh(j0, subset_by_index=(0, 0))
            self.initial_energy = float(energies[0])
            self.initial_state[:n_j0] = eigenvectors[:, 0].reshape(n_j0, n_r)
            if self.cap_potential is None:
                return self.field_free_matrix
            return self.field_free_matrix + diags(
                np.tile(self.cap_potential, len(self.j)), format="csr"
            )

        if self.dboc:
            blocks = radial[self.electronic_channel]
        else:
            blocks = np.broadcast_to(radial, (len(self.j), n_r, n_r)).copy()
        blocks[:, diagonal, diagonal] += potential
        self.field_free_blocks = blocks

        ground_blocks = blocks[:n_j0] if self.dboc else blocks[:1]
        energies, eigenvectors = eigh(ground_blocks, subset_by_index=(0, 0))
        ground_row = np.argmin(energies[:, 0])
        self.initial_energy = float(energies[ground_row, 0])
        self.initial_state[ground_row] = eigenvectors[ground_row, :, 0]

        if self.cap_potential is None:
            return blocks
        blocks = blocks.astype(complex)
        blocks[:, diagonal, diagonal] += self.cap_potential
        return blocks

    def electric_field(self, time):
        """Return the summed real length-gauge electric field."""
        value = np.asarray(sum(np.asarray(field(time)) for field in self.fields))
        return _finite_real(value.item() if value.ndim == 0 else value, "electric field")

    def _make_dipole_operator(self, angular):
        """Assemble the lab dipole, which couples rows only at the same radius."""
        radial_size = len(self.r)
        radial_indices = np.arange(radial_size)
        size = len(self.j) * radial_size
        operator = csr_matrix((size, size), dtype=float)
        for axis, matrix in ((0, angular.dipole_x), (2, angular.dipole_z)):
            entries = matrix.tocoo()
            target = self.electronic_channel[entries.row]
            source = self.electronic_channel[entries.col]
            dipoles = self.dipole_matrix[:, target, source, axis].T
            values = entries.data[:, None] * dipoles
            rows = entries.row[:, None] * radial_size + radial_indices
            columns = entries.col[:, None] * radial_size + radial_indices
            operator += csr_matrix(
                (values.ravel(), (rows.ravel(), columns.ravel())), shape=(size, size)
            )
        return operator

    def _apply_dipole(self, state):
        return (self._dipole_operator @ state.ravel()).reshape(state.shape)

    def _interaction(self, state, field):
        return -field * self._apply_dipole(state)

    def _snapshot_steps(self, snapshot_times):
        steps = set()
        for value in snapshot_times:
            time = _finite_real(value, "snapshot time")
            position = (time - self.initial_time) / self.time_step
            tolerance = min(
                0.25, max(1e-9, 8 * np.finfo(float).eps * abs(time) / self.time_step)
            )
            if (
                not -tolerance <= position <= self.n_steps + tolerance
                or abs(position - round(position)) > tolerance
            ):
                raise ValueError(
                    f"Snapshot time {time:.12g} is not on the propagation time grid."
                )
            steps.add(round(position))
        return steps

    def run(self, *, snapshot_times=(), progress=False) -> BornHuangResult:
        """Propagate and sample the wavepacket, including any requested grid times."""
        state = self.initial_state.copy()
        snapshot_steps = self._snapshot_steps(snapshot_times)
        sampled_steps = set(range(0, self.n_steps + 1, self.sample_interval))
        sampled_steps.add(self.n_steps)
        recorded_steps = sampled_steps | snapshot_steps
        snapshots = []
        samples = []
        radial_grid = self.r.copy()
        j = self.j.copy()
        electronic_channel = self.electronic_channel.copy()

        def record(step, diagnostics):
            time = self.initial_time + step * self.time_step
            if step in snapshot_steps:
                snapshots.append(
                    BornHuangSnapshot(
                        time,
                        state / self._sqrt_weights,
                        radial_grid,
                        j,
                        electronic_channel,
                        state_labels=self.state_labels,
                        lambda_values=self.lambda_values,
                    )
                )
            if step in sampled_steps:
                probability = np.abs(state) ** 2
                radial_mass = probability.sum(axis=0)
                populations = np.bincount(
                    electronic_channel,
                    weights=probability.sum(axis=1),
                    minlength=len(self.state_labels),
                )
                samples.append(
                    (
                        time,
                        self.electric_field(time),
                        populations,
                        np.dot(self.r, radial_mass),
                        np.vdot(state, self._angular_alignment @ state).real,
                        np.vdot(state, self._apply_dipole(state)).real,
                        radial_mass / self.radial_weights,
                        diagnostics.iterations,
                        diagnostics.residual_norm,
                        diagnostics.method,
                    )
                )

        record(0, StepDiagnostics("initial", 0, 0.0))
        iterator = range(self.n_steps)
        if progress:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, desc="Born–Huang")
        for step in iterator:
            time = self.initial_time + step * self.time_step
            state, diagnostics = self.propagator.step(state, time)
            if step + 1 in recorded_steps:
                record(step + 1, diagnostics)

        data = tuple(map(np.asarray, zip(*samples)))
        times, field, populations, mean_r, alignment, dipole = data[:6]
        radial_probability, iterations, residuals, methods = data[6:]
        return BornHuangResult(
            times=times,
            electric_field=field,
            norms=populations.sum(axis=1),
            electronic_populations=populations,
            expectation_r=mean_r,
            expectation_cos_theta_squared=alignment,
            electronic_dipole=dipole,
            radial_probability=radial_probability,
            solver_iterations=iterations,
            residual_norms=residuals,
            solver_methods=methods,
            final_state=state / self._sqrt_weights,
            radial_grid=radial_grid,
            radial_weights=self.radial_weights.copy(),
            j=j,
            electronic_channel=electronic_channel,
            time_step=self.time_step,
            n_steps=self.n_steps,
            snapshots=tuple(snapshots),
            electronic_orbitals=self.electronic_orbitals,
            state_labels=self.state_labels,
            lambda_values=self.lambda_values,
            radial_kinetic=self.radial_kinetic,
            rotational=self.rotational,
        )
