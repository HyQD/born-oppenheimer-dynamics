"""Length-gauge Born–Huang channel dynamics for H2+."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.sparse import csr_matrix, diags

from .._diatomic_grid import (
    _finite_real,
    _integer,
    _positive_real,
    evaluate_radial_cap,
    make_radial_grid,
)
from .._propagator import SplitCrankNicolson, StepDiagnostics
from ..electronic_structure import H2PlusSigmaChannels
from ._field_free import as_electronic_channels, build_field_free_hamiltonian
from .angular import build_angular_operators
from .result import BornHuangResult, BornHuangSnapshot
from .stationary_states import (
    BornHuangStateLabel,
    BornHuangStationaryState,
    _solve_j_block,
)

__all__ = ["BornHuangDiatomic"]


def _same_basis_array(first, second):
    return np.shape(first) == np.shape(second) and np.allclose(
        first, second, rtol=0, atol=1e-12
    )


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
    and in the length gauge. ``initial_state`` defaults to ``"groundstate"``,
    the lowest J=0 eigenstate of the field-free Hamiltonian. A
    ``BornHuangStateLabel`` selects an eigenstate by J and zero-based energy
    rank. A ``BornHuangStationaryState`` reuses an eigenstate on the same
    radial grid and in the same electronic basis. An array supplies unweighted
    reduced amplitudes in the calculation's ``(j, electronic_channel)`` row
    order, with columns along the active radial grid. Supplied wavefunctions
    are normalized and their ``initial_energy`` is the field-free expectation
    value. Absorption is added for propagation after initial-state preparation.

    Each internal row is a pair (J, electronic channel) in the M=0,
    exchange-even and reflection-even sector. The quadrature-weighted reduced
    radial amplitudes evolve with the full retained electronic dipole matrix.
    The centrifugal term uses J(J+1) minus the squared electronic projection.
    ``dboc=True`` includes all electronic-channel-diagonal kinetic corrections:
    the same-channel radial overlap projection and the diagonal transverse
    electronic angular momentum. Independently, ``non_adiabatic=True`` adds
    off-diagonal radial and rotational couplings, including the Coriolis
    terms. Either option requires stored electronic orbitals at the active
    radial nodes.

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
        initial_state="groundstate",
        fields=None,
        cap=None,
        dboc=False,
        non_adiabatic=False,
        reduced_mass_override=None,
        initial_time=0.0,
        final_time=None,
        time_step=None,
        integrator_options=None,
        sample_interval=1,
    ):
        channels = as_electronic_channels(surfaces)
        self.surfaces = surfaces
        self.state_labels = channels.state_labels
        self.lambda_values = tuple(channels.lambda_values.tolist())
        for name, value in (
            ("dboc", dboc), ("non_adiabatic", non_adiabatic),
        ):
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be a boolean.")
        self.dboc = bool(dboc)
        self.non_adiabatic = bool(non_adiabatic)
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

        self.j_max = _integer(j_max, "j_max")
        field_free = build_field_free_hamiltonian(
            channels,
            np.arange(self.j_max + 1),
            r_max=r_max,
            nodes=nodes,
            n_elements=n_elements,
            element_size=element_size,
            n_points=n_points,
            dboc=self.dboc,
            non_adiabatic=self.non_adiabatic,
            reduced_mass_override=reduced_mass_override,
        )
        self.grid = field_free.grid
        self.r = field_free.r
        self.radial_weights = field_free.radial_weights
        self._sqrt_weights = np.sqrt(self.radial_weights)
        self.electronic_energy = field_free.electronic_energy
        self.dipole_matrix = field_free.dipole_matrix
        self.electronic_orbitals = field_free.electronic_orbitals
        self.reduced_mass = field_free.reduced_mass
        if isinstance(surfaces, H2PlusSigmaChannels):
            self.transition_dipole = self.dipole_matrix[:, 0, 1, 2]

        angular = build_angular_operators(field_free.angular)
        self.j = angular.j
        self.electronic_channel = angular.electronic_channel
        self._angular_alignment = angular.cos2
        self._dipole_operator = self._make_dipole_operator(angular)
        # The lab dipole is real symmetric, so the maximum row sum bounds its 2-norm.
        self._dipole_norm = float(np.max(abs(self._dipole_operator).sum(axis=1)))

        if self.non_adiabatic:
            self.field_free_matrix = field_free.operator
        else:
            self.field_free_blocks = field_free.operator
        self.initial_state, self.initial_energy = self._prepare_initial_state(
            initial_state, field_free.operator, channels
        )
        self.cap_potential = evaluate_radial_cap(cap, self.r, self.grid.r[-1])
        self.propagator = SplitCrankNicolson(
            self._propagation_operator(field_free.operator),
            state_shape=self.initial_state.shape if self.non_adiabatic else None,
            time_step=self.time_step,
            field=self.electric_field,
            interaction=self._interaction,
            interaction_bound=lambda field: abs(field) * self._dipole_norm,
            **dict(integrator_options or {}),
        )

    def _prepare_initial_state(self, initial_state, operator, channels):
        if initial_state is None:
            initial_state = "groundstate"
        if isinstance(initial_state, str):
            if initial_state != "groundstate":
                raise ValueError("initial_state string must be 'groundstate'.")
            initial_state = BornHuangStateLabel(j=0, level=0)
        if isinstance(initial_state, BornHuangStateLabel):
            return self._initial_eigenstate(initial_state, operator)
        if isinstance(initial_state, BornHuangStationaryState):
            initial_state = self._embed_stationary_state(initial_state, channels)

        state = self._weighted_wavepacket(initial_state)
        if self.non_adiabatic:
            h_state = (operator @ state.ravel()).reshape(state.shape)
        else:
            h_state = (operator @ state[..., None])[..., 0]
        return state, float(np.vdot(state, h_state).real)

    def _initial_eigenstate(self, label, operator):
        """Solve only the field-free J block containing the selected level."""
        rows = self._initial_rows(label.j)
        n_r = len(self.r)
        dimension = len(rows) * n_r
        if label.level >= dimension:
            raise ValueError(
                f"Initial level {label.level} exceeds the J={label.j} basis "
                f"of {dimension} states."
            )

        if label.j == label.level == 0 and not (self.dboc or self.non_adiabatic):
            # All J=0 rows share the same kinetic operator, and the first
            # electronic potential is pointwise below the other curves.
            rows = rows[:1]
        energies, weighted = _solve_j_block(
            operator, rows, n_r, label.level + 1, coupled=self.non_adiabatic
        )
        state = np.zeros((len(self.j), n_r), dtype=complex)
        state[rows] = weighted[label.level]
        return state, float(energies[label.level])

    def _initial_rows(self, j):
        if j > self.j_max:
            raise ValueError(f"Initial J={j} exceeds j_max={self.j_max}.")
        rows = np.flatnonzero(self.j == j)
        if not len(rows):
            raise ValueError(f"No propagation rows are available for initial J={j}.")
        return rows

    def _embed_stationary_state(self, state, channels):
        """Match the stationary basis and place its amplitudes in the J rows."""
        rows = self._initial_rows(state.label.j)
        basis = state.basis
        if not (
            _same_basis_array(basis.radial_grid, self.r)
            and _same_basis_array(basis.radial_weights, self.radial_weights)
        ):
            raise ValueError(
                "The stationary state's radial grid and weights must match dynamics."
            )
        source = basis.channels
        if (
            source.state_labels != channels.state_labels
            or not np.array_equal(source.lambda_values, channels.lambda_values)
            or not np.array_equal(source.inversion_parity, channels.inversion_parity)
        ):
            raise ValueError(
                "The stationary state's electronic channel identities must match dynamics."
            )
        self._validate_electronic_basis(basis)

        source_rows = np.asarray(state.electronic_channel)
        target_channels = self.electronic_channel[rows]
        if (
            source_rows.ndim != 1
            or source_rows.dtype.kind not in "iu"
            or not np.array_equal(np.sort(source_rows), target_channels)
        ):
            raise ValueError("The stationary state's channel rows must match its J block.")
        amplitudes = np.asarray(state.nuclear_state)
        if amplitudes.shape != (len(rows), len(self.r)):
            raise ValueError("The stationary state has incompatible amplitude dimensions.")
        embedded = np.zeros((len(self.j), len(self.r)), dtype=amplitudes.dtype)
        embedded[rows[np.searchsorted(target_channels, source_rows)]] = amplitudes
        return embedded

    def _validate_electronic_basis(self, basis):
        source = basis.electronic_orbitals
        target = self.electronic_orbitals
        if source is None and target is None:
            energies, dipoles = basis.channels.interpolate(basis.radial_grid)
            if not (
                _same_basis_array(energies, self.electronic_energy)
                and _same_basis_array(dipoles, self.dipole_matrix)
            ):
                raise ValueError(
                    "Without stored orbitals, the stationary state's electronic energies "
                    "and signed dipoles must match dynamics."
                )
            return
        if (
            source is None
            or target is None
            or source.basis_text != target.basis_text
            or source.state_labels != target.state_labels
            or not _same_basis_array(
                source.internuclear_distance, target.internuclear_distance
            )
            or not _same_basis_array(source.coefficients, target.coefficients)
        ):
            raise ValueError(
                "The stationary state's electronic orbitals and phases must match dynamics."
            )

    def _weighted_wavepacket(self, amplitudes):
        expected = (len(self.j), len(self.r))
        values = np.asarray(amplitudes)
        if (
            values.shape != expected
            or values.dtype.kind not in "iufc"
            or not np.all(np.isfinite(values))
        ):
            raise ValueError(
                f"initial_state must contain finite amplitudes with shape {expected}."
            )
        values = values.astype(np.result_type(values.dtype, np.float64), copy=False)
        # Scale before taking the norm so the input magnitude can be arbitrary.
        scale = max(np.max(np.abs(values.real)), np.max(np.abs(values.imag)))
        if scale == 0:
            raise ValueError("initial_state cannot be zero.")
        state = np.asarray(values.real / scale + 1j * (values.imag / scale), dtype=complex)
        state *= self._sqrt_weights
        return state / np.linalg.norm(state)

    def _propagation_operator(self, operator):
        """Add the CAP to the operator used by Crank–Nicolson."""
        if self.cap_potential is None:
            return operator
        if self.non_adiabatic:
            return operator + diags(np.tile(self.cap_potential, len(self.j)), format="csr")

        diagonal = np.arange(len(self.r))
        blocks = operator.astype(complex)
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
            dboc=self.dboc,
            non_adiabatic=self.non_adiabatic,
        )
