"""Length-gauge H2+ dynamics in the 1s-sigma-g / 2p-sigma-u subspace."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from matter_field_params import reduced_mass
from scipy.linalg import eigh

from .._diatomic_grid import (
    _finite_real,
    _integer,
    _positive_real,
    evaluate_radial_cap,
    make_radial_grid,
    radial_kinetic_matrix,
)
from .._propagator import SplitCrankNicolson, StepDiagnostics
from .._rotor_angular import rotor_angular_operators
from ..electronic_structure import H2PlusSigmaChannels
from .result import BornHuangResult, BornHuangSnapshot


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
    r"""Propagate the two lowest sigma channels of H2+ explicitly.

    The field-free model uses clamped-nucleus surfaces and the diagonal
    nuclear kinetic operator. The real, laboratory-z-polarized electric field
    couples the channels through ``-E(t) mu_gu(R) cos(theta)``. The initial
    state is the ground vibrational state in the gerade, J=0 channel.

    For this exchange sector, each J has one electronic channel: gerade for
    even J and ungerade for odd J. The internal state has one row per J, with
    M=0 and quadrature-weighted reduced radial amplitudes.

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
        reduced_mass_override=None,
        initial_time=0.0,
        final_time=None,
        time_step=None,
        integrator_options=None,
        sample_interval=1,
    ):
        if not isinstance(surfaces, H2PlusSigmaChannels):
            raise TypeError("surfaces must be an H2PlusSigmaChannels instance.")
        self.surfaces = surfaces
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
        self.electronic_energy, self.transition_dipole = surfaces.interpolate(self.r)
        orbitals = surfaces.electronic_orbitals
        self.electronic_orbitals = None if orbitals is None else orbitals.on_grid(self.r)
        self.cap_potential = evaluate_radial_cap(cap, self.r, self.grid.r[-1])
        self.reduced_mass = (
            reduced_mass(("H-1", "H-1"), units="electron_mass", mass_kind="nuclear")
            if reduced_mass_override is None
            else _positive_real(reduced_mass_override, "reduced_mass_override")
        )

        self.j_max = _integer(j_max, "j_max")
        self.j = np.arange(self.j_max + 1)
        self.electronic_channel = self.j % 2
        angular = rotor_angular_operators(self.j_max, self.j)
        same_channel = self.electronic_channel[:, None] == self.electronic_channel
        self._angular_dipole = np.where(same_channel, 0.0, angular.cos_theta)
        self._angular_alignment = np.where(same_channel, angular.cos_theta_squared, 0.0)
        self._dipole_norm = np.linalg.norm(self._angular_dipole, 2) * np.max(
            np.abs(self.transition_dipole)
        )

        radial_kinetic = radial_kinetic_matrix(self.grid, self.reduced_mass)
        centrifugal = self.j[:, None] * (self.j[:, None] + 1) / (
            2 * self.reduced_mass * self.r**2
        )
        channel_energy = self.electronic_energy[:, self.electronic_channel].T
        diagonal = np.arange(len(self.r))
        self.field_free_blocks = np.broadcast_to(
            radial_kinetic, (len(self.j), len(self.r), len(self.r))
        ).copy()
        self.field_free_blocks[:, diagonal, diagonal] += centrifugal + channel_energy
        energies, eigenvectors = eigh(self.field_free_blocks[0], subset_by_index=(0, 0))
        self.initial_energy = float(energies[0])
        self.initial_state = np.zeros((len(self.j), len(self.r)), dtype=complex)
        self.initial_state[0] = eigenvectors[:, 0]

        blocks = self.field_free_blocks
        if self.cap_potential is not None:
            blocks = blocks.astype(complex)
            blocks[:, diagonal, diagonal] += self.cap_potential
        self.propagator = SplitCrankNicolson(
            blocks,
            time_step=self.time_step,
            field=self.electric_field,
            interaction=self._interaction,
            interaction_bound=lambda field: abs(field) * self._dipole_norm,
            **dict(integrator_options or {}),
        )

    def electric_field(self, time):
        """Return the summed real length-gauge electric field."""
        value = np.asarray(sum(np.asarray(field(time)) for field in self.fields))
        return _finite_real(value.item() if value.ndim == 0 else value, "electric field")

    def _apply_dipole(self, state):
        return self._angular_dipole @ (self.transition_dipole * state)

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
                        time, state / self._sqrt_weights, radial_grid, j, electronic_channel
                    )
                )
            if step in sampled_steps:
                probability = np.abs(state) ** 2
                radial_mass = probability.sum(axis=0)
                populations = np.bincount(
                    electronic_channel, weights=probability.sum(axis=1), minlength=2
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
        )
