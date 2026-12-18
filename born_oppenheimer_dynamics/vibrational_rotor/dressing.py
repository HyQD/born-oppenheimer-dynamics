"""First-order electronic dressing in a real, linearly polarized field."""

from __future__ import annotations

from copy import copy
from numbers import Real

import numpy as np

from ..electronic_structure import ElectronicTransitions


def _laser_types():
    from electromagnetic_fields.dipole_fields import laser_pulses, ramped_wave

    return (
        laser_pulses.GaussianLaser,
        laser_pulses.SineSquareLaser,
        laser_pulses.TrigonometricGaussianLaser,
        ramped_wave.AdiabaticLaser,
    )


def _nonnegative_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite non-negative real scalar.")
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative real scalar.")
    return float(value)


def _laser_quadrature(field):
    """Get the phasor's imaginary part from the pulse at phase + pi/2."""
    quadrature = copy(field)
    phase = field.phase
    if callable(phase):
        quadrature.phase = lambda delay: phase(delay) + np.pi / 2
    else:
        quadrature.phase = phase + np.pi / 2
    # Call the electric-field method directly. Older laser releases cache a
    # bound method in __call__, and a shallow copy retains that original method.
    return getattr(quadrature, "electric_field", quadrature)


class ElectronicDressing:
    """Sample Eq. (5.13) using one carrier frequency (atomic units).

    The sampler returned by :meth:`prepare` gives ``c_n = -S^(1)_{n0}``
    in shape ``(electronic_state, radial_point, body_fixed_axis)``. Contract
    the last axis with the lab polarization expressed in the molecular
    frame to get the coefficient at a specified orientation.

    For dynamic dressing, known laser classes supply the rotating phasor.
    A custom ``complex_envelope(t)`` must satisfy
    ``E(t) = Re(complex_envelope(t) * exp(-1j * frequency * t))`` for the
    total real electric field. The static response uses the instantaneous
    real field. The field is assumed off-resonant, weak, and to have a
    slowly varying envelope for the dynamic approximation.
    """

    def __init__(
        self,
        transitions,
        *,
        frequency,
        complex_envelope=None,
        resonance_atol=1e-8,
        resonance_rtol=1e-6,
        transition_strength_threshold=1e-12,
    ):
        if not isinstance(transitions, ElectronicTransitions):
            raise TypeError("transitions must be an ElectronicTransitions instance.")
        self.transitions = transitions
        self.frequency = _nonnegative_real(frequency, "frequency")
        if complex_envelope is not None:
            if not callable(complex_envelope):
                raise TypeError("complex_envelope must be callable or None.")
            if self.frequency == 0:
                raise ValueError("Static dressing does not use a complex envelope.")
        self.complex_envelope = complex_envelope
        self.resonance_atol = _nonnegative_real(resonance_atol, "resonance_atol")
        self.resonance_rtol = _nonnegative_real(resonance_rtol, "resonance_rtol")
        self.transition_strength_threshold = _nonnegative_real(
            transition_strength_threshold, "transition_strength_threshold"
        )

    def _phasor(self, fields, electric_field):
        laser_types = _laser_types()
        for field in fields:
            if type(field) not in laser_types:
                if self.complex_envelope is None:
                    raise ValueError(
                        "Dynamic dressing for a custom field requires complex_envelope."
                    )
                continue
            if not np.isclose(field.omega, self.frequency, rtol=1e-12, atol=1e-14):
                raise ValueError(
                    f"Pulse carrier {field.omega:.12g} does not match the "
                    f"polarizability frequency {self.frequency:.12g}."
                )

        if self.complex_envelope is None:
            quadratures = tuple(_laser_quadrature(field) for field in fields)

            def laser_phasor(time):
                imaginary = sum(quadrature(time) for quadrature in quadratures)
                return electric_field(time) + 1j * imaginary

            return laser_phasor

        def custom_phasor(time):
            envelope = np.asarray(self.complex_envelope(time))
            if (
                envelope.ndim != 0
                or envelope.dtype.kind not in "iufc"
                or not np.isfinite(envelope)
            ):
                raise ValueError("complex_envelope must return a finite scalar.")
            phasor = complex(envelope) * np.exp(-1j * self.frequency * time)
            if not np.isclose(
                phasor.real,
                electric_field(time),
                rtol=1e-10,
                atol=64 * np.finfo(float).eps * abs(phasor),
            ):
                raise ValueError(
                    "The complex envelope does not reproduce the real electric "
                    f"field at t={time:.12g}."
                )
            return phasor

        return custom_phasor

    def _singular(self, gaps):
        return np.abs(gaps - self.frequency) <= (
            self.resonance_atol
            + self.resonance_rtol * np.maximum(gaps, self.frequency)
        )

    def _raise_on_resonance(self, transitions, *, nodewise=False):
        radii = transitions.internuclear_distance
        gaps = transitions.excitation_energies
        dipoles = transitions.transition_dipoles
        allowed = np.any(
            np.abs(dipoles) ** 2 > self.transition_strength_threshold, axis=-1
        )

        def raise_at(radius, state):
            label = transitions.state_labels[state]
            raise ValueError(
                f"Electronic dressing is resonant with transition {label!r} "
                f"at R={radius:.12g} bohr (omega={self.frequency:.12g})."
            )

        resonant = np.argwhere(self._singular(gaps) & allowed)
        if resonant.size:
            radial_index, state = resonant[0]
            raise_at(radii[radial_index], state)
        if nodewise:
            return

        # The tabulated gaps and dipoles are interpolated linearly. Check for
        # a dipole-allowed pole in between samples as well as at the nodes.
        detuning = gaps - self.frequency
        left, right = detuning[:-1], detuning[1:]
        changes_sign = ((left < 0) & (right > 0)) | ((left > 0) & (right < 0))
        row, state = np.nonzero(changes_sign)
        if row.size:
            fraction = -left[row, state] / (right[row, state] - left[row, state])
            crossing_dipoles = (
                (1 - fraction[:, None]) * dipoles[row, state]
                + fraction[:, None] * dipoles[row + 1, state]
            )
            active = np.flatnonzero(
                np.any(
                    np.abs(crossing_dipoles) ** 2
                    > self.transition_strength_threshold,
                    axis=-1,
                )
            )
            if active.size:
                i = active[0]
                j = row[i]
                raise_at(radii[j] + fraction[i] * (radii[j + 1] - radii[j]), state[i])

    def prepare(self, radial_grid, fields, electric_field, *, nodewise=False):
        """Interpolate transition data and return a scalar-time sampler.

        ``nodewise=True`` restricts the resonance check to the supplied radial
        nodes for an undamped, fixed-grid diagnostic.
        """
        if not isinstance(nodewise, (bool, np.bool_)):
            raise TypeError("nodewise must be a boolean.")
        tabulated = self.transitions
        sampled = tabulated.on_grid(radial_grid)
        gaps = sampled.excitation_energies.T
        dipoles = sampled.transition_dipoles.transpose(1, 0, 2)
        if not fields:
            if self.complex_envelope is not None:
                raise ValueError("complex_envelope requires a real electric field.")
            return lambda time: np.zeros(dipoles.shape, dtype=complex)

        if nodewise:
            self._raise_on_resonance(sampled, nodewise=True)
        else:
            radii = tabulated.internuclear_distance
            inner = (radii > radial_grid[0]) & (radii < radial_grid[-1])
            checked_radii = np.union1d(radial_grid, radii[inner])
            self._raise_on_resonance(tabulated.on_grid(checked_radii))

        regular = ~self._singular(gaps)
        if self.frequency == 0:
            static = np.divide(
                dipoles,
                gaps[..., None],
                out=np.zeros_like(dipoles),
                where=regular[..., None],
            )
            return lambda time: np.asarray(static * electric_field(time), dtype=complex)

        phasor_at = self._phasor(fields, electric_field)
        rotating = np.divide(
            0.5 * dipoles,
            (gaps - self.frequency)[..., None],
            out=np.zeros_like(dipoles),
            where=regular[..., None],
        )
        counter_rotating = np.where(
            regular[..., None],
            0.5 * dipoles / (gaps + self.frequency)[..., None],
            0.0,
        )

        def sample(time):
            phasor = np.asarray(phasor_at(time))
            if phasor.ndim != 0 or not np.isfinite(phasor):
                raise ValueError("The pulse phasor must be a finite scalar.")
            return rotating * phasor + counter_rotating * phasor.conj()

        return sample
