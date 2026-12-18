"""Check Eq. (5.13), field conventions, and resonance handling."""

import numpy as np
import pytest
from electromagnetic_fields.dipole_fields import (
    AdiabaticField,
    GaussianLaser,
    SineSquareLaser,
    TrigonometricGaussianLaser,
)

from born_oppenheimer_dynamics.electronic_structure import ElectronicTransitions
from born_oppenheimer_dynamics.vibrational_rotor.dressing import ElectronicDressing


R = np.asarray([1.0, 2.0, 3.0])
OMEGA = 0.1


def transitions(gaps=(0.4, 0.4, 0.4), dipole=(1.0, -2.0, 0.5)):
    return ElectronicTransitions(
        internuclear_distance=R,
        excitation_energies=np.asarray(gaps)[:, None],
        transition_dipoles=np.broadcast_to(dipole, (len(R), 1, 3)),
        state_labels=("excited",),
    )


def test_static_uses_the_real_field_in_all_cartesian_components():
    data = transitions()

    def field(time):
        return np.sin(time)

    sample = ElectronicDressing(data, frequency=0).prepare(R, (field,), field)
    expected = field(0.7) * data.transition_dipoles.transpose(1, 0, 2) / 0.4
    np.testing.assert_allclose(sample(0.7), expected)


def test_sine_pulse_has_imaginary_dressing_at_carrier_zero():
    pulse = SineSquareLaser(
        E0=0.02, omega=OMEGA, ncycles=2, gauge="length", t0=4.0
    )
    center = pulse.t0 + pulse.tprime / 2
    data = transitions()
    sample = ElectronicDressing(data, frequency=OMEGA).prepare(R, (pulse,), pulse)
    expected = 0.5j * pulse.E0 * (
        1 / (0.4 - OMEGA) - 1 / (0.4 + OMEGA)
    ) * data.transition_dipoles.transpose(1, 0, 2)
    assert abs(pulse(center)) < 1e-15
    np.testing.assert_allclose(sample(center), expected, atol=1e-16)
    np.testing.assert_array_equal(sample(pulse.t0 - 1), 0)


@pytest.mark.parametrize(
    "pulse",
    [
        AdiabaticField(F_str=0.015, omega=OMEGA, phase=0.4),
        GaussianLaser(E0=0.015, omega=OMEGA, phase=0.4, sigma=45.0, tc=30.0),
        SineSquareLaser(
            E0=0.015, omega=OMEGA, phase=0.4, ncycles=2, gauge="length", t0=7.0
        ),
        TrigonometricGaussianLaser(
            E0=0.015, omega=OMEGA, phase=0.4, sigma=45.0, n=2, tc=45.0
        ),
    ],
)
def test_real_response_matches_dynamic_polarizability(pulse):
    data = transitions()
    sample = ElectronicDressing(data, frequency=OMEGA).prepare(R, (pulse,), pulse)
    dipoles = data.transition_dipoles.transpose(1, 0, 2)
    times = (1.7, 15.0, 75.0, 180.0)
    for time in times:
        expected = 0.4 / (0.4**2 - OMEGA**2) * pulse(time) * dipoles
        np.testing.assert_allclose(sample(time).real, expected, atol=1e-16)
    if isinstance(pulse, (SineSquareLaser, TrigonometricGaussianLaser)):
        start, end = pulse.time_support
        for time in (start - 1, start, end, end + 1):
            np.testing.assert_allclose(sample(time), 0.0, atol=1e-16)


def test_dynamic_dressing_respects_offset_and_carrier_phase():
    pulse = SineSquareLaser(
        E0=0.015, omega=OMEGA, phase=0.4, ncycles=2, gauge="length", t0=7.0
    )
    data = transitions()
    sample = ElectronicDressing(data, frequency=OMEGA).prepare(R, (pulse,), pulse)
    time = 52.0
    delay = time - pulse.t0
    amplitude = pulse.E0 * np.sin(np.pi * delay / pulse.tprime) ** 2
    angle = pulse.omega * delay + pulse.phase
    phasor = 1j * amplitude * np.exp(-1j * angle)
    expected = 0.5 * (phasor / (0.4 - OMEGA) + phasor.conj() / (0.4 + OMEGA))
    np.testing.assert_allclose(
        sample(time), expected * data.transition_dipoles.transpose(1, 0, 2),
    )
    assert pulse.phase == 0.4


def test_custom_envelope_must_reproduce_real_field():
    data = transitions()

    def field(time):
        return 0.02 * np.cos(OMEGA * time)

    dressing = ElectronicDressing(
        data, frequency=OMEGA, complex_envelope=lambda t: 0.02
    )
    sample = dressing.prepare(R, (field,), field)
    assert np.linalg.norm(sample(3.0)) > 0.0

    with pytest.raises(ValueError, match="requires complex_envelope"):
        ElectronicDressing(data, frequency=OMEGA).prepare(R, (field,), field)
    with pytest.raises(ValueError, match="does not reproduce the real electric field"):
        dressing.prepare(R, (field,), lambda t: 0.0)(3.0)


def test_dynamic_rejects_mismatched_carrier():
    pulse = GaussianLaser(E0=0.015, omega=0.2, phase=0.4, sigma=45.0)
    with pytest.raises(ValueError, match="does not match"):
        ElectronicDressing(transitions(), frequency=OMEGA).prepare(R, (pulse,), pulse)


def test_resonance_crossing_between_rotor_nodes_and_field_free_limit():
    data = transitions(gaps=(0.08, 0.12, 0.14))
    pulse = GaussianLaser(E0=0.015, omega=OMEGA, phase=0.4, sigma=45.0)
    dressing = ElectronicDressing(data, frequency=OMEGA)
    with pytest.raises(ValueError, match="resonant.*R=1.5 bohr"):
        dressing.prepare(R[::2], (pulse,), pulse)

    sample = dressing.prepare(R[::2], (pulse,), pulse, nodewise=True)
    time = 4.0
    expected = np.concatenate([
        dressing.prepare(np.array([radius]), (pulse,), pulse)(time)
        for radius in R[::2]
    ], axis=1)
    np.testing.assert_allclose(sample(time), expected)

    resonant = ElectronicDressing(
        transitions(gaps=(OMEGA, 0.12, 0.14)), frequency=OMEGA
    )
    with pytest.raises(ValueError, match="resonant.*R=1 bohr"):
        resonant.prepare(R[::2], (pulse,), pulse, nodewise=True)

    sample = dressing.prepare(R[::2], (), lambda time: 0.0)
    np.testing.assert_array_equal(sample(0.0), np.zeros((1, 2, 3)))


def test_dark_transition_at_resonance_gives_zero_dressing():
    data = transitions(gaps=(OMEGA, OMEGA, OMEGA), dipole=(0.0, 0.0, 0.0))
    pulse = GaussianLaser(E0=0.015, omega=OMEGA, phase=0.4, sigma=45.0)
    sample = ElectronicDressing(data, frequency=OMEGA).prepare(R, (pulse,), pulse)
    np.testing.assert_array_equal(sample(3), np.zeros((1, len(R), 3)))
