"""Compare two H2+ Born–Huang channels with full-SOS vibrational rotors."""

import argparse
from pathlib import Path

import numpy as np
from electromagnetic_fields.dipole_fields import SineSquareLaser, TrigonometricGaussianLaser
from scipy.constants import physical_constants

from born_oppenheimer_dynamics import (
    BornHuangDiatomic,
    VibrationalRotorDiatomic,
    compute_h2plus_gto,
    compute_h2plus_gto_sigma_channels,
)


AU_TO_FS = physical_constants["atomic unit of time"][0] * 1e15
ROTOR_LABELS = {"static": "Static full-SOS rotor", "dynamic": "Dynamic full-SOS rotor"}


def plot_alignment_comparison(
    explicit, effective, pulse_end, path, *, peak_field, rotor_label="Matched vib-rotor"
):
    """Save the alignment curves and signed difference on a common time axis."""
    from matplotlib import pyplot as plt

    np.testing.assert_array_equal(explicit.times, effective.times)
    time_fs = explicit.times * AU_TO_FS
    pulse_end_fs = pulse_end * AU_TO_FS
    explicit_alignment = explicit.expectation_cos_theta_squared
    effective_alignment = effective.expectation_cos_theta_squared
    difference = explicit_alignment - effective_alignment

    figure, (alignment, residual) = plt.subplots(
        2, 1, sharex=True, figsize=(8.5, 5.4), height_ratios=(2, 1), layout="constrained"
    )
    figure.suptitle(rf"$\mathrm{{H}}_2^+$ alignment at 800 nm ($E_0={peak_field:g}$ a.u.)")
    alignment.plot(time_fs, explicit_alignment, lw=2.2, label="Two-channel Born–Huang")
    alignment.plot(time_fs, effective_alignment, "--", lw=1.4, label=rotor_label)
    alignment.set_ylabel(r"$\langle\cos^2\theta\rangle$")
    alignment.ticklabel_format(axis="y", style="plain", useOffset=False)
    residual.axhline(0, color="0.55", lw=0.9)
    maximum_difference = np.max(np.abs(difference))
    exponent = int(np.floor(np.log10(maximum_difference))) if maximum_difference else 0
    residual.plot(time_fs, difference / 10.0**exponent, color="tab:purple", lw=1.3)
    residual.set_title("Born–Huang minus vib-rotor", loc="left", fontsize=10)
    residual.set_ylabel(rf"Difference ($10^{{{exponent}}}$)" if exponent else "Difference")
    residual.set_xlabel("Time (fs)")
    for axis in (alignment, residual):
        axis.axvspan(0, pulse_end_fs, color="0.9", zorder=0)
        axis.axvline(pulse_end_fs, color="0.5", lw=0.9, ls=":", label="Pulse end")
        axis.grid(axis="y", color="0.88", lw=0.6)
    alignment.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, frameon=False
    )
    residual.set_xlim(time_fs[0], time_fs[-1])
    figure.savefig(path, dpi=200)
    plt.close(figure)


def run_full_sos_rotors(
    *, basis, radial_grid, omega, response, grid_options, j_max,
    propagation_options, snapshot_times, output_dir, sample_dressing=False, progress=False,
):
    """Compute full finite-basis response tensors and propagate selected rotor references."""
    frequencies = {}
    if response in ("static", "both"):
        frequencies["static"] = 0.0
    if response in ("dynamic", "both"):
        frequencies["dynamic"] = omega
    data = compute_h2plus_gto(
        basis=basis,
        radial_grid=radial_grid,
        frequencies=tuple(frequencies.values()),
        include_transitions=sample_dressing,
        progress=progress,
    )
    data.save(output_dir / "full_sos_electronic_data.npz")
    results = {}
    for mode, frequency in frequencies.items():
        result = VibrationalRotorDiatomic(
            ("H-1", "H-1"),
            data.to_diatomic_surfaces(frequency=frequency),
            **grid_options,
            l_max=j_max,
            **propagation_options,
        ).run(sample_dressing=sample_dressing, snapshot_times=snapshot_times, progress=progress)
        result.save(output_dir / f"effective_rotor_{mode}.npz")
        results[mode] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Directory for the results and alignment plot."
    )
    parser.add_argument(
        "--basis", default="cc-pVDZ", help="Electronic basis set (default: cc-pVDZ)."
    )
    parser.add_argument(
        "--alignment-pulse", action="store_true",
        help="Use the trigonometric Gaussian alignment pulse from the H2+ rotor examples.",
    )
    parser.add_argument(
        "--field-free-fs", type=float,
        help="Override the field-free duration (600 fs or three pulse durations).",
    )
    parser.add_argument(
        "--rotor-response", choices=("static", "dynamic", "both"), default="both",
        help="Full-SOS rotor references to calculate (default: both).",
    )
    args = parser.parse_args()
    if args.field_free_fs is not None and (
        not np.isfinite(args.field_free_fs) or args.field_free_fs < 0
    ):
        parser.error("--field-free-fs must be finite and nonnegative.")
    suffix = "_alignment" if args.alignment_pulse else ""
    output_dir = args.output_dir or Path("workspace") / f"h2plus_born_huang_full_sos{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep the radial box below the 800 nm crossing for the effective comparison.
    omega = 0.057  # a.u., approximately 800 nm
    grid_options = dict(r_max=4.0, element_size=1.0, n_points=(5, 9, 9, 9))
    grid = BornHuangDiatomic.make_radial_grid(**grid_options)
    data = compute_h2plus_gto_sigma_channels(
        basis=args.basis, radial_grid=grid.r[1:]
    )
    if args.alignment_pulse:
        pulse = TrigonometricGaussianLaser(
            E0=0.058, omega=omega, phase=0.0, sigma=745.0, n=2, gauge="length"
        )
        j_max = 12
        pulse_steps = int(np.ceil(pulse.t_end / 0.25))
    else:
        pulse = SineSquareLaser(
            E0=0.005, omega=omega, ncycles=8, phase=np.pi / 2, gauge="length"
        )
        j_max = 7
        pulse_steps = 4096
    pulse_end = pulse.time_support[1]
    time_step = pulse_end / pulse_steps
    if args.alignment_pulse and args.field_free_fs is None:
        field_free_steps = 3 * pulse_steps
    else:
        field_free_fs = 600.0 if args.field_free_fs is None else args.field_free_fs
        field_free_steps = int(np.ceil(field_free_fs / (time_step * AU_TO_FS)))
    final_time = (pulse_steps + field_free_steps) * time_step
    propagation_options = dict(
        fields=pulse,
        time_step=np.nextafter(time_step, np.inf),
        final_time=final_time,
        sample_interval=16,
    )
    snapshot_times = (0.0, pulse_end / 2, pulse_end, final_time)

    explicit = BornHuangDiatomic(
        data, **grid_options, j_max=j_max, **propagation_options
    ).run(snapshot_times=snapshot_times)
    explicit.save(output_dir / "explicit_channels.npz")

    reference_results = run_full_sos_rotors(
        basis=args.basis,
        radial_grid=grid.r[1:],
        omega=omega,
        response=args.rotor_response,
        grid_options=grid_options,
        j_max=j_max,
        propagation_options=propagation_options,
        snapshot_times=snapshot_times,
        output_dir=output_dir,
        sample_dressing=True,
    )

    excited = explicit.electronic_populations[:, 1]
    print(f"Peak 2p sigma_u population: {np.max(excited):.6e}")
    pulse_end_state = explicit.snapshots[2].nuclear_state[explicit.electronic_channel == 1]
    pulse_end_population = np.sum(np.abs(pulse_end_state) ** 2 * explicit.radial_weights)
    print(f"2p sigma_u population at pulse end: {pulse_end_population:.6e}")
    for mode, effective in reference_results.items():
        plot_alignment_comparison(
            explicit, effective, pulse_end, output_dir / f"alignment_comparison_{mode}.png",
            peak_field=pulse.E0, rotor_label=ROTOR_LABELS[mode],
        )
        difference = (
            explicit.expectation_cos_theta_squared - effective.expectation_cos_theta_squared
        )
        print(f"Maximum absolute alignment difference ({mode}): {np.max(np.abs(difference)):.6e}")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
