"""Drive explicit H2+ Sigma, Pi, and Delta channels with the alignment pulse."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from electromagnetic_fields.dipole_fields import TrigonometricGaussianLaser
from scipy.constants import physical_constants

from born_oppenheimer_dynamics import BornHuangDiatomic
from born_oppenheimer_dynamics.electronic_structure import compute_h2plus_gto_channels

from born_huang_h2plus import ROTOR_LABELS, run_full_sos_rotors


AU_TO_FS = physical_constants["atomic unit of time"][0] * 1e15
GRID_OPTIONS = dict(nodes=(0, 1, 2, 3, 4), n_points=(5, 9, 9, 9))


def _channel_count(value):
    if value == "all":
        return value
    try:
        count = int(value)
    except ValueError:
        count = -1
    if count < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer or 'all'")
    return count


def plot_results(explicit, references, pulse, output):
    """Save raw alignment, excited populations, and norm-drift diagnostics."""
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    time = explicit.times * AU_TO_FS
    pulse_end = pulse.t_end * AU_TO_FS
    fig, (alignment, populations, norm) = plt.subplots(
        3, 1, sharex=True, figsize=(8, 7.5), layout="constrained"
    )
    alignment.plot(time, explicit.expectation_cos_theta_squared, label="Born–Huang")
    norm.semilogy(time, np.abs(explicit.norms - 1), label="Born–Huang")
    for mode, effective in references.items():
        np.testing.assert_array_equal(explicit.times, effective.times)
        linestyle = "--" if mode == "static" else "-."
        alignment.plot(
            time, effective.expectation_cos_theta_squared, linestyle, label=ROTOR_LABELS[mode]
        )
        norm.semilogy(time, np.abs(effective.norms - 1), linestyle)
    for label, population in zip(
        explicit.state_labels[1:], explicit.electronic_populations[:, 1:].T, strict=True
    ):
        populations.plot(time, population, label=label)
    for axis in (alignment, populations, norm):
        axis.axvspan(0, pulse_end, color="0.9", zorder=0)
        axis.axvline(pulse_end, ls=":", color="0.5")
        axis.grid(axis="y", alpha=0.25)
    alignment.set_ylabel(r"$\langle\cos^2\theta\rangle$")
    alignment.legend()
    populations.set_ylabel("Excited-state population")
    if 1 < len(explicit.state_labels) <= 9:
        populations.legend(ncols=2, fontsize="small")
    norm.set_ylabel(r"$|\langle\Psi|\Psi\rangle-1|$")
    norm.set_xlabel("Time (fs)")
    norm.set_xlim(time[0], time[-1])
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for sector, label, default in (
        ("sigma-g", "gerade Sigma", 2),
        ("sigma-u", "ungerade Sigma", 2),
        ("pi-g", "gerade Pi", 1),
        ("pi-u", "ungerade Pi", 1),
        ("delta-g", "gerade Delta", 0),
        ("delta-u", "ungerade Delta", 0),
    ):
        parser.add_argument(
            f"--n-{sector}", type=_channel_count, default=default, metavar="N|all",
            help=f"Number of {label} states or 'all' (default: %(default)s).",
        )
    parser.add_argument("--basis", default="aug-cc-pV5Z")
    parser.add_argument("--j-max", type=int, default=20)
    parser.add_argument("--time-step", type=float, default=0.25, help="Maximum step in a.u.")
    parser.add_argument("--sample-interval", type=int, default=16)
    parser.add_argument(
        "--dboc", action="store_true",
        help="Use channel-diagonal orbital overlaps in the radial kinetic energy.",
    )
    parser.add_argument(
        "--full-radial", action="store_true",
        help="Use all symmetry-allowed radial kinetic couplings, including the DBOC.",
    )
    parser.add_argument(
        "--rotational", action="store_true",
        help="Include the electronic angular kinetic and Coriolis corrections.",
    )
    parser.add_argument(
        "--rotor-response", choices=("static", "dynamic", "both"), default="both",
        help="Full-SOS rotor references to calculate (default: both).",
    )
    parser.add_argument("--no-compare-rotor", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("workspace/h2plus_born_huang_multi_channel_full_sos"),
    )
    args = parser.parse_args()
    if not np.isfinite(args.time_step) or args.time_step <= 0:
        parser.error("--time-step must be positive and finite.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid = BornHuangDiatomic.make_radial_grid(**GRID_OPTIONS)
    data = compute_h2plus_gto_channels(
        basis=args.basis,
        radial_grid=grid.r[1:],
        n_sigma_g=args.n_sigma_g,
        n_sigma_u=args.n_sigma_u,
        n_pi_g=args.n_pi_g,
        n_pi_u=args.n_pi_u,
        n_delta_g=args.n_delta_g,
        n_delta_u=args.n_delta_u,
        include_orbitals=args.dboc or args.full_radial or args.rotational,
    )
    pulse = TrigonometricGaussianLaser(
        E0=0.058, omega=0.057, phase=0.0, sigma=745.0, n=2, gauge="length"
    )
    pulse_steps = int(np.ceil(pulse.t_end / args.time_step))
    time_step = pulse.t_end / pulse_steps
    options = dict(
        fields=pulse,
        time_step=np.nextafter(time_step, np.inf),
        final_time=4 * pulse.t_end,
        sample_interval=args.sample_interval,
    )
    snapshot_times = (0.0, (pulse_steps // 2) * time_step, pulse.t_end, options["final_time"])
    explicit = BornHuangDiatomic(
        data, **GRID_OPTIONS, j_max=args.j_max, dboc=args.dboc,
        full_radial=args.full_radial, rotational=args.rotational, **options,
    ).run(snapshot_times=snapshot_times, progress=True)
    explicit.save(args.output_dir / "explicit_channels.npz")
    print(f"Born–Huang radial kinetic model: {explicit.radial_kinetic}")
    print(f"Born–Huang rotational kinetic correction: {explicit.rotational}")
    lambda_values = np.abs(np.asarray(explicit.lambda_values))
    pi_indices = lambda_values == 1
    pi_population = explicit.electronic_populations[:, pi_indices].sum(axis=1)
    print(f"Peak total Pi population: {np.max(pi_population):.6e}")
    delta_indices = lambda_values == 2
    if np.any(delta_indices):
        delta_population = explicit.electronic_populations[:, delta_indices].sum(axis=1)
        print(f"Peak total Delta population: {np.max(delta_population):.6e}")
    print(f"Maximum Born–Huang norm drift: {np.max(np.abs(explicit.norms - 1)):.6e}")

    references = {}
    if not args.no_compare_rotor:
        references = run_full_sos_rotors(
            basis=args.basis,
            radial_grid=grid.r[1:],
            omega=pulse.omega,
            response=args.rotor_response,
            grid_options=GRID_OPTIONS,
            j_max=args.j_max,
            propagation_options=options,
            snapshot_times=snapshot_times,
            output_dir=args.output_dir,
            progress=True,
        )
    for mode, effective in references.items():
        difference = (
            explicit.expectation_cos_theta_squared - effective.expectation_cos_theta_squared
        )
        print(f"Maximum raw alignment difference ({mode}): {np.max(np.abs(difference)):.6e}")

    plot_results(explicit, references, pulse, args.output_dir / "alignment_and_populations.png")
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
