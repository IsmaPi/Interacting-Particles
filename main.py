"""Driver script for the phi sweep.

This module runs the simulation at each area fraction, fits the
effective diffusion constant from the tail of the MSD, and produces
the plots and the raw data file that live inside the results/
folder. This is the file which has to be run.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis import compute_msd, fit_Deff
from brownian import simulate


PHIS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
RESULTS_DIR = "results"


def run_sweep(
    phis: tuple[float, ...] = PHIS,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    seed_base: int = 42,
) -> list[dict]:
    """Run the simulation, MSD computation and D_eff fit at each phi.

    Each phi gets its own seed, which is just seed_base + i. That way
    the noise draws are uncorrelated between different values of phi
    and the curve we produce is not accidentally biased by a shared
    random sequence.
    """
    results: list[dict] = []
    for i, phi in enumerate(phis):
        t0 = time.perf_counter()
        res = simulate(phi=phi, seed=seed_base + i, device=device, dtype=dtype)
        msd = compute_msd(res["unwrapped"])
        D_eff, intercept = fit_Deff(res["t"], msd)
        res["msd"] = msd
        res["D_eff"] = D_eff
        res["intercept"] = intercept
        res["wallclock_s"] = time.perf_counter() - t0
        print(
            f"phi = {phi:.2f}  L = {res['L']:.3f}  "
            f"D_eff/D0 = {D_eff:.4f}  intercept = {intercept:.3e}  "
            f"({res['wallclock_s']:.1f} s)"
        )
        results.append(res)
    return results


def plot_msd_curves(results: list[dict], path: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    t_max = max(r["t"][-1].item() for r in results)
    cmap = plt.get_cmap("viridis")
    for i, r in enumerate(results):
        color = cmap(i / max(len(results) - 1, 1))
        t = r["t"].cpu().numpy()
        msd = r["msd"].cpu().numpy()
        ax.loglog(t[1:], msd[1:], label=f"$\\phi = {r['phi']:.2f}$", color=color)
    t_ref = np.logspace(
        np.log10(max(results[0]["t"][1].item(), 1e-4)),
        np.log10(t_max), 100,
    )
    ax.loglog(t_ref, 4.0 * t_ref, "k--", lw=1, label="$4 D_0 t$")
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\langle \Delta r^2 \rangle$")
    ax.set_title("MSD vs time")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_Deff_vs_phi(results: list[dict], path: str) -> None:
    phis = np.array([r["phi"] for r in results])
    Deff = np.array([r["D_eff"] for r in results])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(phis, Deff, "o-", color="C0")
    ax.axhline(1.0, color="gray", lw=0.5, ls="--")
    ax.set_xlabel(r"area fraction $\phi$")
    ax.set_ylabel(r"$D_{\mathrm{eff}} / D_0$")
    ax.set_title(r"$D_{\mathrm{eff}}(\phi)/D_0$")
    ax.set_ylim(0.0, 1.05)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_snapshots(
    results: list[dict],
    path: str,
    phis: tuple[float, ...] = (0.05, 0.50),
    sigma: float = 2.0,
) -> None:
    """Plot wrapped particle positions at the final sampled time.

    The snapshot is of replica zero of each of the chosen phis, with
    each particle drawn as a filled disk of radius sigma/2. This makes
    the density contrast between the dilute and the dense cases
    very clear.
    """
    chosen = [r for r in results if r["phi"] in phis]
    if not chosen:
        return
    fig, axes = plt.subplots(1, len(chosen), figsize=(5 * len(chosen), 5))
    if len(chosen) == 1:
        axes = [axes]
    for ax, r in zip(axes, chosen):
        L = r["L"]
        final = r["unwrapped"][-1, 0].cpu().numpy() % L
        for (x, y) in final:
            ax.add_patch(
                plt.Circle((x, y), sigma / 2,
                           fill=True, facecolor="C0", edgecolor="C0",
                           alpha=0.35, lw=0.5)
            )
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_aspect("equal")
        ax.set_title(f"$\\phi = {r['phi']:.2f}$")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_results(results: list[dict], total_wallclock: float, out_dir: str) -> None:
    """Write the numerical deliverables into the results folder.

    The summary.txt has one row per phi with the
    fitted D_eff and the wallclock cost of that run. The msd_data.npz 
    holds the raw MSD curves and the array of times,
    which is what the plotting code and any downstream analysis read.
    """
    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w") as fh:
        fh.write(f"# total_wallclock_s={total_wallclock:.1f}\n")
        fh.write("# phi, L, D_eff_over_D0, intercept, wallclock_s\n")
        for r in results:
            fh.write(
                f"{r['phi']:.4f}, {r['L']:.4f}, {r['D_eff']:.6f}, "
                f"{r['intercept']:.6e}, {r['wallclock_s']:.2f}\n"
            )

    phis = np.array([r["phi"] for r in results])
    t = results[0]["t"].cpu().numpy()
    msd_per_phi = np.stack([r["msd"].cpu().numpy() for r in results], axis=0)
    Deff_per_phi = np.array([r["D_eff"] for r in results])
    np.savez(
        os.path.join(out_dir, "msd_data.npz"),
        phis=phis, t=t, msd_per_phi=msd_per_phi, Deff_per_phi=Deff_per_phi,
    )


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    t_start = time.perf_counter()
    results = run_sweep(device=device)
    total = time.perf_counter() - t_start
    print(f"\nsweep wallclock: {total:.1f} s")

    plot_msd_curves(results, os.path.join(RESULTS_DIR, "msd_vs_t.png"))
    plot_Deff_vs_phi(results, os.path.join(RESULTS_DIR, "Deff_vs_phi.png"))
    plot_snapshots(results, os.path.join(RESULTS_DIR, "snapshots.png"))
    save_results(results, total, RESULTS_DIR)
    print(f"wrote {RESULTS_DIR}/msd_vs_t.png, Deff_vs_phi.png, snapshots.png, "
          f"summary.txt, msd_data.npz")


if __name__ == "__main__":
    main()
