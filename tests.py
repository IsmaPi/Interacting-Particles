"""Validation tests for brownian.py.

The script runs a handful of targeted checks that cover the pieces of
the simulator which could go wrong. It should be run before
the phi sweep in main.py, and it returns a non-zero exit code when any
of the tests fail.
"""

import math
import sys

import torch

from analysis import compute_msd, fit_Deff
from brownian import (
    R_CUT_FACTOR,
    box_length,
    initialize_lattice,
    lj_forces,
    lj_pair_forces_bruteforce,
    make_neighbors,
    simulate,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64
PHIS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}{(': ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


# Test 1 verifies that a free particle recovers the Einstein relation
# MSD = 4 D0 t. The test passes when the fitted D_eff sits within 3%
# of the input D0, which is tight enough to catch a broken integrator
# or a broken MSD routine.
def test_free_particle_msd() -> None:
    D0 = 1.0
    res = simulate(
        phi=0.05, N=100, n_replicas=50, dt=1e-3,
        n_equil=0, n_prod=50_000, sample_every=100,
        D0=D0, epsilon=0.0, seed=0, device=DEVICE, dtype=DTYPE,
    )
    msd = compute_msd(res["unwrapped"])
    D_eff, _ = fit_Deff(res["t"], msd, fit_fraction=0.8)
    rel_err = abs(D_eff - D0) / D0
    check(
        "1. free-particle MSD = 4 D0 t",
        rel_err < 0.03,
        f"D_eff/D0 = {D_eff:.4f} (rel err {rel_err*100:.2f}%)",
    )


# Test 2 checks the sign, magnitude and cutoff of the force kernel.
def test_lj_kernel() -> None:
    sigma = 2.0
    epsilon = 1.0
    r_cut = R_CUT_FACTOR * sigma
    L = 100.0

    # Two particles sit at separation r = sigma along the +x axis, with
    # two extra particles placed far away so they never enter the cutoff.
    pos = torch.tensor(
        [[[0.0, 0.0], [sigma, 0.0], [50.0, 50.0], [50.0, 0.0]]],
        dtype=DTYPE, device=DEVICE,
    )
    F_bf = lj_pair_forces_bruteforce(pos, L, sigma, epsilon, r_cut).sum(dim=2)
    F0 = F_bf[0, 0]
    expected_mag = 24.0 * epsilon / sigma

    colinear = abs(F0[1].item()) < 1e-10
    repulsive = F0[0].item() < 0
    right_mag = abs(F0.norm().item() - expected_mag) < 1e-8
    check(
        "2a. LJ force at r=sigma: direction & magnitude",
        colinear and repulsive and right_mag,
        f"F0 = ({F0[0].item():.4f}, {F0[1].item():.4f}), |F| = {F0.norm().item():.4f}, expected {expected_mag:.4f}",
    )

    # The second pair sits at 2.6 sigma, which is just beyond the new
    # cutoff of 2.5 sigma. The force should be exactly zero.
    pos2 = torch.tensor(
        [[[0.0, 0.0], [2.6 * sigma, 0.0]]],
        dtype=DTYPE, device=DEVICE,
    )
    F2 = lj_pair_forces_bruteforce(pos2, L, sigma, epsilon, r_cut).sum(dim=2)
    zero = F2.abs().max().item()
    check(
        "2b. LJ force beyond r_cut is zero",
        zero == 0.0,
        f"max |F| = {zero}",
    )


# Test 3 checks Newton's third law at the level of individual pairs.
# We check the antisymmetry F_ij = -F_ji directly instead of the
# weaker global sum, because the global sum accumulates rounding
# errors that scale with the largest pair force.
def test_newton_third_law() -> None:
    sigma = 2.0
    epsilon = 1.0
    r_cut = R_CUT_FACTOR * sigma
    L = 20.0
    torch.manual_seed(42)
    pos = torch.rand(4, 30, 2, dtype=DTYPE, device=DEVICE) * L
    F_pair = lj_pair_forces_bruteforce(pos, L, sigma, epsilon, r_cut)
    asym = (F_pair + F_pair.transpose(1, 2)).abs().max().item()
    scale = max(F_pair.abs().max().item(), 1.0)
    rel = asym / scale
    check(
        "3. Newton III: pairwise antisymmetry F_ij = -F_ji",
        rel < 1e-12,
        f"max |F_ij + F_ji| / max|F| = {rel:.2e} (abs {asym:.2e}, scale {scale:.2e})",
    )


# Test 4 checks that the unwrapped and wrapped positions stay in a
# consistent relation to each other, and that the MSD from the
# unwrapped trajectory grows beyond L^2, which rules out a hidden
# minimum image wrap inside the MSD path.
def test_unwrapped_consistency() -> None:
    sigma = 2.0
    epsilon = 1.0
    r_cut = R_CUT_FACTOR * sigma
    phi = 0.05
    N = 25
    L = box_length(phi, N, sigma)
    dt = 1e-3
    D0 = 1.0
    torch.manual_seed(7)

    pos, unwrapped = initialize_lattice(N, L, n_replicas=4, device=DEVICE, dtype=DTYPE)
    nbrs = make_neighbors(4, L, r_cut, sigma, DEVICE, DTYPE)
    noise_scale = math.sqrt(2.0 * D0 * dt)

    for _ in range(5_000):
        F = lj_forces(nbrs, pos, sigma, epsilon)
        dx = dt * F + noise_scale * torch.randn_like(pos)
        pos = (pos + dx) % L
        unwrapped = unwrapped + dx

    ratio = (unwrapped - pos) / L
    max_dev = (ratio - torch.round(ratio)).abs().max().item()
    check(
        "4a. (unwrapped - pos) / L is integer",
        max_dev < 1e-8,
        f"max deviation = {max_dev:.2e}",
    )

    # The box is small enough that the free-particle MSD at the end of
    # the trajectory is around 4 D0 tmax = 200, which is safely larger
    # than L^2 = 94.
    res = simulate(
        phi=0.3, N=9, n_replicas=20, dt=1e-3,
        n_equil=0, n_prod=50_000, sample_every=500,
        D0=1.0, epsilon=0.0, seed=1, device=DEVICE, dtype=DTYPE,
    )
    msd = compute_msd(res["unwrapped"])
    msd_max = msd.max().item()
    L2 = res["L"] ** 2
    check(
        "4b. MSD grows past L^2 (no MIC-induced saturation)",
        msd_max > L2,
        f"max MSD = {msd_max:.2f}, L^2 = {L2:.2f}",
    )


# Test 5 makes sure that the initial square lattice is never inside
# the repulsive core of the Lennard-Jones potential, which would
# otherwise produce an enormous kick on the first step.
def test_lattice_no_overlap() -> None:
    sigma = 2.0
    N = 100
    ok = True
    worst = None
    for phi in PHIS:
        L = box_length(phi, N, sigma)
        pos, _ = initialize_lattice(N, L, 1, device=DEVICE, dtype=DTYPE)
        r_ij = pos.unsqueeze(2) - pos.unsqueeze(1)
        r_ij = r_ij - L * torch.round(r_ij / L)
        r2 = (r_ij * r_ij).sum(-1)
        r2.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
        min_r = r2.min().sqrt().item()
        if min_r <= sigma:
            ok = False
        if worst is None or min_r < worst[1]:
            worst = (phi, min_r)
    check(
        "5. Initial lattice: all pair distances > sigma (no core overlap)",
        ok,
        f"tightest: phi = {worst[0]}, min_r = {worst[1]:.4f}, sigma = {sigma}",
    )


# Test 6 checks that the replicas inside a single run actually draw
# independent noise. The two replicas start from the same lattice, and
# after a thousand steps they should have drifted apart.
def test_replica_independence() -> None:
    res = simulate(
        phi=0.10, N=50, n_replicas=4, dt=1e-3,
        n_equil=0, n_prod=1000, sample_every=1000,
        epsilon=0.0, seed=123, device=DEVICE, dtype=DTYPE,
    )
    final = res["unwrapped"][-1]
    diffs = (final.unsqueeze(0) - final.unsqueeze(1)).abs()
    R = final.shape[0]
    off_diag = diffs.clone()
    for r in range(R):
        off_diag[r, r] = 0.0
    max_diff = off_diag.max().item()
    check(
        "6. Replicas diverge within a single run (independent noise)",
        max_diff > 0.1,
        f"max inter-replica coord diff = {max_diff:.3f}",
    )


# Test 7 is the correctness gate for the neighbor kernel. At small N
# we can still afford the brute-force reference, so we run both on the
# same configuration and make sure they return the same per-particle
# force to near machine precision.
def test_neighbor_bruteforce_equivalence() -> None:
    """Run both force kernels on the same random configuration and
    check that the per-particle forces agree to near machine precision.
    """
    sigma = 2.0
    epsilon = 1.0
    r_cut = R_CUT_FACTOR * sigma
    R = 2
    N = 50
    L = 25.0
    torch.manual_seed(2026)
    pos = torch.rand(R, N, 2, dtype=DTYPE, device=DEVICE) * L

    nbrs = make_neighbors(R, L, r_cut, sigma, DEVICE, DTYPE)
    F_nbr = lj_forces(nbrs, pos, sigma, epsilon)
    F_bf = lj_pair_forces_bruteforce(pos, L, sigma, epsilon, r_cut).sum(dim=2)

    diff = (F_nbr - F_bf).abs().max().item()
    scale = max(F_bf.abs().max().item(), 1.0)
    rel = diff / scale
    check(
        "7. Neighbor-list vs brute-force force equivalence",
        rel < 1e-10,
        f"max |dF| / max|F_bf| = {rel:.2e} (abs {diff:.2e}, scale {scale:.2e})",
    )


def main() -> int:
    tests = [
        test_free_particle_msd,
        test_lj_kernel,
        test_newton_third_law,
        test_unwrapped_consistency,
        test_lattice_no_overlap,
        test_replica_independence,
        test_neighbor_bruteforce_equivalence,
    ]
    for fn in tests:
        try:
            fn()
        except Exception as exc:                            # noqa: BLE001
            FAILURES.append(fn.__name__)
            print(f"[FAIL] {fn.__name__}: exception {exc!r}")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S): {', '.join(FAILURES)}")
        return 1
    print("All tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
