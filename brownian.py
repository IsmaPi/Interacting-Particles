"""2D overdamped Brownian dynamics of soft Lennard-Jones particles.

This module holds the physics and the integrator. The positions of the
particles always carry the replica index as the leading tensor
dimension, so any position tensor has shape (R, N, 2). The tensor
called pos is the one wrapped into [0, L) and is what the force
kernel actually sees. The tensor called unwrapped accumulates raw
displacements, and it is the one used later on when we compute the
mean-squared displacement.

The natural units we adopt in the code are D0 = epsilon = gamma = 1
and sigma = 2, where sigma is the particle diameter. With this choice
the noise term of the SDE

dr = M F dt + sqrt(2 kB T M) dW,   D0 = kB T M,   M = 1/gamma

reduces to sqrt(2 D0 dt) * xi, with xi drawn from a standard normal
distribution. That is the form that appears in the integrator loop.

The default dtype is float64. The brute-force reference kernel computes
pair displacements with a minimum image convention, and in float32 it
loses meaningful precision when L is large. Keeping everything in
float64 also keeps the drift in unwrapped positions small over the 1e5
steps of a production run.
"""

import math

import torch
from torch import Tensor
from torchmdnet.models.utils import OptimizedDistance


R_CUT_FACTOR = 2.5


def box_length(phi: float, N: int, sigma: float) -> float:
    """Return the side of the square box at area fraction phi for N disks of diameter sigma."""
    a = sigma / 2.0
    return math.sqrt(N * math.pi * a * a / phi)


def initialize_lattice(
    N: int,
    L: float,
    n_replicas: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float64,
    sigma: float = 2.0,
) -> tuple[Tensor, Tensor]:
    """Place N particles on the largest square grid that fits in [0, L)^2.

    The same lattice is used across every replica, and the noise in the
    first few steps is what decorrelates them. The assertion requires
    that the lattice spacing is larger than sigma. That way no particle
    starts inside the repulsive core of the Lennard-Jones potential. A
    particle may of course sit inside the attractive well, where
    sigma < r < 2.5 sigma, but that only gives a mild attraction on the
    first step rather than an explosive kick.
    """
    k = math.ceil(math.sqrt(N))
    spacing = L / k
    assert spacing > sigma, (
        f"Lattice spacing {spacing:.4f} <= sigma {sigma:.4f}. "
        f"The initial configuration would sit inside the LJ repulsive core."
    )

    grid = (torch.arange(k, device=device, dtype=dtype) + 0.5) * spacing
    gx, gy = torch.meshgrid(grid, grid, indexing="xy")
    sites = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)[:N]
    pos = sites.unsqueeze(0).expand(n_replicas, N, 2).contiguous()
    return pos.clone(), pos.clone()


def lj_pair_forces_bruteforce(
    pos: Tensor,
    L: float,
    sigma: float,
    epsilon: float,
    r_cut: float,
) -> Tensor:
    """Compute the full pair-force tensor of the Lennard-Jones interaction.

    This is the brute-force reference implementation, which allocates a
    tensor of shape (R, N, N, 2) where the entry at [..., i, j, :] is
    the force on particle i from particle j. The diagonal is zero. The
    function is used for the Newton third law test and as the ground
    truth against which the neighbor-list path is cross-checked at
    small N.
    """
    sigma2 = sigma * sigma
    r_cut2 = r_cut * r_cut
    r2_floor = (0.1 * sigma) ** 2

    r_ij = pos.unsqueeze(2) - pos.unsqueeze(1)
    r_ij = r_ij - L * torch.round(r_ij / L)
    r2 = (r_ij * r_ij).sum(dim=-1)

    r2.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
    mask = r2 < r_cut2

    r2_safe = torch.clamp(r2, min=r2_floor)
    inv_r2 = sigma2 / r2_safe
    inv_r6 = inv_r2 ** 3
    inv_r12 = inv_r6 * inv_r6
    prefactor = (24.0 * epsilon / r2_safe) * (2.0 * inv_r12 - inv_r6)
    prefactor = torch.where(mask, prefactor, torch.zeros_like(prefactor))

    return prefactor.unsqueeze(-1) * r_ij


def make_neighbors(
    n_replicas: int,
    L: float,
    r_cut: float,
    sigma: float,
    device: torch.device | str,
    dtype: torch.dtype,
    max_num_pairs: int = 1_000_000,
    resize_to_fit: bool = True,
) -> OptimizedDistance:
    """Build an OptimizedDistance neighbor-search module for R replicas.

    The 2D system is embedded in 3D by stacking a z coordinate that is
    always zero. The L_z we pass to the module is set just above
    2 * r_cut, which is the smallest slab thickness that avoids any
    image interaction and keeps the cell grid tiny in z. The box is a
    shared (3, 3) tensor rather than a per-batch (R, 3, 3) one, because
    the "cell" strategy in OptimizedDistance only supports the shared
    form. Replica independence is preserved by the batch vector that we
    pass to the forward call.

    The default values of max_num_pairs and resize_to_fit are the
    ones to use in eager execution. When torch.compile is enabled
    the caller should pass resize_to_fit=False together with a
    positive max_num_pairs, because the compiler needs static shapes.
    """
    L_z = 2.0 * r_cut + 0.1
    box = torch.zeros(3, 3, dtype=dtype, device=device)
    box[0, 0] = L
    box[1, 1] = L
    box[2, 2] = L_z
    return OptimizedDistance(
        cutoff_lower=0.0,
        cutoff_upper=r_cut,
        max_num_pairs=max_num_pairs,
        return_vecs=True,
        loop=False,
        box=box,
        resize_to_fit=resize_to_fit,
        strategy="cell",
    )


def lj_forces(
    nbrs: OptimizedDistance,
    pos: Tensor,
    sigma: float,
    epsilon: float,
) -> Tensor:
    """Return the per-particle Lennard-Jones force using the neighbor kernel.

    The input pos has shape (R, N, 2) and the output has the same
    shape. The function handles both the resize_to_fit=True case,
    where the output tensors are trimmed to the true number of edges,
    and the resize_to_fit=False case, where the tensors are padded
    and the padded entries carry edge_index == -1. The mask on
    edge_index[0] is what makes the scatter safe under padding, which
    is needed when we turn on torch.compile.
    """
    R, N, _ = pos.shape
    zero_z = torch.zeros_like(pos[..., :1])
    pos3 = torch.cat([pos, zero_z], dim=-1).reshape(R * N, 3)
    batch = torch.arange(R, device=pos.device).repeat_interleave(N)

    edge_index, r, dr = nbrs(pos3, batch)

    valid = edge_index[0] >= 0
    senders = torch.where(valid, edge_index[0], torch.zeros_like(edge_index[0]))

    r2 = torch.clamp(r * r, min=(0.1 * sigma) ** 2)
    inv_r2 = (sigma * sigma) / r2
    inv_r6 = inv_r2 ** 3
    inv_r12 = inv_r6 * inv_r6
    prefactor = (24.0 * epsilon / r2) * (2.0 * inv_r12 - inv_r6)

    F_edge = prefactor.unsqueeze(-1) * dr
    F_edge = torch.where(valid.unsqueeze(-1), F_edge, torch.zeros_like(F_edge))

    F_flat = torch.zeros(R * N, 3, dtype=pos.dtype, device=pos.device)
    F_flat.index_add_(0, senders, F_edge)
    return F_flat.view(R, N, 3)[..., :2].contiguous()


def simulate(
    phi: float,
    N: int = 10_000,
    n_replicas: int = 4,
    dt: float = 1e-4,
    n_equil: int = 10_000,
    n_prod: int = 50_000,
    sample_every: int = 50,
    D0: float = 1.0,
    sigma: float = 2.0,
    epsilon: float = 1.0,
    gamma: float = 1.0,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    compile_force: bool = True,
) -> dict:
    """Run one simulation at area fraction phi and return the trajectory.

    When compile_force is True the neighbor kernel is built with
    resize_to_fit=False and the force function is wrapped with
    torch.compile. That path produces much faster steps at large N. A
    compilation failure is not fatal. If it raises, the function falls
    back to the eager version and prints a warning.
    """
    if seed is not None:
        torch.manual_seed(seed)

    device = torch.device(device)
    L = box_length(phi, N, sigma)
    r_cut = R_CUT_FACTOR * sigma

    pos, unwrapped = initialize_lattice(
        N, L, n_replicas, device=device, dtype=dtype, sigma=sigma
    )

    avg_neighbors = 4.0 * (r_cut / sigma) ** 2 * phi
    max_num_pairs = int(max(1024, 4 * n_replicas * N * avg_neighbors))
    nbrs = make_neighbors(
        n_replicas=n_replicas, L=L, r_cut=r_cut, sigma=sigma,
        device=device, dtype=dtype,
        max_num_pairs=max_num_pairs,
        resize_to_fit=not compile_force,
    )

    if compile_force:
        try:
            forces_fn = torch.compile(lj_forces, dynamic=False)
        except Exception as exc:                                # noqa: BLE001
            print(f"torch.compile failed with {exc!r}. Falling back to eager mode.")
            forces_fn = lj_forces
    else:
        forces_fn = lj_forces

    noise_scale = math.sqrt(2.0 * D0 * dt)
    force_scale = dt / gamma

    for _ in range(n_equil):
        F = forces_fn(nbrs, pos, sigma, epsilon)
        dx = force_scale * F + noise_scale * torch.randn_like(pos)
        pos = (pos + dx) % L
        unwrapped = unwrapped + dx

    n_samples = n_prod // sample_every + 1
    traj = torch.empty((n_samples, n_replicas, N, 2), device=device, dtype=dtype)
    t = torch.empty(n_samples, device=device, dtype=dtype)
    traj[0] = unwrapped
    t[0] = 0.0

    sample_idx = 1
    for k in range(1, n_prod + 1):
        F = forces_fn(nbrs, pos, sigma, epsilon)
        dx = force_scale * F + noise_scale * torch.randn_like(pos)
        pos = (pos + dx) % L
        unwrapped = unwrapped + dx
        if k % sample_every == 0:
            traj[sample_idx] = unwrapped
            t[sample_idx] = k * dt
            sample_idx += 1

    return {"phi": phi, "L": L, "t": t, "unwrapped": traj}
