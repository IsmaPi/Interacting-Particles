# Interacting-Particles

This repository simulates 2D overdamped Brownian dynamics of $N$ soft
particles inside a periodic box. The particles interact through the full
Lennard-Jones potential truncated at $r_c = 2.5\sigma$. The goal is to
measure the effective diffusion constant $D_\mathrm{eff}(\phi)/D_0$ as a
function of the area fraction $\phi$, which is extracted from the
long-time slope of the single-particle mean-squared displacement.

## Model

Particle positions $\mathbf{r}_i \in [0, L)^2$ evolve according to the
overdamped Langevin equation, integrated with the Euler–Maruyama scheme:

$$
\mathrm{d}\mathbf{r}_i = M\,\mathbf{F}_i\,\mathrm{d}t + \sqrt{2 k_B T M}\,\mathrm{d}\mathbf{W}_i,
\qquad D_0 = k_B T \, M,\quad M = 1/\gamma.
$$

With $D_0 = k_B T M$ the discrete step reduces to
$\Delta \mathbf{r} = (\Delta t/\gamma)\,\mathbf{F} + \sqrt{2 D_0 \Delta t}\,\boldsymbol{\xi}$,
which is what the integrator in the code actually does. The pair force
includes both the attractive and the repulsive branch of the
Lennard-Jones potential and is truncated at $r_c = 2.5\sigma$. We keep
the potential unshifted because the force at the cutoff is around
$10^{-3}$ of its value at contact, so the small discontinuity does not
meaningfully perturb the dynamics. The box side $L$ is set from
$\phi = N\pi a^2 / L^2$ with $a = \sigma/2$. Replicas are batched as the
leading tensor dimension so that ensemble averaging is a single
vectorized operation on GPU.

Natural units are $a = 1$, $\gamma = 1$, $\varepsilon = 1$ and $D_0 = 1$,
which gives $\sigma = 2a = 2$.

## Files

| File | Purpose |
|---|---|
| `brownian.py` | Lattice initialization, the Lennard-Jones force kernels, and the Euler–Maruyama integrator |
| `analysis.py` | MSD computation and the linear fit of $D_\mathrm{eff}$ |
| `tests.py` | Seven validation tests, including a neighbor-list versus brute-force equivalence gate |
| `main.py` | The $\phi$ sweep driver. Writes plots and raw data to `results/` |
| `environment.yaml` | Conda environment with PyTorch + CUDA, `torch-geometric`, and `torchmd-net` |

The force kernel has two implementations that are side by side in
`brownian.py`. The first is a brute-force $(R, N, N, 2)$
reference kernel that we use as ground truth for the validation tests.
The second uses `OptimizedDistance` from TorchMD-NET, and the code
builds it with the `"cell"` strategy so that the neighbor search runs
as a cell list rather than an all-pairs scan. That is the kernel the
production runs actually call. The tests verify that the two
implementations agree to machine precision at small $N$, which makes
the scale-up more trustworthy. The force function is also wrapped
with `torch.compile` inside `simulate`, which fuses the per-edge
arithmetic on GPU. When compilation fails the code prints a warning
and falls back to the eager path.

## Setup

```bash
conda env create -f environment.yaml
conda activate interacting-particles
```

The simulations were developed and run on a CUDA GPU, and the
neighbor kernel that TorchMD-NET produces is compiled against CUDA. A
CPU-only install of the same environment should import the library
without errors, but we don't know if every code path behaves the same way in
that mode.

## Run

```bash
python tests.py        # validation gate, exits non-zero on failure
python main.py         # phi sweep, writes the results/ folder
```

`main.py` picks up CUDA automatically when it is available. The files it
writes into `results/` are:

| File | Contents |
|---|---|
| `msd_vs_t.png` | Log-log MSD per $\phi$ with a dashed $4 D_0 t$ reference line |
| `Deff_vs_phi.png` | The diffusion ratio $D_\mathrm{eff}/D_0$ plotted against $\phi$ |
| `snapshots.png` | Wrapped particle configurations at the dilute and dense extremes |
| `summary.txt` | One line per $\phi$ with `phi, L, D_eff/D0, intercept, wallclock_s` |
| `msd_data.npz` | Raw arrays `phis`, `t`, `msd_per_phi`, `Deff_per_phi` |

The repository also keeps `results_N100/` and `results_N1000/` from the
smaller system sizes that were used to validate the scale-up. The
default-size run writes into a fresh `results/`.
