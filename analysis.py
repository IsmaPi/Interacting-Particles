"""MSD computation and the linear fit that gives the effective diffusion constant D_eff."""

import numpy as np
import torch
from torch import Tensor


def compute_msd(unwrapped: Tensor, origin_index: int = 0) -> Tensor:
    """Compute the mean-squared displacement of the trajectory.

    The input unwrapped has shape (S, R, N, 2), where S is the number
    of samples, R is the number of replicas and N is the number of
    particles. The return value has shape (S,) and is the MSD averaged
    over every replica and every particle at each sampled time.
    """
    origin = unwrapped[origin_index : origin_index + 1]
    disp = unwrapped - origin
    return (disp * disp).sum(dim=-1).mean(dim=(-1, -2))


def fit_Deff(t: Tensor, msd: Tensor, fit_fraction: float = 0.5) -> tuple[float, float]:
    """Fit MSD = 4 D_eff t + c on the tail of the trajectory.

    The tail is taken to be the last fraction of the samples given by
    fit_fraction. The relation MSD = 4 D_eff t is the 2D expression,
    so the effective diffusion constant comes out as slope / 4. The
    function returns the pair (D_eff, intercept).
    """
    t_np = t.detach().cpu().numpy()
    msd_np = msd.detach().cpu().numpy()
    n = len(t_np)
    start = int(n * (1.0 - fit_fraction))
    slope, intercept = np.polyfit(t_np[start:], msd_np[start:], 1)
    return float(slope / 4.0), float(intercept)
