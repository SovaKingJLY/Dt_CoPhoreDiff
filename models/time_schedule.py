"""Local clocks on a common, discrete DDPM transition grid."""
import numpy as np


def gamma_clock(num_steps, gamma):
    """Pharmacophore local times in index units, not transition indices."""
    if num_steps < 2 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("fixed_gamma requires >=2 steps and a positive finite gamma")
    last = num_steps - 1
    if gamma == 1.0:
        return np.arange(num_steps, dtype=np.float64)
    return last * np.linspace(0., 1., num_steps) ** gamma
