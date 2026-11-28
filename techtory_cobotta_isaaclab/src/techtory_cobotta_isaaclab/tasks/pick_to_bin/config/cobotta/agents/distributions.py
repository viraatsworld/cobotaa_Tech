# Copyright (c) 2026, Fraunhofer IPA.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Output distributions for rsl_rl, loaded by name from the PPO configs (``distribution_cfg.class_name``)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from rsl_rl.modules.distribution import Distribution, GaussianDistribution
from torch.distributions import Normal

__all__ = ["SmoothBoundedGaussianDistribution"]


class SmoothBoundedGaussianDistribution(GaussianDistribution):
    """rsl_rl's Gaussian with state-independent std, bounded by a sigmoid instead of a clamp.

    rsl_rl's ``std_range`` clamps the learnt std, and a clamp passes no gradient once its input is
    past a bound: in every pick-to-bin run so far the entropy bonus pushed ``std_param`` just past
    the 1.0 cap within 100 iterations, and there it stayed to the last one (1.004-1.012 from
    model_100 to model_8999 on the shelf task), whatever ``entropy_coef``. Here
    ``log std = log min + (log max - log min) * sigmoid(std_logit)``: always inside ``std_range``,
    with a gradient everywhere, so the bonus and the policy loss both keep moving it. In log space,
    as the range spans a factor of 20.

    Checkpoints of :class:`GaussianDistribution` (``std_param``) load too, their std taken into
    ``std_logit`` -- clamped to the range and kept a hair inside it, as the bounds themselves are
    out of reach of a finite logit.
    """

    _EDGE = 1.0e-3
    """How far inside the range, as a fraction of it, a loaded std at a bound lands."""

    def __init__(
        self,
        output_dim: int,
        init_std: float = 0.9,
        std_range: tuple[float, float] = (0.05, 1.0),
        std_type: str = "log",
        learn_std: bool = True,
    ) -> None:
        """``init_std`` must lie strictly inside ``std_range``. ``std_type`` is only checked: always log space."""
        Distribution.__init__(self, output_dim)
        if std_type != "log":
            raise ValueError(f"{type(self).__name__} bounds the std in log space: std_type 'log', not {std_type!r}.")
        low, high = std_range
        if not 0.0 < low < init_std < high:
            raise ValueError(f"init_std {init_std} must lie strictly inside std_range {tuple(std_range)}, above 0.")
        self.std_type = std_type
        self.std_range = [float(low), float(high)]
        self.log_std_range = [math.log(low), math.log(high)]
        self.std_logit = nn.Parameter(self._logit(torch.full((output_dim,), float(init_std))), requires_grad=learn_std)
        self._distribution: Normal | None = None
        Normal.set_default_validate_args(False)

    def _logit(self, std: torch.Tensor) -> torch.Tensor:
        log_low, log_high = self.log_std_range
        frac = (torch.log(std) - log_low) / (log_high - log_low)
        return torch.logit(frac.clamp(self._EDGE, 1.0 - self._EDGE))

    def update(self, mlp_output: torch.Tensor) -> None:
        log_low, log_high = self.log_std_range
        std = torch.exp(log_low + (log_high - log_low) * torch.sigmoid(self.std_logit))
        self._distribution = Normal(mlp_output, std)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        # A plain GaussianDistribution's checkpoint: its std, as that class used it (clamped), into std_logit.
        old = prefix + "std_param"
        if old in state_dict and prefix + "std_logit" not in state_dict:
            std = state_dict.pop(old).clamp(*self.std_range)
            state_dict[prefix + "std_logit"] = self._logit(std).to(self.std_logit)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
