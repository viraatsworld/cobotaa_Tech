# Copyright (c) 2026, Fraunhofer IPA.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class SmoothBoundedGaussianDistributionCfg(RslRlMLPModelCfg.GaussianDistributionCfg):
    """:class:`~.distributions.SmoothBoundedGaussianDistribution`: the action noise's std bounded by a sigmoid."""

    class_name: str = f"{__package__}.distributions:SmoothBoundedGaussianDistribution"
    std_type: str = "log"
    std_range: tuple[float, float] = (0.05, 1.0)
    """The action noise's standard deviation stays strictly inside this range; ``init_std`` must too."""


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO for pick-to-bin (the hammer), from the base task's config.

    Asymmetric: the actor sees only what the real robot can provide (the
    ``policy`` group); the critic also gets the simulator's ground truth
    (``critic``). ``gamma`` is raised for the long horizon -- 500 policy steps,
    with the big rewards at the end.

    Batch: 4096 environments x 64 steps = 262k transitions per iteration, in 4
    mini-batches of 64k -- small next to the 20 GB of GPU memory, as the networks
    are small. At 32 steps an iteration took 5.9-7.6 s on an RTX 4000 Ada (12.7 GB
    peak GPU memory); 64 steps take about twice that.

    Action noise: the arm action is clipped to [-1, 1], so a std above ~1 only
    saturates it and costs the policy nothing, while the entropy bonus pays for
    it. In the first full run the std fell to 0.42 by iteration 200, then, once
    learning stalled, the bonus pushed it back up to 1.42: a bang-bang policy,
    -4.7 per episode of ``action_rate``. Hence the std capped at 1.

    The cap was first rsl_rl's own ``std_range``, a clamp: the bonus pushed the
    std just past 1 within 100 iterations, where the clamp passes no gradient,
    and it stayed there to the end of every run since (1.003-1.006 at the
    hammer's model_2999, 1.004-1.012 at the shelf task's model_8999). The
    policy answered the noise it could not lower by pushing its means far past
    the clip (+-15 to 40 by the shelf task's iteration 8999): bang-bang again.
    Now the bound is a sigmoid (:class:`~.distributions.SmoothBoundedGaussianDistribution`),
    with a gradient everywhere; ``init_std`` 0.9, as the bound itself is out of reach.

    ``entropy_coef`` stays at 0.005, the value of that first run. Lowering it
    to 0.001 let the std collapse (0.24 by iteration 200, the 0.05 floor by
    700) before the policy found the pick, which the first run found between
    iterations 100 and 200 at std ~0.45; the run then closed above the hammer
    to the end. Both were before the clamp; with the sigmoid bound it is to be
    tuned again.
    """

    num_steps_per_env = 64
    max_iterations = 3000
    save_interval = 100
    experiment_name = "techtory_cobotta_hammer_to_bin"
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=SmoothBoundedGaussianDistributionCfg(init_std=0.9, std_range=(0.05, 1.0)),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class SodaCanPPORunnerCfg(PPORunnerCfg):
    """The same PPO for the soda can, logged apart."""

    experiment_name = "techtory_cobotta_soda_can_to_bin"


@configclass
class ShelfPPORunnerCfg(PPORunnerCfg):
    """The same PPO for the hammer from the table or the shelf, with the 6-D action, logged apart.

    ``entropy_coef`` 0.003 was meant to unpin the std from its ceiling, where it sat at 0.005
    (``Policy/mean_std`` 1.0 through iteration 2999). It could not: the pin was the clamp's lost
    gradient, not the bonus (see :class:`PPORunnerCfg`), and the std stayed at 1.0 through
    iteration 8999 at 0.003 too.

    With the sigmoid bound, 0.003 let the std fall freely: 0.9 -> 0.3 by iteration 228 (2026-10-19) while
    ``reached_object`` was still 0 -- the noise was going before the policy had found the handle once.
    0.01 overshot: the std went to the bound's ceiling by iteration 25 and stayed there (0.998 at 250).
    With the stage-point approach the policy lined up in ~97% of episodes from iteration ~100, but
    with the noise at full scale it never went the last ~35 cm in between the boards (``reached_object`` 0).
    Hence 0.005, between the two, the first run's value; the bound's floor stays at 0.15.

    Resumed from model_200 with the std reset to 0.5, 0.005 pushed it back up: 0.57 at iteration 300,
    0.73 at 393, with ``reached_object`` still 0. Hence 0.002; the 0.15 floor keeps it from collapsing.

    At 0.002 the policy learnt in a std of 0.19-0.37 (run 2026-10-22 to model_20599, its resume to
    model_23598: 0% -> 96% success between iterations ~21450 and 21900), but once the task paid, nothing
    opposed the bonus: the std rose 0.26 -> 0.65 with success flat at ~96%. Hence 0.001, half the push.

    At 0.001 it rose again, 0.63 -> 0.88 (run 2026-10-26_17-13-33, model_26696: wy 0.99, at the bound's
    ceiling), with 70% of the episodes on the top board parked where the noise changed nothing. Hence 0.0005.
    """

    experiment_name = "techtory_cobotta_hammer_shelf_to_bin"
    actor = dataclasses.replace(
        PPORunnerCfg().actor,
        distribution_cfg=SmoothBoundedGaussianDistributionCfg(init_std=0.9, std_range=(0.15, 1.0)),
    )
    algorithm = dataclasses.replace(PPORunnerCfg().algorithm, entropy_coef=0.0005)
