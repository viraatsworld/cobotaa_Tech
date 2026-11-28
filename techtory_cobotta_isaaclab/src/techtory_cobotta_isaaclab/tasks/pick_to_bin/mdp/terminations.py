# Copyright (c) 2026, Fraunhofer IPA.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""How a pick-to-bin episode ends, besides the clock: success, or the object lost for good.

Both need the object *at rest* for a few steps, not just slow for one: an object
is momentarily still at the top of a bounce, or the instant it slips from the jaw.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, TerminationTermCfg

from techtory_cobotta_isaaclab.scene import layout

from . import state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["DroppedOutsideBin", "ObjectResting"]


class _Held(ManagerTermBase):
    """Fires once :meth:`_condition` has held for ``hold_steps`` consecutive steps."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._count[slice(None) if env_ids is None else env_ids] = 0

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        raise NotImplementedError

    def _held(self, env: ManagerBasedRLEnv, hold_steps: int) -> torch.Tensor:
        self._count = torch.where(self._condition(env), self._count + 1, torch.zeros_like(self._count))
        return self._count >= hold_steps


def _let_go_and_resting(env: ManagerBasedRLEnv) -> torch.Tensor:
    return ~state.gripper_rule(env).closed & (state.object_speed(env) < state.REST_SPEED)


class ObjectResting(_Held):
    """Success: the object rests in the bin at its place target, out of the jaw, for ``hold_steps`` steps (0.4 s).

    At the target means within :data:`state.PLACED_TOLERANCE` of it, seen from above.

    Logs ``Metrics/success_rate`` over the environments being reset, and
    ``Metrics/success_rate_<zone>`` over those of them whose object was laid in
    that spawn zone (:func:`state.spawn_zone`); a zone none of them came from
    this step is left out, which rsl_rl's logger skips rather than counting as 0.
    Episodes that started part way in (:func:`state.started_on_the_way_in`) are
    left out of the zones' rates and logged as ``Metrics/success_rate_way_in``, and per
    zone as ``Metrics/success_rate_way_in_<zone>``.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # The spawn zone of the episode running in each environment, and whether it started part way in. Own
        # copies: the reset events run before the managers reset, so state already holds the next episode's.
        self._zone = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self._way_in = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        log = self._env.extras.setdefault("log", {})
        succeeded = self._succeeded[ids]
        log["Metrics/success_rate"] = succeeded.float().mean().item()

        zone = self._zone[ids]
        way_in = self._way_in[ids]
        known = (zone >= 0) & ~way_in
        n_zones = len(layout.SPAWN_ZONES)
        episodes = torch.bincount(zone[known], minlength=n_zones)
        successes = torch.bincount(zone[known], weights=succeeded[known].float(), minlength=n_zones)
        for spawn_zone, n, k in zip(layout.SPAWN_ZONES, episodes.tolist(), successes.tolist(), strict=True):
            if n:
                log[f"Metrics/success_rate_{spawn_zone.name}"] = k / n
        if way_in.any():
            log["Metrics/success_rate_way_in"] = succeeded[way_in].float().mean().item()
            started = way_in & (zone >= 0)
            episodes = torch.bincount(zone[started], minlength=n_zones)
            successes = torch.bincount(zone[started], weights=succeeded[started].float(), minlength=n_zones)
            for spawn_zone, n, k in zip(layout.SPAWN_ZONES, episodes.tolist(), successes.tolist(), strict=True):
                if n:
                    log[f"Metrics/success_rate_way_in_{spawn_zone.name}"] = k / n

        self._succeeded[ids] = False
        self._zone[ids] = state.spawn_zone(self._env)[ids]
        self._way_in[ids] = state.started_on_the_way_in(self._env)[ids]
        super().reset(env_ids)

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return state.object_placed(env) & _let_go_and_resting(env)

    def __call__(self, env: ManagerBasedRLEnv, hold_steps: int = 10) -> torch.Tensor:
        done = self._held(env, hold_steps)
        self._succeeded |= done
        return done


class DroppedOutsideBin(_Held):
    """Failure: the object is lost for good.

    Either it was picked, is out of the jaw and has come to rest anywhere but
    at its place target in the bin (outside the bin, or in it but off target)
    for ``hold_steps`` steps -- a pause mid-carry or a squeeze on the table
    never counts, because the object is still grasped then -- or it has fallen
    off the table, picked or not, or, never picked and not in the jaw, off the
    surface it was laid on (:func:`state.spawn_surface_z`: knocked off a shelf board).
    """

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        picked = state.gripper_rule(env).picked_ever
        return picked & _let_go_and_resting(env) & ~state.object_placed(env)

    def __call__(self, env: ManagerBasedRLEnv, hold_steps: int = 5, fall_depth: float = 0.04) -> torch.Tensor:
        """``fall_depth`` [m]: lowest corner this far below the table top, or below the
        surface it was laid on before it was ever picked, means it fell off."""
        lowest = state.object_corners(env)[..., 2].amin(dim=1)
        fell = lowest < layout.TABLE_TOP_Z - fall_depth
        # On the table this is the same as ``fell``. Once picked, the bin is below a shelf board. Not
        # while the jaw holds it: gripped by the handle, a hammer turns about it and its head swings
        # down past the board's edge before the lift counts as a pick.
        rule = state.gripper_rule(env)
        knocked_off = ~rule.picked_ever & ~rule.closed & (lowest < state.spawn_surface_z(env) - fall_depth)
        return self._held(env, hold_steps) | fell | knocked_off
