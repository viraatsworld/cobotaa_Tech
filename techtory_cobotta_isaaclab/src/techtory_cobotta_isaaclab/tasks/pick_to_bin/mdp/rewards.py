# Copyright (c) 2026, Fraunhofer IPA.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Staged rewards for pick-to-bin: progress shaping plus one-off milestone bonuses.

Units: Isaac Lab's reward manager multiplies every term by the policy step
``dt``. Every term here divides by ``dt`` again, so a term's **weight is the
reward itself** -- +5 per milestone, k per metre of progress, -0.005 per step --
exactly as in the task's reward table, independent of the control rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

from techtory_cobotta_isaaclab.robot import wrist_wrench
from techtory_cobotta_isaaclab.robot.robot_cfg import TCP_OFFSET
from techtory_cobotta_isaaclab.scene import layout

from . import state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = [
    "ApproachProgress",
    "GraspedObject",
    "HomePoseDeviation",
    "OverBin",
    "PickedObject",
    "PlaceProgress",
    "PlacedInBin",
    "ReachedObject",
    "TransportProgress",
    "action_magnitude",
    "action_rate",
    "approach_collision",
    "arm_contact",
    "home_pose_deviation",
    "joint_acceleration",
    "joint_near_limit",
    "joint_velocity",
    "lost_in_transport",
    "per_step",
    "termination_event",
    "weighted_joint_velocity",
    "wrist_contact",
    "wrist_overload",
]


def per_step(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 per step (weight = reward per step, e.g. a time penalty)."""
    return torch.full((env.num_envs,), 1.0 / env.step_dt, device=env.device)


def action_rate(env: ManagerBasedRLEnv) -> torch.Tensor:
    """``|a_t - a_(t-1)|^2`` per step: the most effective single smoothness term."""
    return mdp.action_rate_l2(env) / env.step_dt


def action_out_of_range(env: ManagerBasedRLEnv) -> torch.Tensor:
    """``sum(max(|a| - 1, 0))`` per step: how far the raw action lies past the arm's [-1, 1] clip.

    Past the clip every action moves the arm the same, so nothing in the return
    holds the policy's means in: they drift out, and the arm runs bang-bang with
    no exploration left on those axes. A hinge, so the pull back is the same
    however far out.
    """
    return torch.relu(env.action_manager.action.abs() - 1.0).sum(dim=-1) / env.step_dt


def joint_acceleration(env: ManagerBasedRLEnv) -> torch.Tensor:
    """``|q_target''|^2`` of the arm's commanded joint targets [rad^2/s^4], per step.

    The commanded acceleration, not the simulator's measured one: the stiff
    servos micro-vibrate at ~10 rad/s^2 whatever the command (measured in free
    air), which the policy cannot change and a penalty should not chase.
    """
    return env.action_manager.get_term("arm").joint_target_acceleration_sq / env.step_dt


def action_magnitude(env: ManagerBasedRLEnv) -> torch.Tensor:
    """``|clip(a, -1, 1)|^2`` per step: how hard the policy drives the arm.

    The clipped action, the one the arm moves by. Past the clip the raw action
    moves nothing more and :func:`action_out_of_range` pulls it back; squared
    raw, a policy holding an axis at +-15 would pay ~225 a step on it alone.
    """
    return torch.square(env.action_manager.action.clamp(-1.0, 1.0)).sum(dim=-1) / env.step_dt


def joint_velocity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``|q'|^2`` of ``asset_cfg``'s joints [rad^2/s^2], per step: damps the motion."""
    return mdp.joint_vel_l2(env, asset_cfg) / env.step_dt


def weighted_joint_velocity(
    env: ManagerBasedRLEnv, weights: Sequence[float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """``sum w_i q_i'^2`` of ``asset_cfg``'s joints [rad^2/s^2], per step: some joints cost more to move.

    ``weights``, one per joint in ``asset_cfg``'s order. The arm action sets the TCP's motion and the IK
    the joints', so this cannot pick the joints for a given TCP move; it makes the policy prefer the TCP
    moves the cheap joints can make.
    """
    qd = env.scene[asset_cfg.name].data.joint_vel.torch[:, asset_cfg.joint_ids]
    w = torch.as_tensor(weights, device=qd.device, dtype=qd.dtype)
    return (w * torch.square(qd)).sum(dim=-1) / env.step_dt


def joint_near_limit(
    env: ManagerBasedRLEnv, margin: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """How far ``asset_cfg``'s joints are inside ``margin`` [rad] of their soft limits, summed [rad], per step.

    0 more than ``margin`` from both limits, ``margin`` on one, more past it.
    The arm action clamps its joint targets to these limits, so a joint on one
    is a TCP pose the IK can no longer follow -- and Isaac Lab's
    ``joint_pos_limits``, which counts only past them, never sees it.
    """
    asset = env.scene[asset_cfg.name]
    q = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    limits = asset.data.soft_joint_pos_limits.torch[:, asset_cfg.joint_ids]
    room = torch.minimum(q - limits[..., 0], limits[..., 1] - q)
    return (margin - room).clamp(min=0.0).sum(dim=-1) / env.step_dt


def home_pose_deviation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``sum |q - q_default|`` of ``asset_cfg``'s joints [rad], per step.

    The default is the articulation's initial state, every episode's reset pose: for the arm,
    :data:`~techtory_cobotta_isaaclab.robot.robot_cfg.HOME_POSE`.
    """
    return mdp.joint_deviation_l1(env, asset_cfg) / env.step_dt


class HomePoseDeviation(ManagerTermBase):
    """:func:`home_pose_deviation`, with ``top_board_approach_free`` nothing on the top board until the first grasp,
    and with ``table_approach_free`` nothing on the table (:func:`state.on_table`) until then either.

    The top board's way in needs the arm far from home: ~2.3 rad of J2-J5 at the stage point
    (:func:`state.shelf_stage_point`). The fine runs every step while the policy has yet to grasp
    there, so model_26696 (run 2026-10-26_17-13-33) parked 6 cm and 30 deg short of the stage point at
    ~1.0 rad for the rest of every 40 s episode: the ~1.3 rad more to stage would cost ~11 over the
    remaining ~850 steps, against ~3 of shaping and bonus left. Once grasped (:func:`state.object_grasped`,
    latched for the episode) it is fined as anywhere else, so the carry and the set-down keep their posture.

    The table the same: its grasp poses are 0.6-2.4 rad of J2-J5 off home (median 1.4, the scripted probe's
    last 5 cm down, ``data/table_reach_way_in.pt``). model_35996 (run 2026-11-03_21-10-30), started there,
    backed off 20 cm and parked at ~0.83 rad for the rest of every episode: ~3-4 less fine against the ~2 of
    approach shaping it gave back, -11.4 an episode of this term, the largest on the table.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._grasped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._grasped[slice(None) if env_ids is None else env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        top_board_approach_free: bool = False,
        table_approach_free: bool = False,
    ) -> torch.Tensor:
        fine = home_pose_deviation(env, asset_cfg)
        if not (top_board_approach_free or table_approach_free):
            return fine
        self._grasped |= state.object_grasped(env)
        free = torch.zeros_like(self._grasped)
        if top_board_approach_free:
            free |= state.on_top_board(env)
        if table_approach_free:
            free |= state.on_table(env)
        return torch.where(free & ~self._grasped, torch.zeros_like(fine), fine)


def termination_event(env: ManagerBasedRLEnv, term_name: str) -> torch.Tensor:
    """1 on the step the termination ``term_name`` fires (weight = reward for it).

    Terminations are computed before rewards in each step, so this sees the
    current step's verdict.
    """
    return env.termination_manager.get_term(term_name).float() / env.step_dt


##
# Progress shaping.
##


class _Progress(ManagerTermBase):
    """Pays ``potential(t-1) - potential(t)`` on steps where the subclass's condition ``on`` holds.

    Off, nothing is paid and the potential is not followed: the next step on
    is measured from the last step on. Across such a gap only a rise counts --
    progress made while off (the object knocked closer, lowered beside the bin)
    is not paid, ground lost while off is charged. So an episode's payments add
    up to at most the potential at its first step on minus at its last: moving
    back and forth, or off and back on, cannot farm them. NaN after a reset
    makes the first step pay 0.

    Until 2026-10-24 the potential was followed while off too, so a rise while
    off went free: model_20599 (run 2026-10-22_14-37-34) bobbed the hammer in
    and out of the bin's footprint ~22 times an episode, lowering it inside and
    raising it with a corner outside, for ~68 an episode of place_progress.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev = torch.full((env.num_envs,), float("nan"), device=env.device)
        self._was_on = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._prev[ids] = float("nan")
        self._was_on[ids] = False

    def _pay(self, env: ManagerBasedRLEnv, potential: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
        gain = torch.nan_to_num(self._prev - potential, nan=0.0)
        gain = torch.where(self._was_on, gain, gain.clamp(max=0.0))
        self._prev = torch.where(on, potential, self._prev)
        self._was_on = on
        return torch.where(on, gain, torch.zeros_like(gain)) / env.step_dt


class ApproachProgress(_Progress):
    """TCP closing in on the grasp pose: potential ``|TCP - grasp target| + yaw_weight * align error``.

    The grasp target is :func:`state.grasp_target`: with the env's ``grasp_in_zone``, over the point
    of the grasp zone -- the hammer's handle, clear of the head -- nearest where the pads would meet,
    so closing in anywhere on the handle pays, and over the head pays only for moving to the handle.

    The align error (:func:`state.grasp_align_error`) is how far the fingers are
    turned off parallel to the grasp axis, as the gripper rule measures it: the
    policy is paid for turning towards whichever of the two correct jaw
    orientations is nearer. With the 4-D top-down action it is the yaw error.
    There is no tilt term: rolled about the grasp axis or pitched about the
    jaw's closing axis -- tipped in towards a shelf board, say -- the grasp is
    as good, so nothing pays the gripper to tilt where it need not; on the
    table, top-down stays as good as any. Only while the object is not grasped.
    """

    def __call__(self, env: ManagerBasedRLEnv, yaw_weight: float = 0.1) -> torch.Tensor:
        """``yaw_weight`` [m/rad]: 0.1 makes a quarter turn count like 16 cm."""
        potential = state.grasp_distance(env) + yaw_weight * state.grasp_align_error(env)
        return self._pay(env, potential, ~state.object_grasped(env))


class ShelfApproachProgress(_Progress):
    """:class:`ApproachProgress` for a shelf board, by way of the stage point: out in front, tilted, then in.

    Straight at the handle, a gripper pointing down meets the board above with its wrist a few cm short,
    and the straight-line potential has nothing to pay for backing out and tilting: a run from scratch
    closed ~1 m of the gap in every episode, never reached the grasp pose in 228 iterations, and lost
    its action noise (std 0.9 -> 0.3) hovering there. So in two legs, the scripted probe's way:

    - until staged (:func:`state.shelf_staged`, latched for the episode):
      ``|TCP - stage| + tilt_weight * tilt error + yaw_weight * align error + |stage - grasp target| + fine_weight``;
    - then: ``d + yaw_weight * align error + fine_weight * tanh(d / fine_scale)``, ``d`` the grasp distance.

    The first leg's last two terms are where the second starts from, at most: by the triangle inequality
    switching legs never costs, so the payments still telescope. The ``tanh`` puts ``fine_weight`` more
    into the last few cm, where the rule wants 8 mm. Reaching the grasp pose also latches, should the
    policy find a way in without the stage point, and so does an episode that started part way in
    (:func:`state.started_on_the_way_in`). Only while the object is not grasped.

    With ``hold_top_tilt``, on the top board the second leg counts the tilt as well, as the first does:
    there the pads go in ~1 cm over the board, and with nothing holding the tilt past the stage point,
    model_23900 (run 2026-10-28_12-49-17) sat at the stage point 7 deg off the way in, from where a
    straight push in pressed the gripper on the board. The same term in both legs keeps the telescoping.

    On the table (:func:`state.on_table`) there is no board to line up in front of: the episode counts as
    staged from its first step, so only the second leg pays, straight at the handle. With ``table_tilt_weight``
    it also counts how far the gripper is off straight down (:func:`state.shelf_approach` is straight down
    there), so a policy that learnt the boards' tilted way in does not bring it to the table.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._staged = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        self._staged[slice(None) if env_ids is None else env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        yaw_weight: float = 0.1,
        tilt_weight: float = 0.2,
        fine_weight: float = 0.05,
        fine_scale: float = 0.02,
        top_tilt_weight: float | None = None,
        hold_top_tilt: bool = False,
        table_tilt_weight: float | None = None,
    ) -> torch.Tensor:
        """``tilt_weight`` [m/rad]: 0.2 makes the 70 deg tilt count like 24 cm. ``top_tilt_weight``, when given,
        in its place on the top board (:func:`state.on_top_board`), fixed for the episode, so it still telescopes.
        ``hold_top_tilt``: on the top board, count the tilt in the second leg too. ``table_tilt_weight`` [m/rad]:
        on the table, count the gripper's tilt off straight down at this weight (none if not given)."""
        table = state.on_table(env)
        self._staged |= state.shelf_staged(env) | state.at_grasp_pose(env) | state.started_on_the_way_in(env) | table
        align = yaw_weight * state.grasp_align_error(env)
        distance = state.grasp_distance(env)
        stage = state.shelf_stage_point(env)
        top = state.on_top_board(env)
        if top_tilt_weight is not None:
            tilt_weight = torch.where(top, top_tilt_weight, tilt_weight)
        tilt_error = state.shelf_tilt_error(env)
        tilt = tilt_weight * tilt_error
        first = (
            torch.linalg.norm(state.tcp_pose(env)[0] - stage, dim=-1)
            + tilt
            + align
            + torch.linalg.norm(stage - state.grasp_target(env), dim=-1)
            + fine_weight
        )
        second = distance + align + fine_weight * torch.tanh(distance / fine_scale)
        if hold_top_tilt:
            second = second + torch.where(top, tilt, torch.zeros_like(tilt))
        if table_tilt_weight is not None:
            table_tilt = table_tilt_weight * tilt_error
            second = second + torch.where(table, table_tilt, torch.zeros_like(table_tilt))
        return self._pay(env, torch.where(self._staged, second, first), ~state.object_grasped(env))


class TransportProgress(_Progress):
    """Object closing in on this episode's place target (:func:`state.place_target`), above the bin.

    Paid only while the object is held (:func:`state.object_held`): carrying
    it there counts, knocking or throwing it there does not.

    With ``tilt_weight`` [m/rad], the potential also counts how far the object is tilted off how it
    rests (:func:`state.object_tilt`), which the place-in-bin rule needs under 15 deg to let go.
    """

    def __call__(self, env: ManagerBasedRLEnv, tilt_weight: float = 0.0) -> torch.Tensor:
        potential = state.place_target_distance(env)
        if tilt_weight:
            potential = potential + tilt_weight * state.object_tilt(env)
        return self._pay(env, potential, state.object_held(env))


class PlaceProgress(_Progress):
    """Object being lowered into the bin: potential ``lowest corner over the release height + |centre - place
    target|``, the latter seen from above.

    For tasks that place rather than drop (the env's ``place_in_bin``): :class:`TransportProgress` brings the
    object over the bin, 12 cm above the rim, and this pays for lowering it from there to the release height
    (:data:`state.PLACE_HEIGHT` over the floor) at the place target, where the rule lets go
    (:func:`state.object_over_bin`). Nothing for going lower: lowering off target or tilted, before the rule
    can let go, would only take the arm further out of reach. Paid only while the object is held
    and every corner is over the bin's footprint (:func:`state.object_over_footprint`): lowering it beside
    the bin, or dropping it in, does not count, and raising it with a corner outside is charged on the way
    back in (:class:`_Progress`).

    With ``tilt_weight`` [m/rad], as :class:`TransportProgress`: levelling the object pays too, the rule's
    other condition (:data:`state.PLACE_LEVEL_TOLERANCE`).
    """

    def __call__(self, env: ManagerBasedRLEnv, tilt_weight: float = 0.0) -> torch.Tensor:
        inside = state.object_held(env) & state.object_over_footprint(env)
        lowest = state.object_corners(env)[..., 2].amin(dim=1)
        potential = (lowest - layout.BIN_FLOOR_Z - state.PLACE_HEIGHT).clamp(min=0.0) + state.place_error(env)
        if tilt_weight:
            potential = potential + tilt_weight * state.object_tilt(env)
        return self._pay(env, potential, inside)


##
# One-off milestones.
##


class _Once(ManagerTermBase):
    """Pays 1 the first step :meth:`_condition` holds in an episode, never again until reset."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._paid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._paid[slice(None) if env_ids is None else env_ids] = False

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        new = self._condition(env) & ~self._paid
        self._paid |= new
        return new.float() / env.step_dt


class StagedForGrasp(_Once):
    """On a shelf board: lined up at the stage point, tilted for the way in (:func:`state.shelf_staged`).

    An episode that started part way in (:func:`state.started_on_the_way_in`) counts as paid: it was not
    lined up by the policy, and backing out to the stage point must not pay either. Never on the table
    (:func:`state.on_table`): there is no board to line up in front of.
    """

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._paid[ids] = state.started_on_the_way_in(self._env)[ids]

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return state.shelf_staged(env) & ~state.on_table(env)


class ReachedObject(_Once):
    """The TCP reached the grasp pose, i.e. the rule closed the jaw (8 mm, 6 mm in height, 15 deg)."""

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return state.gripper_rule(env).closed_ever


class GraspedObject(_Once):
    """The jaw stalled on the object between the pads (:func:`state.object_grasped`), still on the table.

    Bridges ``reached_object`` and ``picked_object``: the jaw takes ~1.8 s to
    close, and a TCP that moves off in that time closes the pads on air above
    the object. Without this, nothing paid for keeping still: a run from scratch
    took the +5 for closing every episode, then lost its action noise before it
    ever found the lift, and closed above the hammer for 3000 iterations.
    """

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return state.object_grasped(env)


class PickedObject(_Once):
    """The object is grasped and lifted off the table (:func:`state.object_picked`)."""

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return state.object_picked(env)


class OverBin(_Once):
    """The held object is over the bin, every corner inside (:func:`state.object_above_bin`).

    Left to do: centre it on the place target and lower it.

    A release counts too: the rule checks every physics step, so an object
    carried in at release height is let go within the policy step it crosses
    into the footprint, before it can be seen held over the bin.
    """

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return (state.object_held(env) & state.object_above_bin(env)) | state.gripper_rule(env).released


class PlacedInBin(_Once):
    """The rule let the object go over the place target, every corner over the bin (:func:`state.object_over_bin`)."""

    def _condition(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return state.gripper_rule(env).released


##
# Failure events.
##


def lost_in_transport(env: ManagerBasedRLEnv) -> torch.Tensor:
    """1 on each step a picked object slips out of the jaw outside the bin's vicinity.

    Read from the gripper rule, which sees the jaw close on nothing. Letting go
    over the bin is the rule's release, not a loss.
    """
    lost = state.gripper_rule(env).lost_this_step & ~state.object_near_bin(env)
    return lost.float() / env.step_dt


##
# Collisions, read from the wrist force/torque sensor.
##

_TCP_LEVER = float(torch.linalg.norm(torch.tensor(TCP_OFFSET)))
"""Wrist F/T origin to the TCP [m]: a torque over this lever is the force at the fingertips that would cause it."""


def wrist_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    """``|force|`` [N] and ``|torque|`` [N*m] at the wrist that are not the gripper's or the held object's weight.

    The wrist F/T (:func:`~techtory_cobotta_isaaclab.robot.wrist_wrench`) minus
    :func:`state.wrist_static_force`: whatever is touching the gripper, or the
    object in it -- the table, the pallet, the cell, the object it bumps. The
    grasp's squeeze is internal to the gripper and does not show. Torque is taken
    as measured: a held object's weight adds ~0.05 N*m about the wrist.
    """
    wrench = wrist_wrench(env, sensor_cfg)
    force = torch.linalg.norm(wrench[:, :3] - state.wrist_static_force(env), dim=-1)
    return force, torch.linalg.norm(wrench[:, 3:], dim=-1)


def wrist_overload(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 20.0,
    torque_threshold: float = 3.0,
    max_excess: float = 100.0,
) -> torch.Tensor:
    """While the object is held, how far the wrist contact wrench (:func:`wrist_contact`) is over its thresholds [N].

    ``min(max_excess, max(0, |F| - force_threshold) + max(0, |T| - torque_threshold) / lever)``
    per step, the torque turned into the force at the fingertips (``lever`` =
    0.25 m to the TCP) that would cause it: a knock at the pad tips shows most as
    torque. It counts the gripper, or the object in it, pushing on anything.

    Only while the object is held (:func:`state.object_held`): picked -- lifted
    2.5 cm -- and the jaw still closed on it. The approach and the pick are left
    alone: on every grasp, even a perfect one, the RG6's pad tips drop as the jaw
    closes and press the table, 200-320 N for ~0.4 s (the TCP is pushed up 2 mm).
    After the rule lets go over the bin, nothing is held and nothing is paid.

    The defaults sit just above normal motion, measured with the scripted probe:
    up to 20.2 N and 3.0 N*m (99.9th percentile 14 N, 1.8 N*m), from the servos'
    micro-vibration and the arm's and the object's inertia. ``max_excess`` caps a
    single step at about a milestone's worth (100 N for 0.2 s, +4): sustained
    contact -- stuck against something for a whole episode, say -- still pays
    every step, but cannot run away to thousands and swamp every other term.
    """
    force, torque = wrist_contact(env, sensor_cfg)
    excess = (force - force_threshold).clamp(min=0.0) + (torque - torque_threshold).clamp(min=0.0) / _TCP_LEVER
    excess = excess.clamp(max=max_excess)
    return torch.where(state.object_held(env), excess, torch.zeros_like(excess)) / env.step_dt


def approach_collision(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 20.0,
    torque_threshold: float = 3.0,
    max_excess: float = 100.0,
) -> torch.Tensor:
    """While the jaw is open, how far the wrist contact wrench (:func:`wrist_contact`) is over its thresholds [N].

    :func:`wrist_overload`'s counterpart for before the grasp: the gripper
    hitting the shelf pillar, a board edge, or anything else on the way to the
    object, now that an object may spawn at the far end of a shelf board
    (:data:`~techtory_cobotta_isaaclab.scene.layout.SHELF_SPAWN_ZONES`). Capped
    at ``max_excess`` per step for the same reason: measured with the scripted
    probe, a scripted approach that gets stuck against the pillar for a whole
    episode otherwise pays into the thousands, dwarfing every milestone reward.

    Gated on the jaw being open (:func:`~techtory_cobotta_isaaclab.tasks.pick_to_bin.mdp.state.gripper_rule`
    not closed), not a force threshold: every grasp, even a perfect one, presses
    the pad tips into the table as the jaw closes (200-320 N for ~0.4 s,
    :func:`wrist_overload`) and that window is excluded by being closed, not by
    being big enough to tell apart from a real collision.
    """
    force, torque = wrist_contact(env, sensor_cfg)
    excess = (force - force_threshold).clamp(min=0.0) + (torque - torque_threshold).clamp(min=0.0) / _TCP_LEVER
    excess = excess.clamp(max=max_excess)
    jaw_open = ~state.gripper_rule(env).closed
    return torch.where(jaw_open, excess, torch.zeros_like(excess)) / env.step_dt


##
# Collisions of the arm, read from its contact sensor.
##


def arm_contact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """How many of ``sensor_cfg``'s links touch anything, per step.

    A link counts once its net normal contact force passed ``threshold`` [N] on any
    physics step its history holds -- whether a hit or a scrape, not how hard. The
    gripper is not in it: the wrist F/T has it (:func:`approach_collision`,
    :func:`wrist_overload`), where the fingers' contacts are the task.
    """
    return mdp.undesired_contacts(env, threshold, sensor_cfg).float() / env.step_dt
