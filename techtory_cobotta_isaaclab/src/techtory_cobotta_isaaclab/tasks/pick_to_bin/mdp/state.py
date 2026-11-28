# Copyright (c) 2026, Fraunhofer IPA.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What state a pick-to-bin episode is in: one definition, shared by every term.

The gripper rule, the observations, the rewards and the terminations all read
the grasp distance, the yaw error, "grasped", "picked" and "in the bin" from
here, so they can never disagree about them. What the object is comes from the
environment config's ``grasp_object`` name (:data:`grasp_objects.GRASP_OBJECTS`);
the scene entity is always called ``object``.

Positions are in the **env frame** -- the cell frame, the world minus the env
origin -- the frame every number in :mod:`techtory_cobotta_isaaclab.scene.layout`
is given in. Plain torch; the asset classes are type-checking imports only.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_apply_inverse

from techtory_cobotta_isaaclab.robot.robot_cfg import FT_BODY, GRIPPER_CLOSED, GRIPPER_JOINT, TCP_BODY, TCP_OFFSET
from techtory_cobotta_isaaclab.robot.top_down import wrap_half_turn, x_axis_yaw
from techtory_cobotta_isaaclab.scene import layout
from techtory_cobotta_isaaclab.scene.grasp_objects import GRASP_OBJECTS, GraspableObject
from techtory_cobotta_isaaclab.scene.layout import Box2D

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv

    from .actions import ProximityGripperAction

GRASP_RADIUS = 0.008
"""The rule closes the jaw when the TCP is this close to the grasp target, seen from above [m]...

Closing further off centre, one pad reaches a light object first and shoves it
round before the other arrives, and the grip ends up skewed.
"""

GRASP_HEIGHT_TOLERANCE = 0.006
"""...within this of its height [m] -- lower, and the closing pads land on the table, not the object...."""

GRASP_YAW_TOLERANCE = math.radians(15.0)
"""...and its yaw is within this of the grasp axis, modulo a half turn [rad]."""

JAW_RADIUS = 0.04
"""A grasped object's grasp point is within this of the TCP [m]."""

PICK_LIFT = 0.025
"""A grasped object counts as picked once it is this far above where it rested [m]."""

REST_SPEED = 0.05
"""An object slower than this [m/s] is at rest."""

NEAR_BIN_MARGIN = 0.10
"""The bin's vicinity: the object's centre within this of the interior, seen from above [m]..."""

NEAR_BIN_HEIGHT = 0.30
"""...and its lowest corner less than this above the rim [m]."""

PLACE_TOLERANCE = 0.03
"""The rule lets go only with the object's centre this close to the episode's place target, seen from above [m]."""

PLACE_HEIGHT = 0.08
"""With :func:`place_in_bin`, the rule lets go only with the object's lowest corner at most this far above
the bin floor [m]: 2 cm over the rim, a short level drop. At 2 cm (set down on the floor) the shelf probe's
lowering timed out in 13-15 of 128 episodes, never getting the hammer that low."""

PLACE_LEVEL_TOLERANCE = math.radians(15.0)
"""With :func:`place_in_bin`, the rule lets go only with the object tilted at most this far off how it rests
[rad]: lying as it lay on the table or board, not nose first."""

PLACED_TOLERANCE = 0.05
"""Placed: at rest in the bin with its centre this close to the place target, seen from above [m].

Looser than :data:`PLACE_TOLERANCE`: let go up to 15 cm over the rim, the object shifts as it lands.
"""

_CORNER_SIGNS = torch.tensor(
    [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)], dtype=torch.float32
)

_ids: dict[tuple[int, str], int] = {}
_consts: dict[tuple[str, torch.device], torch.Tensor] = {}


def _const(name: str, value, device) -> torch.Tensor:
    key = (name, torch.device(device))
    if key not in _consts:
        _consts[key] = torch.as_tensor(value, dtype=torch.float32, device=device)
    return _consts[key]


def _body_id(robot: Articulation, name: str) -> int:
    key = (id(robot), "body:" + name)
    if key not in _ids:
        _ids[key] = robot.find_bodies(name)[0][0]
    return _ids[key]


def _joint_id(robot: Articulation, name: str) -> int:
    key = (id(robot), "joint:" + name)
    if key not in _ids:
        _ids[key] = robot.find_joints(name)[0][0]
    return _ids[key]


def spec(env: ManagerBasedEnv) -> GraspableObject:
    """The object this environment picks."""
    return GRASP_OBJECTS[env.cfg.grasp_object]


def grasp_anywhere(env: ManagerBasedEnv) -> bool:
    """The env config's ``grasp_anywhere``: the pads may close anywhere along the object's grasp axis.

    Off, they close on its one :attr:`~GraspableObject.grasp_point`. A round object always uses its grasp point.
    """
    return bool(getattr(env.cfg, "grasp_anywhere", False)) and spec(env).grasp_axis is not None


def grasp_in_zone(env: ManagerBasedEnv) -> bool:
    """The env config's ``grasp_in_zone``: the pads close anywhere in the object's :attr:`~GraspableObject.grasp_zone`.

    The hammer's handle, clear of the head. Overrides :func:`grasp_anywhere`. Off, or for an object
    without a grasp zone: :func:`grasp_anywhere` decides.
    """
    return bool(getattr(env.cfg, "grasp_in_zone", False)) and spec(env).grasp_zone is not None


def grasp_slides(env: ManagerBasedEnv) -> bool:
    """The grasp point slides along the grasp axis with the gripper: :func:`grasp_in_zone` or :func:`grasp_anywhere`."""
    return grasp_in_zone(env) or grasp_anywhere(env)


def grasp_range(env: ManagerBasedEnv) -> tuple[float, float]:
    """``(back, forward)`` along the grasp axis from the grasp point where the pads may close [m].

    The object's :attr:`~GraspableObject.grasp_zone` with :func:`grasp_in_zone`, else its
    :attr:`~GraspableObject.grasp_span`. Only for an object with a grasp axis.
    """
    obj = spec(env)
    return obj.grasp_zone if grasp_in_zone(env) else obj.grasp_span


def place_in_bin(env: ManagerBasedEnv) -> bool:
    """The env config's ``place_in_bin``: the object is lowered level, at the place target, and let go at most
    :data:`PLACE_HEIGHT` over the bin floor.

    Off, it is let go anywhere up to :data:`layout.BIN_RELEASE_HEIGHT` over the rim, at any tilt, and drops.
    """
    return bool(getattr(env.cfg, "place_in_bin", False))


def grasp_aligned(env: ManagerBasedEnv) -> bool:
    """The env config's ``grasp_aligned``: the jaw must close across the grasp axis (the rule and the approach reward).

    Off, any jaw orientation will do: what holds the object is a grasp.
    """
    return bool(getattr(env.cfg, "grasp_aligned", True))


def robot(env: ManagerBasedEnv) -> Articulation:
    return env.scene["robot"]


def target_object(env: ManagerBasedEnv) -> RigidObject:
    return env.scene["object"]


def gripper_rule(env: ManagerBasedEnv) -> ProximityGripperAction:
    """The gripper rule's action term (its state machine)."""
    return env.action_manager.get_term("gripper")


##
# Poses.
##


def tcp_pose(env: ManagerBasedEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """TCP position ``(N, 3)`` and orientation ``(N, 4)`` in the env frame."""
    arm = robot(env)
    i = _body_id(arm, TCP_BODY)
    offset = _const("tcp_offset", TCP_OFFSET, env.device).expand(env.num_envs, 3)
    pos, quat = combine_frame_transforms(
        arm.data.body_link_pos_w.torch[:, i], arm.data.body_link_quat_w.torch[:, i], offset
    )
    return pos - env.scene.env_origins, quat


def object_pose(env: ManagerBasedEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """The object body's position ``(N, 3)`` and orientation ``(N, 4)`` in the env frame."""
    obj = target_object(env)
    return obj.data.root_link_pos_w.torch - env.scene.env_origins, obj.data.root_link_quat_w.torch


def _object_point(env: ManagerBasedEnv, field: str) -> torch.Tensor:
    obj = spec(env)
    pos, quat = object_pose(env)
    point = _const(f"{obj.name}:{field}", getattr(obj, field), env.device).expand(env.num_envs, 3)
    return pos + quat_apply(quat, point)


def grasp_point(env: ManagerBasedEnv) -> torch.Tensor:
    """Where the pads close on the object, in the env frame ``(N, 3)``.

    The object's :attr:`~GraspableObject.grasp_point`; with :func:`grasp_in_zone` or
    :func:`grasp_anywhere`, the point of its grasp axis through there, within :func:`grasp_range`
    (the grasp zone, or the whole span), nearest to where the pads meet for the TCP as it is --
    the grasp moves with the gripper.
    """
    point = _object_point(env, "grasp_point")
    if not grasp_slides(env):
        return point
    back, forward = grasp_range(env)
    axis = grasp_axis(env)
    pads = tcp_pose(env)[0] + spec(env).grasp_height * tcp_approach(env)
    along = ((pads - point) * axis).sum(dim=-1).clamp(back, forward)
    return point + along.unsqueeze(-1) * axis


def tcp_approach(env: ManagerBasedEnv) -> torch.Tensor:
    """The TCP's approach axis (its +z, out of the gripper towards what it grasps), env frame ``(N, 3)``."""
    z = _const("unit_z", (0.0, 0.0, 1.0), env.device).expand(env.num_envs, 3)
    return quat_apply(tcp_pose(env)[1], z)


def grasp_target(env: ManagerBasedEnv) -> torch.Tensor:
    """Where the TCP goes to grasp ``(N, 3)``: the grasp height back along the approach axis from the grasp point.

    Pointing straight down, that is straight above the grasp point. Tilted, the
    TCP stands off the grasp point along its own approach axis by the same
    height: the pad tips' travel as the jaw closes is along that axis.
    """
    return grasp_point(env) - spec(env).grasp_height * tcp_approach(env)


def object_center(env: ManagerBasedEnv) -> torch.Tensor:
    """Centre of the object's bounding box in the env frame ``(N, 3)``."""
    return _object_point(env, "box_center")


def object_corners(env: ManagerBasedEnv) -> torch.Tensor:
    """The 8 corners of the object's oriented bounding box in the env frame ``(N, 8, 3)``."""
    obj = spec(env)
    pos, quat = object_pose(env)
    center = _const(f"{obj.name}:box_center", obj.box_center, env.device)
    half = _const(f"{obj.name}:box_half", obj.box_half, env.device)
    corners_b = center + _CORNER_SIGNS.to(env.device) * half
    corners = quat_apply(quat.unsqueeze(1).expand(-1, 8, 4), corners_b.expand(env.num_envs, 8, 3))
    return pos.unsqueeze(1) + corners


def object_tilt(env: ManagerBasedEnv) -> torch.Tensor:
    """How far the object is tilted off how it rests [rad] ``(N,)``: the angle between its resting "up" and the world's.

    0 lying as it was laid on the table or a board, whatever its yaw.
    """
    obj = spec(env)
    key = (f"{obj.name}:up_b", torch.device(env.device))
    if key not in _consts:
        rest = torch.tensor(obj.resting_body.rot, dtype=torch.float32, device=env.device)
        _consts[key] = quat_apply_inverse(rest.unsqueeze(0), torch.tensor([[0.0, 0.0, 1.0]], device=env.device))[0]
    up = quat_apply(object_pose(env)[1], _consts[key].expand(env.num_envs, 3))
    # atan2, not acos: acos(z) is off by ~3e-4 rad in float32 right where it matters, near level.
    return torch.atan2(torch.linalg.norm(up[:, :2], dim=-1), up[:, 2])


def object_speed(env: ManagerBasedEnv) -> torch.Tensor:
    return torch.linalg.norm(target_object(env).data.root_lin_vel_w.torch, dim=-1)


##
# Grasp geometry.
##


def tcp_yaw(env: ManagerBasedEnv) -> torch.Tensor:
    """Heading of the TCP's x axis in the env frame [rad]. The jaw closes across it."""
    return x_axis_yaw(tcp_pose(env)[1])


def object_yaw(env: ManagerBasedEnv) -> torch.Tensor:
    """Heading of the object's grasp axis in the env frame [rad]; 0 for an object that is round from above."""
    obj = spec(env)
    if obj.grasp_axis is None:
        return torch.zeros(env.num_envs, device=env.device)
    axis = _const(f"{obj.name}:grasp_axis", obj.grasp_axis, env.device).expand(env.num_envs, 3)
    heading = quat_apply(object_pose(env)[1], axis)
    return torch.atan2(heading[:, 1], heading[:, 0])


def grasp_yaw_error(env: ManagerBasedEnv) -> torch.Tensor:
    """TCP yaw minus the grasp axis's yaw [rad], wrapped into ``[-pi/2, pi/2)``; 0 for round objects.

    Modulo a half turn, because a parallel jaw looks the same turned by 180 deg:
    either way round is a correct grasp.
    """
    if spec(env).grasp_axis is None:
        return torch.zeros(env.num_envs, device=env.device)
    return wrap_half_turn(tcp_yaw(env) - object_yaw(env))


def grasp_axis(env: ManagerBasedEnv) -> torch.Tensor:
    """The object's grasp axis in the env frame ``(N, 3)``; zeros for an object that is round from above."""
    obj = spec(env)
    if obj.grasp_axis is None:
        return torch.zeros(env.num_envs, 3, device=env.device)
    axis = _const(f"{obj.name}:grasp_axis", obj.grasp_axis, env.device).expand(env.num_envs, 3)
    return quat_apply(object_pose(env)[1], axis)


def grasp_align_error(env: ManagerBasedEnv) -> torch.Tensor:
    """How far the fingers are turned off parallel to the grasp axis [rad], in ``[0, pi/2]``.

    0 for a round object, or when :func:`grasp_aligned` is off: no orientation is wrong then.

    The jaw closes along the TCP's y axis, so a grasp needs that axis at right
    angles to the grasp axis -- the fingers parallel to it, one each side. This is
    how far it is off that, ``asin(|tcp_y . axis|)``: the one orientation error a
    grasp has. Both other turns grasp as well: rolling about the grasp axis, and
    pitching about the closing axis -- the gripper tipped in towards a shelf
    board along the handle. With the gripper pointing down and the grasp axis
    level, it is ``|grasp_yaw_error|``.
    """
    if spec(env).grasp_axis is None or not grasp_aligned(env):
        return torch.zeros(env.num_envs, device=env.device)
    y = _const("unit_y", (0.0, 1.0, 0.0), env.device).expand(env.num_envs, 3)
    tcp_y = quat_apply(tcp_pose(env)[1], y)
    return torch.asin((tcp_y * grasp_axis(env)).sum(dim=-1).abs().clamp(max=1.0))


def grasp_distance(env: ManagerBasedEnv) -> torch.Tensor:
    """TCP to grasp target [m]."""
    return torch.linalg.norm(tcp_pose(env)[0] - grasp_target(env), dim=-1)


def at_grasp_pose(env: ManagerBasedEnv) -> torch.Tensor:
    """The rule's close condition: TCP at the grasp target with the jaw across the grasp axis.

    The offset is taken in the TCP's own frame: across the approach axis within
    :data:`GRASP_RADIUS`, along it within :data:`GRASP_HEIGHT_TOLERANCE`.
    Pointing down, that is horizontal and vertical.
    """
    pos, quat = tcp_pose(env)
    offset = quat_apply_inverse(quat, pos - grasp_target(env))
    across = torch.linalg.norm(offset[:, :2], dim=-1) < GRASP_RADIUS
    along = offset[:, 2].abs() < GRASP_HEIGHT_TOLERANCE
    return across & along & (grasp_align_error(env) < GRASP_YAW_TOLERANCE)


##
# The way in on a shelf board.
##

SHELF_APPROACH_TILT = math.radians(70.0)
"""On a shelf board the gripper comes in tilted this far off straight down, in along the handle [rad]...

Pointing down, the wrist (~0.41 m above the TCP) hits the board above the middle one long before the pads reach
the handle (:data:`layout.SHELF_REACH_Y`). 70 deg is the scripted probe's (``scripts/check_pick_to_bin.py``)
for the middle board: 45-50 deg grasp more often but run the elbow into its stretched singularity. On the
bottom board too: 70 deg closed the jaw most often there (:data:`layout.SHELF_BOTTOM_SPAWN_FAR_Y`)."""

SHELF_TOP_APPROACH_TILT = math.radians(85.0)
"""...but on the top board this far [rad]: the scripted probe's for it (:data:`layout.SHELF_TOP_SPAWN_FAR_Y`).

0.80 m over the robot's base, the wrist cannot get high enough to come in steeper: over the whole board, the
handle towards the robot, 75/80/85 deg closed the jaw on it in 31/46/54% of the tries. At 90 deg the arm
action's ``max_tilt`` holds the gripper just short of the target, and the scripted probe never got there."""

SHELF_HOVER = 0.08
"""The pre-grasp pose stands off the grasp target this far back along the approach [m]."""

SHELF_STAGE_BACK = 0.25
"""The stage point, where the gripper lines up before going in, is this far out in front of the pre-grasp pose,
horizontally [m]..."""

SHELF_TOP_STAGE_BACK = 0.12
"""...but on the top board this far [m]. Near-horizontal there, 0.25 m out puts the wrist within the arm action's
keep-out round J1 for a hammer at the robot's end of the board, and the TCP never gets to the stage point.
The scripted probe closed the jaw in 42/55 tries at 0.12 m, 27/55 at 0.08 m and 34/46 at 0.16 m (85 deg)."""

SHELF_BOTTOM_STAGE_BACK = 0.08
"""...and on the bottom board this far [m]. Handle first at 55-75 deg (600 tries), the scripted probe closed the
jaw in 90% of the tries from 0.08 m out, 82% from 0.12 m and 75% from 0.16 m; at 70 deg 98%, 90% and 92%.
From 0.25 m, the middle board's, 42% against 62% from 0.12 m (70-88 deg, either way round, 500 tries)."""

SHELF_STAGE_RADIUS = 0.03
"""Staged: the TCP within this of the stage point [m]..."""

SHELF_STAGE_TILT = math.radians(10.0)
"""...and its approach axis within this of :func:`shelf_approach` [rad]."""


def on_top_board(env: ManagerBasedEnv) -> torch.Tensor:
    """The object was laid on the top shelf board this episode (:func:`spawn_zone`), ``(N,)`` bool."""
    names = [zone.name for zone in layout.SPAWN_ZONES]
    return spawn_zone(env) == (names.index("shelf_top") if "shelf_top" in names else -2)


def on_bottom_board(env: ManagerBasedEnv) -> torch.Tensor:
    """The object was laid on the bottom shelf board this episode (:func:`spawn_zone`), ``(N,)`` bool."""
    names = [zone.name for zone in layout.SPAWN_ZONES]
    return spawn_zone(env) == (names.index("shelf_bottom") if "shelf_bottom" in names else -2)


def on_table(env: ManagerBasedEnv) -> torch.Tensor:
    """The object was laid in one of the table's spawn zones this episode (:func:`spawn_zone`), ``(N,)`` bool.

    False until the first reset, or for a task that lays the object some other way."""
    table = [i for i, zone in enumerate(layout.SPAWN_ZONES) if zone.surface_z == layout.TABLE_TOP_Z]
    return torch.isin(spawn_zone(env), torch.tensor(table, device=env.device))


def shelf_approach(env: ManagerBasedEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """The approach axis to grasp from on a shelf board, and the horizontal way in, env frame ``(N, 3)`` each.

    In: the handle's horizontal direction, whichever way along it points into the shelf (the env's +x: every
    board is reached into along +x); straight in for a round object. Tilted along the handle the gripper only
    pitches about the closing axis, so both pads stay level over the board. The approach: :data:`SHELF_APPROACH_TILT`
    (on the top board :data:`SHELF_TOP_APPROACH_TILT`) off straight down, towards that. On the table
    (:func:`on_table`): straight down, as the scripted probe picks there.
    """
    unit_x = _const("unit_x", (1.0, 0.0, 0.0), env.device).expand(env.num_envs, 3)
    down = -_const("unit_z", (0.0, 0.0, 1.0), env.device).expand(env.num_envs, 3)
    inward = grasp_axis(env) * _const("horizontal", (1.0, 1.0, 0.0), env.device)
    norm = torch.linalg.norm(inward, dim=-1, keepdim=True)
    inward = torch.where(norm > 0.5, inward / norm.clamp(min=1e-6), unit_x)
    inward = inward * torch.where(inward[:, :1] < 0.0, -1.0, 1.0)
    tilt = torch.where(on_top_board(env), SHELF_TOP_APPROACH_TILT, SHELF_APPROACH_TILT)
    tilt = torch.where(on_table(env), 0.0, tilt).unsqueeze(-1)
    approach = torch.cos(tilt) * down + torch.sin(tilt) * inward
    return approach, inward


def shelf_stage_point(env: ManagerBasedEnv) -> torch.Tensor:
    """Where the TCP lines up before going in on a shelf board ``(N, 3)``, env frame.

    The scripted probe's way in: :data:`SHELF_STAGE_BACK` (on the top board :data:`SHELF_TOP_STAGE_BACK`, on the
    bottom one :data:`SHELF_BOTTOM_STAGE_BACK`) out
    in front of the pre-grasp pose, which is :data:`SHELF_HOVER` back along :func:`shelf_approach` from the
    grasp target at the middle of the grasp zone. From there the TCP goes in tilted, and the wrist clears the
    board above.
    """
    approach, inward = shelf_approach(env)
    back, forward = grasp_range(env) if grasp_slides(env) else (0.0, 0.0)
    middle = _object_point(env, "grasp_point") + (back + forward) / 2.0 * grasp_axis(env)
    stage_back = torch.where(on_bottom_board(env), SHELF_BOTTOM_STAGE_BACK, SHELF_STAGE_BACK)
    stage_back = torch.where(on_top_board(env), SHELF_TOP_STAGE_BACK, stage_back).unsqueeze(-1)
    return middle - (spec(env).grasp_height + SHELF_HOVER) * approach - stage_back * inward


def shelf_tilt_error(env: ManagerBasedEnv) -> torch.Tensor:
    """The angle between the TCP's approach axis and :func:`shelf_approach` [rad], in ``[0, pi]``."""
    tcp = tcp_approach(env)
    want = shelf_approach(env)[0]
    return torch.atan2(torch.linalg.norm(torch.linalg.cross(tcp, want), dim=-1), (tcp * want).sum(dim=-1))


def shelf_staged(env: ManagerBasedEnv) -> torch.Tensor:
    """The TCP at the stage point (:data:`SHELF_STAGE_RADIUS`), tilted for the way in (:data:`SHELF_STAGE_TILT`)."""
    near = torch.linalg.norm(tcp_pose(env)[0] - shelf_stage_point(env), dim=-1) < SHELF_STAGE_RADIUS
    return near & (shelf_tilt_error(env) < SHELF_STAGE_TILT)


def started_on_the_way_in(env: ManagerBasedEnv) -> torch.Tensor:
    """The episode started part way in, on a shelf board past the stage point or on the table on the way down to
    the handle (:class:`~.events.StartOnTheWayIn`).

    ``(N,)`` bool, set at every reset by that event; False for a task without it. Such an episode counts as
    staged from its first step.
    """
    started = getattr(env, "_started_on_the_way_in", None)
    if started is None:
        started = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env._started_on_the_way_in = started
    return started


##
# The jaw.
##


def _finger(env: ManagerBasedEnv) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    arm = robot(env)
    j = _joint_id(arm, GRIPPER_JOINT)
    return arm.data.joint_pos.torch[:, j], arm.data.joint_vel.torch[:, j], arm.data.joint_pos_target.torch[:, j]


def jaw_stalled(env: ManagerBasedEnv, blocked_margin: float = 0.05, stall_speed: float = 0.1) -> torch.Tensor:
    """``finger_joint`` stopped short of its target: something is between the pads.

    The same stall test as :func:`techtory_cobotta_isaaclab.robot.payload_wrench`.
    """
    pos, vel, target = _finger(env)
    return (target - pos > blocked_margin) & (vel.abs() < stall_speed)


def jaw_closed_on_nothing(env: ManagerBasedEnv, margin: float = 0.04) -> torch.Tensor:
    """The jaw has closed almost completely: whatever it closed on, it was not the object."""
    return _finger(env)[0] > GRIPPER_CLOSED - margin


def jaw_position(env: ManagerBasedEnv) -> torch.Tensor:
    return _finger(env)[0]


##
# Episode milestones.
##


def object_grasped(env: ManagerBasedEnv) -> torch.Tensor:
    """Rule closed, jaw stalled at the object's width, and the object between the pads.

    Closing on air, on the table, or squeezing the object out of the jaw is not a grasp.
    The object's width is :attr:`~GraspableObject.jaw_on_object`, measured across
    its grasp point; gripped elsewhere or any way round (:func:`grasp_slides`,
    :func:`grasp_aligned`), the part between the pads can be wider or narrower --
    the handle is 15 mm thick and 21-27 mm wide, so tilted about it the jaw closes
    on 15-30 mm -- so then any stall short of :func:`jaw_closed_on_nothing` counts.
    """
    near = torch.linalg.norm(tcp_pose(env)[0] - grasp_point(env), dim=-1) < JAW_RADIUS
    jaw = jaw_position(env)
    if grasp_slides(env) or not grasp_aligned(env):
        on_object = ~jaw_closed_on_nothing(env)
    else:
        low, high = spec(env).jaw_on_object
        on_object = (jaw > low) & (jaw < high)
    return gripper_rule(env).closed & jaw_stalled(env) & near & on_object


def spawn_surface_z(env: ManagerBasedEnv) -> torch.Tensor:
    """The top of the surface the object was laid on this episode, ``(N,)`` [m]: the table or a shelf board.

    Set at every reset (:func:`~.events.reset_object_in_spawn_zone`). Until the first reset: the table.
    """
    surface = getattr(env, "_spawn_surface_z", None)
    if surface is None:
        surface = torch.full((env.num_envs,), layout.TABLE_TOP_Z, device=env.device)
        env._spawn_surface_z = surface
    return surface


def spawn_zone(env: ManagerBasedEnv) -> torch.Tensor:
    """Which of :data:`layout.SPAWN_ZONES` the object was laid in this episode, ``(N,)``, as an index.

    Set at every reset (:func:`~.events.reset_object_in_spawn_zone`). Until the first reset, or for a
    task that lays the object some other way: -1.
    """
    zone = getattr(env, "_spawn_zone", None)
    if zone is None:
        zone = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        env._spawn_zone = zone
    return zone


def object_lift(env: ManagerBasedEnv) -> torch.Tensor:
    """How far the object's lowest corner is above where it rested at reset -- table or shelf board [m]."""
    return object_corners(env)[..., 2].amin(dim=1) - (spawn_surface_z(env) + spec(env).rest_clearance)


def object_picked(env: ManagerBasedEnv) -> torch.Tensor:
    """Grasped **and** lifted :data:`PICK_LIFT` off its surface: a squeeze on the table is not a pick."""
    return object_grasped(env) & (object_lift(env) > PICK_LIFT)


def object_held(env: ManagerBasedEnv) -> torch.Tensor:
    """Picked, and the rule still holds the jaw closed on it: the object is being carried.

    The rule's own state, not :func:`object_grasped`: that reads the jaw's speed,
    which jitters under load while carrying (~10% of carrying steps, measured
    with a trained policy). A slip is the rule seeing the jaw close on nothing,
    which reopens it.
    """
    rule = gripper_rule(env)
    return rule.closed & rule.picked_ever


##
# The wrist force/torque sensor.
##

_ARM_BODY_PREFIX = "cobotta_pro_"
"""The arm's links; every other body of the robot is the gripper, hanging from the wrist F/T sensor."""


def _gripper_mass(env: ManagerBasedEnv) -> torch.Tensor:
    key = ("gripper_mass", torch.device(env.device))
    if key not in _consts:
        arm = robot(env)
        ids = [i for i, name in enumerate(arm.body_names) if not name.startswith(_ARM_BODY_PREFIX)]
        _consts[key] = arm.data.body_mass.torch[:, ids].sum(dim=-1).to(env.device)
    return _consts[key]


def wrist_static_force(env: ManagerBasedEnv) -> torch.Tensor:
    """What the wrist F/T reads with nothing touching [N] ``(N, 3)``, in its frame and sign (load on the arm).

    The gripper's weight (1.0 kg as authored), plus the object's while the jaw
    holds it (:func:`object_held`, or :func:`object_grasped` before the lift
    counts as a pick). The arm's own accelerations (TCP at most 0.5 m/s^2) add
    well under 1 N and are left out.
    """
    arm = robot(env)
    ft_quat = arm.data.body_link_quat_w.torch[:, _body_id(arm, FT_BODY)]
    gravity = _const("gravity", env.sim.cfg.gravity, env.device).expand(env.num_envs, 3)
    gravity_ft = quat_apply_inverse(ft_quat, gravity)
    held = object_held(env) | object_grasped(env)
    mass = _gripper_mass(env) + held.float() * target_object(env).data.body_mass.torch[:, 0].to(env.device)
    return mass.unsqueeze(-1) * gravity_ft


def _inside(points_xy: torch.Tensor, box: Box2D, env: ManagerBasedEnv) -> torch.Tensor:
    center = _const(f"box_c:{box}", box.center, env.device)
    half = _const(f"box_h:{box}", box.half, env.device)
    return ((points_xy - center).abs() <= half).all(dim=-1)


def place_zone(env: ManagerBasedEnv) -> Box2D:
    """Where a place target can be: the object's centre there keeps every corner over the footprint at any yaw."""
    return layout.BIN_FOOTPRINT.shrunk(spec(env).footprint_radius)


def place_target(env: ManagerBasedEnv) -> torch.Tensor:
    """Where this episode's object goes, env frame ``(N, 3)``: its centre is carried here, then let go.

    x and y are drawn inside :func:`place_zone` at every reset
    (:func:`~.events.reset_place_target_in_bin`); z is :data:`layout.BIN_TARGET`'s,
    12 cm over the rim. Until the first reset: the bin's centre.
    """
    target = getattr(env, "_place_target", None)
    if target is None:
        target = torch.tensor(layout.BIN_TARGET, device=env.device).repeat(env.num_envs, 1)
        env._place_target = target
    return target


def place_rest_target(env: ManagerBasedEnv) -> torch.Tensor:
    """Where the object's box centre is once set down at the place target, env frame ``(N, 3)``.

    :func:`place_target`'s x and y; z is the box centre's height when the object lies on the bin floor as it
    rests on the table.
    """
    obj = spec(env)
    key = (f"{obj.name}:rest_center_height", torch.device(env.device))
    if key not in _consts:
        corners = obj.corners(obj.resting_body)
        height = sum(c[2] for c in corners) / len(corners) - layout.TABLE_TOP_Z
        _consts[key] = torch.tensor(layout.BIN_FLOOR_Z + height, device=env.device)
    target = place_target(env).clone()
    target[:, 2] = _consts[key]
    return target


def place_error(env: ManagerBasedEnv) -> torch.Tensor:
    """Object centre to the place target, seen from above [m]."""
    return torch.linalg.norm(object_center(env)[:, :2] - place_target(env)[:, :2], dim=-1)


def object_over_bin(env: ManagerBasedEnv) -> torch.Tensor:
    """The rule's release condition: every corner over :data:`layout.BIN_FOOTPRINT`, within the release height,
    and the centre within :data:`PLACE_TOLERANCE` of the place target.

    The release height: the lowest corner from the rim up to :data:`layout.BIN_RELEASE_HEIGHT` over it -- or,
    with :func:`place_in_bin`, at most :data:`PLACE_HEIGHT` over the bin floor with the object level
    (:data:`PLACE_LEVEL_TOLERANCE`): lowered into the bin, a short level drop.
    """
    corners = object_corners(env)
    lowest = corners[..., 2].amin(dim=1)
    over = _inside(corners[..., :2], layout.BIN_FOOTPRINT, env).all(dim=1)
    if place_in_bin(env):
        height = (lowest <= layout.BIN_FLOOR_Z + PLACE_HEIGHT) & (object_tilt(env) < PLACE_LEVEL_TOLERANCE)
    else:
        height = (lowest >= layout.BIN_RIM_Z) & (lowest <= layout.BIN_RIM_Z + layout.BIN_RELEASE_HEIGHT)
    return over & height & (place_error(env) < PLACE_TOLERANCE)


def object_over_footprint(env: ManagerBasedEnv) -> torch.Tensor:
    """Every corner of the object over :data:`layout.BIN_FOOTPRINT`, seen from above, at any height."""
    return _inside(object_corners(env)[..., :2], layout.BIN_FOOTPRINT, env).all(dim=1)


def object_near_bin(env: ManagerBasedEnv) -> torch.Tensor:
    """The object is in the bin's vicinity: approaching it, before the rule can release."""
    vicinity = Box2D(layout.BIN_INTERIOR.center, tuple(h + NEAR_BIN_MARGIN for h in layout.BIN_INTERIOR.half))
    lowest = object_corners(env)[..., 2].amin(dim=1)
    return _inside(object_center(env)[:, :2], vicinity, env) & (lowest < layout.BIN_RIM_Z + NEAR_BIN_HEIGHT)


def object_above_bin(env: ManagerBasedEnv) -> torch.Tensor:
    """Every corner over :data:`layout.BIN_FOOTPRINT`, the lowest above the rim but less than :data:`NEAR_BIN_HEIGHT`.

    The release condition (:func:`object_over_bin`) with a looser height and no
    place target: what is left is to centre the object on the target and lower it. Unlike :func:`object_near_bin`, the
    object is not beside the bin: a policy paid for the vicinity learnt to park
    the object over the pallet's near corner, outside the footprint, and stay.
    """
    corners = object_corners(env)
    lowest = corners[..., 2].amin(dim=1)
    over = _inside(corners[..., :2], layout.BIN_FOOTPRINT, env).all(dim=1)
    return over & (lowest >= layout.BIN_RIM_Z) & (lowest < layout.BIN_RIM_Z + NEAR_BIN_HEIGHT)


def object_in_bin(env: ManagerBasedEnv, tolerance: float = 0.005) -> torch.Tensor:
    """Every corner inside the pallet's walls, the lowest one below the rim."""
    corners = object_corners(env)
    interior = Box2D(layout.BIN_INTERIOR.center, tuple(h + tolerance for h in layout.BIN_INTERIOR.half))
    inside = _inside(corners[..., :2], interior, env).all(dim=1)
    return inside & (corners[..., 2].amin(dim=1) < layout.BIN_RIM_Z)


def object_placed(env: ManagerBasedEnv) -> torch.Tensor:
    """In the bin (:func:`object_in_bin`) with its centre within :data:`PLACED_TOLERANCE` of the place target."""
    return object_in_bin(env) & (place_error(env) < PLACED_TOLERANCE)


def place_target_distance(env: ManagerBasedEnv) -> torch.Tensor:
    """Object centre to the place target [m]."""
    return torch.linalg.norm(object_center(env) - place_target(env), dim=-1)
