# Copyright (c) 2026, Fraunhofer IPA.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Yaw and orientation helpers for a gripper that points straight down -- or, for the 6-D action, tilts.

Shared by :mod:`.tcp_action` (which drives the arm) and the hammer-to-bin task
(which reads the same angles), so every term agrees on what "yaw" means.

Plain torch, no ``pxr``: safe to import before Kit starts.

The TCP frame is ``base_link``'s, moved 0.25 m along its +z, the approach axis.
The RG6's pads sit at -/+ y of that frame, so the jaw closes along the TCP's y
axis. "Pointing down" is a half turn about the robot base's x axis, and the
TCP's *yaw* is the heading of its x axis in the base's x/y plane.
"""

from __future__ import annotations

import math

import torch

from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_inv, quat_mul

__all__ = [
    "POINTING_DOWN",
    "approach_tilt",
    "keep_wrist_out",
    "limit_tilt",
    "quat_from_rotvec",
    "rate_limit",
    "rotvec_from_quat",
    "smooth_step",
    "step_pose_target",
    "step_target",
    "tilt_back",
    "top_down_quat",
    "wrap_half_turn",
    "wrap_to_pi",
    "wrist_point",
    "x_axis_yaw",
]

POINTING_DOWN: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
"""TCP orientation ``(x, y, z, w)`` at yaw 0: a half turn about x, approach axis along -z."""


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles [rad] into ``[-pi, pi)``."""
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def wrap_half_turn(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles [rad] into ``[-pi/2, pi/2)``: equal modulo a half turn.

    For things that look the same turned by 180 deg -- a parallel jaw, a handle.
    """
    return torch.remainder(angle + math.pi / 2.0, math.pi) - math.pi / 2.0


def x_axis_yaw(quat: torch.Tensor) -> torch.Tensor:
    """Heading [rad] of a frame's x axis in its parent's x/y plane. ``quat`` is ``(..., 4)``, ``(x, y, z, w)``."""
    x_axis = torch.zeros(*quat.shape[:-1], 3, device=quat.device, dtype=quat.dtype)
    x_axis[..., 0] = 1.0
    heading = quat_apply(quat, x_axis)
    return torch.atan2(heading[..., 1], heading[..., 0])


def top_down_quat(yaw: torch.Tensor) -> torch.Tensor:
    """TCP orientation ``(N, 4)`` pointing down with its x axis at ``yaw`` [rad], in the robot base frame."""
    zeros = torch.zeros_like(yaw)
    down = torch.tensor(POINTING_DOWN, device=yaw.device, dtype=yaw.dtype).expand(yaw.shape[0], 4)
    return quat_mul(quat_from_euler_xyz(zeros, zeros, yaw), down)


def step_target(
    target_pos: torch.Tensor,
    target_yaw: torch.Tensor,
    tcp_pos: torch.Tensor,
    tcp_yaw: torch.Tensor,
    delta: torch.Tensor,
    max_lead_pos: float,
    max_lead_yaw: float,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move a commanded TCP target by ``delta = [dx, dy, dz, dyaw]`` ``(N, 4)``.

    The result leads the actual TCP by at most ``max_lead_pos`` per axis [m] and
    ``max_lead_yaw`` [rad], so it cannot run away while the arm is blocked, and
    its position stays inside ``workspace = (lower, upper)`` when one is given.

    Returns:
        The new target position ``(N, 3)`` and yaw ``(N,)``.
    """
    lead = (target_pos + delta[:, :3] - tcp_pos).clamp(-max_lead_pos, max_lead_pos)
    lead_yaw = wrap_to_pi(target_yaw + delta[:, 3] - tcp_yaw).clamp(-max_lead_yaw, max_lead_yaw)
    pos = tcp_pos + lead
    if workspace is not None:
        pos = torch.maximum(torch.minimum(pos, workspace[1]), workspace[0])
    return pos, wrap_to_pi(tcp_yaw + lead_yaw)


def rate_limit(current: torch.Tensor, desired: torch.Tensor, max_step: torch.Tensor) -> torch.Tensor:
    """Move ``current`` towards ``desired`` by at most ``max_step`` per element."""
    return current + (desired - current).clamp(-max_step, max_step)


def smooth_step(
    previous_step: torch.Tensor, error: torch.Tensor, max_step: torch.Tensor, max_step_change: torch.Tensor
) -> torch.Tensor:
    """This tick's move towards ``error`` under a speed and an acceleration limit.

    Per element, in units per tick: the step is at most ``max_step`` (velocity x
    dt) and differs from ``previous_step`` by at most ``max_step_change``
    (acceleration x dt^2). It is also never more than what still lets it stop
    within ``error`` after this tick, so the target is approached on a
    trapezoidal profile and not overshot. A plain clip on the step change would
    carry the speed past the goal and oscillate around it.

    The stopping bound is the discrete one: braking from a step ``s`` by ``a``
    per tick covers ``s^2 / 2a - s / 2`` more, so ``s + s^2 / 2a - s / 2 <= |error|``
    gives ``s <= (-a + sqrt(a^2 + 8 a |error|)) / 2``. The continuous
    ``sqrt(2 a |error|)`` overshoots by about one tick's step.
    """
    a = max_step_change
    stopping = 0.5 * (torch.sqrt(a * a + 8.0 * a * error.abs()) - a)
    reach = torch.minimum(torch.minimum(error.abs(), max_step), stopping)
    desired = torch.sign(error) * reach
    return torch.maximum(torch.minimum(desired, previous_step + max_step_change), previous_step - max_step_change)


##
# Full orientation, for the 6-D action.
##


def quat_from_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    """Quaternion ``(..., 4)``, ``(x, y, z, w)``, of the rotation vector ``rotvec`` ``(..., 3)`` [rad]."""
    angle = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    half = 0.5 * angle
    # sin(angle / 2) / angle, by its series near 0
    scale = torch.where(angle > 1e-6, torch.sin(half) / angle.clamp(min=1e-6), 0.5 - angle * angle / 48.0)
    return torch.cat([rotvec * scale, torch.cos(half)], dim=-1)


def rotvec_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """Rotation vector ``(..., 3)`` [rad] of ``quat`` ``(..., 4)``, ``(x, y, z, w)``: the short way, |angle| <= pi."""
    quat = torch.where(quat[..., 3:] < 0.0, -quat, quat)
    sin_half = torch.linalg.norm(quat[..., :3], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sin_half, quat[..., 3:])
    scale = torch.where(sin_half > 1e-6, angle / sin_half.clamp(min=1e-6), torch.full_like(angle, 2.0))
    return quat[..., :3] * scale


def approach_tilt(quat: torch.Tensor) -> torch.Tensor:
    """Angle [rad] between the TCP's approach axis (its +z) and straight down. 0 is top-down."""
    z = torch.zeros(*quat.shape[:-1], 3, device=quat.device, dtype=quat.dtype)
    z[..., 2] = 1.0
    approach = quat_apply(quat, z)
    return torch.acos((-approach[..., 2]).clamp(-1.0, 1.0))


def tilt_back(quat: torch.Tensor, angle: torch.Tensor | float) -> torch.Tensor:
    """``quat`` ``(N, 4)`` turned back the shortest way towards straight down by ``angle`` [rad], never past it.

    ``angle`` is a float or ``(N,)``; a negative one turns nothing.
    """
    z = torch.zeros(quat.shape[0], 3, device=quat.device, dtype=quat.dtype)
    z[:, 2] = 1.0
    approach = quat_apply(quat, z)
    tilt = torch.acos((-approach[:, 2]).clamp(-1.0, 1.0))
    # Turning the approach axis towards down is a turn about approach x down.
    axis = torch.linalg.cross(approach, -z)
    norm = torch.linalg.norm(axis, dim=-1, keepdim=True)
    fallback = torch.zeros_like(axis)
    fallback[:, 0] = 1.0  # pointing straight up: any horizontal axis will do
    axis = torch.where(norm > 1e-6, axis / norm.clamp(min=1e-6), fallback)
    turn = torch.minimum(tilt, torch.as_tensor(angle, device=quat.device, dtype=quat.dtype)).clamp(min=0.0)
    return quat_mul(quat_from_rotvec(axis * turn.unsqueeze(-1)), quat)


def limit_tilt(quat: torch.Tensor, max_tilt: float) -> torch.Tensor:
    """``quat`` ``(N, 4)`` turned back the shortest way, so its approach axis is at most ``max_tilt`` [rad] off down."""
    return tilt_back(quat, approach_tilt(quat) - max_tilt)


def wrist_point(pos: torch.Tensor, quat: torch.Tensor, lever: float) -> torch.Tensor:
    """The point ``lever`` [m] back along the approach axis from a TCP at ``pos`` ``(N, 3)``, ``quat`` ``(N, 4)``."""
    z = torch.zeros_like(pos)
    z[:, 2] = 1.0
    return pos - lever * quat_apply(quat, z)


def keep_wrist_out(
    pos: torch.Tensor, quat: torch.Tensor, tcp_pos: torch.Tensor, tcp_quat: torch.Tensor, lever: float, radius: float
) -> torch.Tensor:
    """``pos`` ``(N, 3)`` moved out horizontally until the pose's :func:`wrist_point` is ``radius`` [m] off the z axis.

    The orientation ``quat`` stays: the TCP moves out, not the gripper upright. A wrist point right on
    the axis goes out the way the actual TCP's (``tcp_pos``, ``tcp_quat``) lies, or along +x.
    """
    wrist = wrist_point(pos, quat, lever)[:, :2]
    r = torch.linalg.norm(wrist, dim=-1, keepdim=True)
    arm = wrist_point(tcp_pos, tcp_quat, lever)[:, :2]
    arm_r = torch.linalg.norm(arm, dim=-1, keepdim=True)
    plus_x = torch.zeros_like(arm)
    plus_x[:, 0] = 1.0
    away = torch.where(arm_r > 1e-6, arm / arm_r.clamp(min=1e-6), plus_x)
    away = torch.where(r > 1e-6, wrist / r.clamp(min=1e-6), away)
    push = (radius - r).clamp(min=0.0)
    return pos + torch.cat([away * push, torch.zeros_like(push)], dim=-1)


def step_pose_target(
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
    tcp_pos: torch.Tensor,
    tcp_quat: torch.Tensor,
    delta: torch.Tensor,
    max_lead_pos: float,
    max_lead_rot: float,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    max_tilt: float | None = None,
    tilt_return: float | None = None,
    wrist_lever: float = 0.41,
    wrist_keepout: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move a commanded TCP pose by ``delta = [dx, dy, dz, rx, ry, rz]`` ``(N, 6)``: a translation, a rotation vector.

    Both are in the frame the poses are given in, the rotation about the TCP's
    own position. The result leads the actual TCP by at most ``max_lead_pos``
    per axis [m] and ``max_lead_rot`` [rad] of rotation, its approach axis no
    more than ``max_tilt`` [rad] off straight down, its :func:`wrist_point`
    (``wrist_lever`` back along the approach axis) at least ``wrist_keepout``
    [m] off the frame's z axis (:func:`keep_wrist_out`), and its position
    inside ``workspace = (lower, upper)``, when those are given: the box has
    the last word. ``tilt_return`` [rad] turns the moved orientation that much
    back towards straight down (:func:`tilt_back`) before the lead is limited:
    a spring that a ``delta`` has to keep working against to hold a tilt.

    Returns:
        The new target position ``(N, 3)`` and orientation ``(N, 4)``.
    """
    lead = (target_pos + delta[:, :3] - tcp_pos).clamp(-max_lead_pos, max_lead_pos)
    pos = tcp_pos + lead
    quat = quat_mul(quat_from_rotvec(delta[:, 3:]), target_quat)
    if tilt_return is not None:
        quat = tilt_back(quat, tilt_return)
    lead_rot = rotvec_from_quat(quat_mul(quat, quat_inv(tcp_quat)))
    angle = torch.linalg.norm(lead_rot, dim=-1, keepdim=True)
    lead_rot = lead_rot * (max_lead_rot / angle.clamp(min=max_lead_rot))
    quat = quat_mul(quat_from_rotvec(lead_rot), tcp_quat)
    if max_tilt is not None:
        quat = limit_tilt(quat, max_tilt)
    quat = quat / torch.linalg.norm(quat, dim=-1, keepdim=True)
    if wrist_keepout is not None:
        pos = keep_wrist_out(pos, quat, tcp_pos, tcp_quat, wrist_lever, wrist_keepout)
    if workspace is not None:
        pos = torch.maximum(torch.minimum(pos, workspace[1]), workspace[0])
    return pos, quat
