# Copyright (c) 2026, Fraunhofer IPA.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Where everything sits in the cell, as plain numbers.

Every pose here is in the **cell frame**, which is also each environment's
origin: the workcell USD is spawned at the origin, so these are the same
coordinates ``techtory_cobotta_isaacsim/scripts/main.py`` and the workcell URDF
use. Quaternions are ``(x, y, z, w)`` -- Isaac Lab 3.x order.

Pure Python on purpose: no torch, no ``pxr``. The scene configs are imported
before Kit starts, and ``tests/test_layout.py`` checks these numbers against a
USD stage that reproduces the Isaac Sim demo's authoring.

.. note::
    An object's pose here is where its **rigid body** goes, not where its USD
    file's root prim goes. Isaac Lab's ``RigidObject`` writes ``init_state`` onto
    the body prim on every reset, so a body authored with its own offset inside
    the file (the hammer's) must have that offset folded in, or the object turns
    over on the first reset.
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

__all__ = [
    "BIN_FLOOR_Z",
    "BIN_FOOTPRINT",
    "BIN_INTERIOR",
    "BIN_RELEASE_HEIGHT",
    "BIN_RIM_Z",
    "BIN_TARGET",
    "CELL_FRAME_INNER",
    "CELL_FRAME_TOP_Z",
    "HAMMER_BODY",
    "HAMMER_BODY_OFFSET",
    "HAMMER_ON_SHELF",
    "IDENTITY",
    "PALLET",
    "PALLET_FOOTPRINT",
    "ROBOT_BASE_PLATE",
    "ROBOT_MOUNT",
    "SHELF",
    "SHELF_BOTTOM_AXIS_YAW",
    "SHELF_BOTTOM_SPAWN_FAR_Y",
    "SHELF_BOTTOM_SPAWN_ZONE",
    "SHELF_FOOTPRINT",
    "SHELF_MIDDLE_AXIS_YAW",
    "SHELF_MIDDLE_SPAWN_FAR_Y",
    "SHELF_MIDDLE_SPAWN_ZONE",
    "SHELF_PILLAR",
    "SHELF_PILLAR_TOP_Z",
    "SODA_CAN_BODY",
    "SODA_CAN_ON_SHELF",
    "SHELF_BOARD_DEPTH_ZONE",
    "SHELF_BOARD_TOPS_Z",
    "SHELF_BOARD_ZONE",
    "SHELF_REACH_Y",
    "SHELF_REACH_ZONES",
    "SHELF_SPAWN_ZONES",
    "SHELF_TOP_AXIS_YAW",
    "SHELF_TOP_SPAWN_FAR_Y",
    "SHELF_TOP_SPAWN_ZONE",
    "SPAWN_ZONE",
    "SPAWN_ZONES",
    "SPAWN_CLEARANCE",
    "SPAWN_ZONE_BIN_LEFT",
    "TABLE_BACK_LEFT_CORNER",
    "TABLE_REACH_AREA",
    "TABLE_REACH_FAR",
    "TABLE_REACH_KEEPOUT",
    "TABLE_REACH_NEAR",
    "TABLE_REACH_SECTOR",
    "TABLE_REACH_ZONE_NAME",
    "TABLE_TOP",
    "TABLE_TOP_Z",
    "Box2D",
    "Pose",
    "SpawnZone",
    "compose",
    "quat_conj",
    "quat_from_rotate_xyz_deg",
    "quat_mul",
    "quat_rotate",
    "spawn_free_fraction",
    "yaw_deg",
]

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]

IDENTITY: Quat = (0.0, 0.0, 0.0, 1.0)


class Pose(NamedTuple):
    """A rigid transform: position [m] and orientation ``(x, y, z, w)``."""

    pos: Vec3
    rot: Quat = IDENTITY


def quat_mul(a: Quat, b: Quat) -> Quat:
    """Hamilton product ``a * b`` (apply ``b`` first, then ``a``)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_rotate(q: Quat, v: Vec3) -> Vec3:
    """Rotate ``v`` by the unit quaternion ``q``."""
    x, y, z, _ = quat_mul(quat_mul(q, (v[0], v[1], v[2], 0.0)), (-q[0], -q[1], -q[2], q[3]))
    return (x, y, z)


def _axis_angle(axis: Vec3, angle_rad: float) -> Quat:
    s = math.sin(angle_rad / 2.0)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle_rad / 2.0))


def yaw_deg(yaw: float) -> Quat:
    """Rotation about +Z by ``yaw`` degrees."""
    return _axis_angle((0.0, 0.0, 1.0), math.radians(yaw))


def quat_from_rotate_xyz_deg(rx: float, ry: float, rz: float) -> Quat:
    """The rotation a USD ``xformOp:rotateXYZ`` of ``(rx, ry, rz)`` degrees authors.

    USD applies X first, then Y, then Z, which is the product ``Rz * Ry * Rx``.
    The Isaac Sim demo places its objects with exactly this op.
    """
    qx = _axis_angle((1.0, 0.0, 0.0), math.radians(rx))
    qy = _axis_angle((0.0, 1.0, 0.0), math.radians(ry))
    qz = _axis_angle((0.0, 0.0, 1.0), math.radians(rz))
    return quat_mul(qz, quat_mul(qy, qx))


def compose(parent: Pose, child: Pose) -> Pose:
    """``child`` expressed in ``parent``'s frame, returned in the frame ``parent`` is expressed in.

    The orientation comes back with ``w >= 0``; ``q`` and ``-q`` are the same rotation.
    """
    offset = quat_rotate(parent.rot, child.pos)
    pos = (parent.pos[0] + offset[0], parent.pos[1] + offset[1], parent.pos[2] + offset[2])
    rot = quat_mul(parent.rot, child.rot)
    if rot[3] < 0.0:
        rot = (-rot[0], -rot[1], -rot[2], -rot[3])
    return Pose(pos, rot)


##
# The cell.
##

ROBOT_MOUNT = Pose((-0.275, -0.24, 0.96), yaw_deg(90.0))
"""Cobotta base in the cell.

The workcell URDF chain: ``cell_link -> robot_base_plate_link`` at
``(-0.275, -0.24, 0.94)``, then ``+0.02`` m and a quarter turn to
``cobotta_pro_base_link``. The plate's top face is at z = 0.956, so 0.96 leaves
4 mm of clearance instead of burying the base in the plate.
"""

SHELF = Pose((0.60, 0.18, 0.94), yaw_deg(90.0))
"""Shelf bottom-centre, standing on the table (``shelf_`` origin in the workcell xacro).

In the shelf's own frame the three boards' top faces are at z = 0.16, 0.36 and
0.80, the boards span x in [-0.5, 0.5] and y in [-0.15, 0.15], and +y faces the
robot.
"""

##
# Objects, placed on the shelf's middle board.
##

HAMMER_ON_SHELF = Pose((0.04318, 0.0, 0.3733), quat_from_rotate_xyz_deg(90.0, 0.0, 180.0))
"""Hammer file root in the shelf frame, lying flat on the middle board.

x, y and the orientation are the Isaac Sim demo's (``spawn_objects.add_hammer``).
z is not: the demo's 0.43525 puts the hammer's lowest point 6.5 cm above the
board, so it drops -- and lands differently -- on every reset. 0.3733 leaves 3 mm.
The handle is about 1.0 m from the robot base horizontally, at the edge of the
arm's reach, exactly as in the demo.
"""

HAMMER_BODY_OFFSET = Pose((0.0, 0.0, 0.0), (0.5, 0.5, 0.5, 0.5))
"""Pose of the hammer's rigid body (``/World/hammer``) inside ``hammer1.usd``.

A quarter turn about Z (``xformOp:orient``) followed by the unit-conversion
``rotateX:unitsResolve`` of 90 deg that brought ``hammer.usd`` from Y-up.
"""

HAMMER_BODY = compose(compose(SHELF, HAMMER_ON_SHELF), HAMMER_BODY_OFFSET)
"""Where the hammer's rigid body starts, in the cell frame."""

SODA_CAN_ON_SHELF = Pose((-0.35, 0.08, 0.436))
"""Soda can standing on the middle board, towards the robot.

The can's body is its mesh, authored upright with its base 0.072 m below the
origin, so z = 0.436 stands it 4 mm above the board. It is about 0.8 m from the
robot base horizontally -- well inside the reach the hammer is at the edge of.
"""

SODA_CAN_BODY = compose(SHELF, SODA_CAN_ON_SHELF)
"""Where the soda can's rigid body starts, in the cell frame."""

##
# The table, the bin and the spawn zone, for the pick-to-bin tasks.
##


def quat_conj(q: Quat) -> Quat:
    """The inverse of the unit quaternion ``q``."""
    return (-q[0], -q[1], -q[2], q[3])


class Box2D(NamedTuple):
    """An axis-aligned rectangle in the cell frame's x/y plane [m]."""

    center: tuple[float, float]
    half: tuple[float, float]

    def shrunk(self, margin: float) -> Box2D:
        return Box2D(self.center, (self.half[0] - margin, self.half[1] - margin))

    def contains(self, x: float, y: float) -> bool:
        return abs(x - self.center[0]) <= self.half[0] and abs(y - self.center[1]) <= self.half[1]


TABLE_TOP_Z = 0.942
"""Top face of the cell's table [m]: the surface the pallet, the shelf and the robot's plate stand on.

Measured by raycasting the workcell's collision mesh: flat at 0.942 over
x in [-0.78, 0.78], y in [-0.76, 0.82]. The workcell URDF mounts the plate,
shelf and pallet at 0.94, 2 mm into it -- harmless between static colliders.
"""

TABLE_TOP = Box2D((0.0, 0.03), (0.78, 0.79))
"""The flat part of the table top, from the same raycast.

It is a slotted plate: grooves 16 mm wide and at least 12 mm deep run along x,
every 52 mm. ``WORKCELL_CFG`` explains what that means for contacts.
"""

CELL_FRAME_INNER: dict[str, float] = {"+x": 0.82, "-x": -0.82, "+y": 0.87, "-y": -0.80}
"""Inner faces of the cell's aluminium frame on each side [m]: x for the +/-x sides, y for the +/-y sides.

Measured by raycasting the workcell's collision mesh outwards from the cell's
centre. Each side is a bottom rail (table top to ~1.0 m), a top rail
(~2.0-2.04 m), corner posts and, on the +/-y sides, a middle post; the openings
in between (~70% of each side) hold glass in the real cell, which the mesh
does not have. ``CELL_GLASS_CFGS`` adds it.
"""

CELL_FRAME_TOP_Z = 2.04
"""Top of the cell's top rail [m], from the same raycast."""

ROBOT_BASE_PLATE = Box2D((-0.275, -0.24), (0.15, 0.15))
"""The robot's base plate on the table (its collision mesh spans x [-0.425, -0.125], y [-0.39, -0.09])."""

SHELF_FOOTPRINT = Box2D(SHELF.pos[:2], (0.15, 0.5))
"""The shelf's boards seen from above: the shelf frame's [-0.5, 0.5] x [-0.15, 0.15], turned 90 deg.

Centred on :data:`SHELF`, as is every shelf zone below: moving the shelf moves them all.

Its 40 mm legs stand inside this footprint (``shelf.urdf``).
"""

PALLET = Pose((-0.16, 0.3, 0.94))
"""The blue pallet ("bin"): footprint centre on the table, its frame unrotated.

From ``techtory_cobotta_workcell.urdf.xacro`` and the Isaac Sim demo's
``spawn_objects.add_pallet``. In the robot base frame this is (0.54, -0.115):
the real system's ``bin_place`` (``techtory_cobotta_system/config/poses_hammer.yaml``).
"""

PALLET_FOOTPRINT = Box2D(PALLET.pos[:2], (0.30, 0.20))
"""The pallet's outer walls seen from above (``assets/urdf/pallet.urdf``: 0.60 x 0.40 m)."""

BIN_INTERIOR = Box2D(PALLET.pos[:2], (0.285, 0.185))
"""Inside the pallet's 15 mm walls: 0.57 x 0.37 m."""

BIN_FLOOR_Z = PALLET.pos[2] + 0.015
"""Top of the pallet's floor plate [m]."""

BIN_RIM_Z = PALLET.pos[2] + 0.075
"""Top of the pallet's walls [m]."""

BIN_FOOTPRINT = BIN_INTERIOR.shrunk(0.03)
"""The interior less a 3 cm margin. The gripper only lets go once every corner
of the object is over it, so nothing is dropped across the rim."""

BIN_RELEASE_HEIGHT = 0.15
"""How far above the rim the object's lowest corner may be when it is released [m]."""

BIN_TARGET: Vec3 = (BIN_FOOTPRINT.center[0], BIN_FOOTPRINT.center[1], BIN_RIM_Z + 0.12)
"""Where the object's box centre is carried to: over the bin, 12 cm above the rim.

Above the rim on purpose. A target on the bin floor would make straight-line
distance shaping pay for dragging the object along the table into the wall.
"""

_SPAWN_ZONE_X = (-0.092, SHELF_FOOTPRINT.center[0] - SHELF_FOOTPRINT.half[0] - 0.015)
SPAWN_ZONE = Box2D((sum(_SPAWN_ZONE_X) / 2.0, -0.19), ((_SPAWN_ZONE_X[1] - _SPAWN_ZONE_X[0]) / 2.0, 0.267))
"""The fixed area of the table top where pick tasks lay their object, cell frame.

The whole object stays inside it, at any yaw: its centre is drawn from the zone
shrunk by the object's footprint radius. On the table the pallet stands on, in
front of and to the right of the robot: robot base frame x in [-0.22, 0.32],
y in [-0.71, -0.18]. It clears the base plate, the pallet and the shelf by at
least 1.5 cm (``tests/test_pick_to_bin_layout.py``); its shelf side follows
:data:`SHELF`. ``SPAWN_ZONE_MARKER_CFG`` draws it.
"""

SPAWN_ZONE_BIN_LEFT = Box2D((-0.626, 0.225), (0.149, 0.225))
"""A strip of free table on the robot's left of the bin (cell -x side), cell frame.

Between the pallet's -x wall (1.5 cm clear) and the table's flat edge at
x = -0.78: robot base frame x in [0.24, 0.69], y in [0.20, 0.50]. Narrow on
purpose -- shrunk by the hammer's 0.117 m footprint radius, its centre has only
+/-3.2 cm across it. ``SPAWN_ZONE_BIN_LEFT_MARKER_CFG`` draws it.
"""

SHELF_BOARD_TOPS_Z: dict[str, float] = {
    level: SHELF.pos[2] + z for level, z in (("bottom", 0.16), ("middle", 0.36), ("top", 0.80))
}
"""Top face of each shelf board in the cell frame [m] (the shelf frame's 0.16 / 0.36 / 0.80)."""

SHELF_BOARD_ZONE = Box2D((SHELF_FOOTPRINT.center[0] - 0.0725, SHELF_FOOTPRINT.center[1]), (0.0725, 0.445))
"""Where an object may lie on a shelf board, cell frame: the front half, the same on all three.

The board's half towards the robot (its +y in the shelf frame, the cell's -x):
from 5 mm inside the front edge (the shelf's x - 0.145) back to the board's middle
(the shelf's x), and 1.5 cm clear of the legs, which stand between the boards at the
shelf frame's x = +/-0.48 (40 mm square). Only 14.5 cm deep: the hammer fits
lying along the board, not across it -- the shelf spawns use :data:`SHELF_BOARD_DEPTH_ZONE`.

.. warning::
    With the top-down gripper the arm cannot pick from any board. The bottom
    board's 16 cm gap under the middle board is shorter than the 25 cm gripper;
    on the middle board the wrist (~0.41 m above the TCP) hits the top board and
    is past the arm's 0.90 m J2-J5 reach; the top board is out of reach in
    height alone. The boards are spawn zones on request, to train on anyway.
"""

SHELF_REACH_Y: dict[str, float] = {"bottom": 0.26, "middle": 0.31, "top": 0.21}
"""How far along each board (cell y) objects are laid [m]: the arm's reach with a tilted gripper.

Measured with the 6-D scripted probe (``scripts/check_pick_to_bin.py``, gripping the
hammer by its head along the handle, top/middle/bottom tilted 80/50/60 deg): the
gripper got to the hammer in 27/34, 43/57 and 31/41 tries with the hammer's
centre at y < 0.10, 0.20 and 0.15, and in 2/22, 3/6 and 15/54 just past that.
Each value is that centre limit plus the hammer's 0.11 m half-length along the board.
"""

SHELF_REACH_ZONES: dict[str, Box2D] = {
    level: Box2D(
        (SHELF_BOARD_ZONE.center[0], (SHELF_BOARD_ZONE.center[1] - SHELF_BOARD_ZONE.half[1] + y_max) / 2.0),
        (SHELF_BOARD_ZONE.half[0], (y_max - SHELF_BOARD_ZONE.center[1] + SHELF_BOARD_ZONE.half[1]) / 2.0),
    )
    for level, y_max in SHELF_REACH_Y.items()
}
"""Each board's measured reach, from the robot's end of the shelf to :data:`SHELF_REACH_Y`: no longer
what the boards spawn in (see :data:`SHELF_SPAWN_ZONES`), kept for reference against that measurement.
"""

SHELF_BOARD_DEPTH_ZONE = Box2D(
    (SHELF_FOOTPRINT.center[0], SHELF_BOARD_ZONE.center[1]), (SHELF_FOOTPRINT.half[0] - 0.005, SHELF_BOARD_ZONE.half[1])
)
"""A board's whole depth, 5 mm in from the front and back edges, along the same length as
:data:`SHELF_BOARD_ZONE`: room for the 0.21 m hammer lying across the board, or at any yaw."""

SHELF_BOTTOM_SPAWN_FAR_Y = 0.52
"""The bottom board's spawn zone ends here (cell y) [m]: the hammer's centre at most ~0.42, as far as the arm
reaches it. 0.10 m short of the board's far end, as on the middle board.

Trimmed 2026-11-01 from the board's far end (0.625; centre at most 0.528) by ``scripts/eval_policy.py`` on
model_32997 (run 2026-10-31_17-31-22; mean and sampled action, 5156 episodes from home). Success by box centre
y: 98-100% per 2.5 cm out to 0.425, then [0.425, 0.475]: 96%; [0.475, 0.5]: 87%; [0.5, 0.55]: 76-81%. With
the hammer's end nearer the robot swung towards the far end, more than 20 deg off the board's depth, past
0.425: 73-79%, then 51% and 17-23%: the gripper, coming in along the handle, would have to start out there.
Inside 0.425: 98.0%, on 86% of the board.

Measured 2026-10-29 with the shelf at (0.60, 0.18) and the 6-D scripted probe's grasp (tilted along the
handle, fingers parallel to it, gripped mid-handle; ``scripts/check_pick_to_bin.py --zones shelf_bottom
--shelf_y=-0.265,0.625``), 70 deg tilt from 0.08 m out. Jaw closed on the handle / hammer set down in the
bin, by box centre y, the handle towards the robot within 30 deg (449 tries): [-0.15, 0]: 98% / 97%;
[0, 0.2]: 100% / 99%; [0.2, 0.35]: 99% / 92%; [0.35, 0.45]: 89% / 69%; [0.45, 0.55]: 65% / 48%. The head
towards the robot (175 tries, 0.08-0.16 m out): [-0.3, 0.2]: 94% / 86%; [0.2, 0.4]: 67% / 58%;
[0.4, 0.65]: 62% / 38% -- about the middle board's 69% / 44% at its far end
(:data:`SHELF_MIDDLE_SPAWN_FAR_Y`).

The 16 cm gap under the middle board does not call for the top board's near-horizontal way in: handle first,
over the whole board, 55/60/65/70/75 deg closed the jaw in 67/74/92/93/86% of 120 tries each; 80, 85 and 88 deg
did worse still (52/34/33%, either way round, 100 tries each).
"""

SHELF_BOTTOM_SPAWN_ZONE = Box2D(
    (
        SHELF_BOARD_DEPTH_ZONE.center[0],
        (SHELF_BOARD_DEPTH_ZONE.center[1] - SHELF_BOARD_DEPTH_ZONE.half[1] + SHELF_BOTTOM_SPAWN_FAR_Y) / 2.0,
    ),
    (
        SHELF_BOARD_DEPTH_ZONE.half[0],
        (SHELF_BOTTOM_SPAWN_FAR_Y - SHELF_BOARD_DEPTH_ZONE.center[1] + SHELF_BOARD_DEPTH_ZONE.half[1]) / 2.0,
    ),
)
"""The bottom board's spawn zone: its whole depth, from the robot's end (1.5 cm clear of the legs) out to
:data:`SHELF_BOTTOM_SPAWN_FAR_Y`: the board's length but its last 0.10 m."""

SHELF_MIDDLE_SPAWN_FAR_Y = 0.52
"""The middle board's spawn zone ends here (cell y) [m]: the hammer's centre at most ~0.42, as far as the arm
reaches it. 0.10 m short of the board's far end.

Trimmed 2026-11-01 from the board's far end (0.625; centre at most 0.528) by ``scripts/eval_policy.py`` on
model_32997 (run 2026-10-31_17-31-22; mean and sampled action, 4979 episodes from home). Success by box centre
y: 95-100% per 2.5 cm out to 0.425, then [0.425, 0.45]: 92%; [0.45, 0.5]: 80-84%; [0.5, 0.55]: 74-78%. With
the hammer's end nearer the robot swung towards the far end, more than 20 deg off the board's depth, past
0.425: 70%, then 36-39% and 0-5%. Inside 0.425: 98.5%, on 86% of the board.

Measured 2026-10-19 with the shelf at (0.60, 0.18) and the 6-D scripted probe's grasp (tilted along the
handle, fingers parallel to it, gripped mid-handle; ``scripts/check_pick_to_bin.py --shelf_y=-0.265,0.625``,
600 tries over the whole board), jaw closed on the handle / hammer set down in the bin, at 70 deg tilt, by
box centre y: [-0.2, 0]: 77% / 45%; [0, 0.2]: 82% / 70%; [0.2, 0.4]: 69% / 57%; [0.4, 0.5]: 69% / 44%;
[0.5, 0.55]: 5/10 / 1/10. At 60 deg the far half drifts (the J3 singularity at the edge of reach, 27 of 300
tries vs 4 at 70) and sets down 20% at [0.4, 0.5].

Earlier, with the shelf at (0.61, 0.27): 0.397, then 0.30 to keep clear of that drift.
"""

SHELF_MIDDLE_SPAWN_ZONE = Box2D(
    (
        SHELF_BOARD_DEPTH_ZONE.center[0],
        (SHELF_BOARD_DEPTH_ZONE.center[1] - SHELF_BOARD_DEPTH_ZONE.half[1] + SHELF_MIDDLE_SPAWN_FAR_Y) / 2.0,
    ),
    (
        SHELF_BOARD_DEPTH_ZONE.half[0],
        (SHELF_MIDDLE_SPAWN_FAR_Y - SHELF_BOARD_DEPTH_ZONE.center[1] + SHELF_BOARD_DEPTH_ZONE.half[1]) / 2.0,
    ),
)
"""The middle board's spawn zone: its whole depth, from the robot's end (1.5 cm clear of the legs,
the nearest the arm gets to the board and where it reaches best) out to :data:`SHELF_MIDDLE_SPAWN_FAR_Y`:
the board's length but its last 0.10 m."""

SHELF_TOP_SPAWN_FAR_Y = 0.35
"""The top board's spawn zone ends here (cell y) [m]: the hammer's centre at most ~0.25, as far as the arm reaches.

Trimmed 2026-11-01 from 0.50 (centre at most ~0.40) by ``scripts/eval_policy.py`` on model_32997 (run
2026-10-31_17-31-22; mean and sampled action, 2588 episodes from home). Success by box centre y: 96-100% per
2.5 cm out to 0.25, then [0.25, 0.3]: 88%; [0.3, 0.4]: 67-77%. 89% of the board's failures were past 0.26,
most never reaching the grasp pose. With the handle's end swung towards the far end, more than 20 deg off the
board's depth: 81% at [0.225, 0.25], 60% at [0.25, 0.275], none past 0.3. Inside 0.25: 98.1%, on 73% of the
old zone. At 0.25 + the hammer's 0.10 m half extent along the board at 30 deg.

Measured 2026-10-26 with the shelf at (0.60, 0.18) and the 6-D scripted probe's grasp for the top board
(``scripts/check_pick_to_bin.py``: tilted 85 deg, coming in along the handle from 0.12 m in front, gripped
mid-handle; 1152 tries, the handle towards the robot +/-30 deg, :data:`SHELF_TOP_AXIS_YAW`). Jaw closed on the
handle / hammer set down in the bin, by box centre y: [-0.2, 0]: 79% / 23%; [0, 0.2]: 79% / 19%;
[0.2, 0.4]: 55% / 15%; [0.4, 0.5]: 23% / 2%; [0.5, 0.55]: 2/56 / 0. Hence 0.50 then: 0.40 + the hammer's
0.10 m half extent.

The board is 0.80 m over the robot's base and the cell's roof 0.30 m over the board, so the gripper comes in
near-horizontal: at 60-70 deg the wrist would have to be higher than the arm reaches, and at 90 deg the action's
``max_tilt`` holds it just short. Setting down in the bin is the hard part from there: the near-level gripper's
body reaches back over the bin's rim.
"""

SHELF_TOP_SPAWN_ZONE = Box2D(
    (
        SHELF_BOARD_DEPTH_ZONE.center[0],
        (SHELF_BOARD_DEPTH_ZONE.center[1] - SHELF_BOARD_DEPTH_ZONE.half[1] + SHELF_TOP_SPAWN_FAR_Y) / 2.0,
    ),
    (
        SHELF_BOARD_DEPTH_ZONE.half[0],
        (SHELF_TOP_SPAWN_FAR_Y - SHELF_BOARD_DEPTH_ZONE.center[1] + SHELF_BOARD_DEPTH_ZONE.half[1]) / 2.0,
    ),
)
"""The top board's spawn zone: its whole depth, from the robot's end (1.5 cm clear of the legs) out to
:data:`SHELF_TOP_SPAWN_FAR_Y`: about the near 70% of the board's length."""

SHELF_SPAWN_ZONES: dict[str, Box2D] = {
    "bottom": SHELF_BOTTOM_SPAWN_ZONE,
    "middle": SHELF_MIDDLE_SPAWN_ZONE,
    "top": SHELF_TOP_SPAWN_ZONE,
}
"""Each board's spawn zone: :data:`SHELF_BOTTOM_SPAWN_ZONE`, :data:`SHELF_MIDDLE_SPAWN_ZONE` and
:data:`SHELF_TOP_SPAWN_ZONE`, each measured with the 6-D scripted probe."""

SHELF_BOTTOM_AXIS_YAW = (0.0, math.radians(30.0))
"""On the bottom board, the grasp axis points into the shelf (the cell's x), +/-30 deg, either way round, as on
the middle board. The scripted probe (2026-10-29, 70 deg, the handle towards the robot, 720 tries over the whole
board) closed the jaw / set the hammer down in the bin, by how far the handle lay off the board's depth:
0-10 deg 100% / 97%, 10-20 deg 97% / 87%, 20-30 deg 87% / 81%, 30-40 deg 61% / 47%, 40-45 deg 55% / 18%.
The head towards the robot: 0-10 deg 94% / 85%, 10-20 deg 83% / 75%, 20-30 deg 64% / 47% (175 tries)."""

SHELF_TOP_AXIS_YAW = (math.pi, math.radians(30.0))
"""On the top board, the grasp axis points out of the shelf (the cell's -x), +/-30 deg, that way only
(``SpawnZone.either_way`` off): the hammer's runs from the head to the handle's end, so the handle lies
towards the robot and the head deep in the shelf.

Coming in near-horizontal along the handle, the fingers straddle it from the robot's side; with the head
towards the robot, the 0.10 m wide head is where the fingers go. The scripted probe (2026-10-26, 384 tries
at 75-85 deg, gripped mid-handle or at its far end) closed the jaw on it in 12% and set it down in the bin in
2 tries, against 71% and 19% handle first (:data:`SHELF_TOP_SPAWN_FAR_Y`). Handle first, by how far it lies
off the board's depth: 0-10 deg 84% closed, 10-20 deg 76%, 20-30 deg 57%."""

SHELF_MIDDLE_AXIS_YAW = (0.0, math.radians(30.0))
"""On the middle board, the grasp axis points into the shelf (the cell's x), +/-30 deg, either way round:
the hammer's handle, gripped with the fingers parallel to it, is out of reach lying along the board --
the scripted probe closed the jaw on it in 1 of 356 tries more than 45 deg off this axis, against 32 of
364 within it (:data:`SHELF_MIDDLE_SPAWN_FAR_Y`)."""


SHELF_PILLAR = Box2D((SHELF_FOOTPRINT.center[0] - 0.17, SHELF_FOOTPRINT.center[1]), (0.02, 0.02))
"""A 40 mm square pillar in front of the shelf, at the middle of its length, cell frame.

Against the boards' front edges, on the robot's side: an
obstacle the arm has to reach around for an object on a board behind or beside
it. It stands on the table and rises to :data:`SHELF_PILLAR_TOP_Z`. Not part
of the real cell. No task has it for now (``SHELF_PILLAR_CFG``, left out of ``ShelfPickToBinSceneCfg``).
"""

SHELF_PILLAR_TOP_Z = SHELF.pos[2] + 0.90
"""Top of the pillar [m]: 10 cm above the top board."""


SPAWN_CLEARANCE = 0.015
"""Least gap between an object laid in a spawn zone and anything else on its surface [m]."""


class SpawnZone(NamedTuple):
    """An area an object is laid in at reset, and the height of the surface it lies on.

    The whole object stays inside ``area``. ``axis_yaw`` is ``None`` for any yaw;
    else ``(yaw, spread)``: the object's grasp axis lies at ``yaw`` in the cell
    frame, either way round (``either_way``; else pointing that way only),
    +/- ``spread`` [rad]. A round object takes any yaw.

    ``reach``, ``sector`` and ``keepout`` cut ``area`` down further, for a zone that is not a rectangle:
    ``reach = (near, far)`` [m] keeps the object's box centre that far from J1's axis
    (:data:`ROBOT_MOUNT`) seen from above, ``sector = (heading, spread)`` [rad] its bearing from that
    axis (cell frame) within ``spread`` of ``heading``, and the whole object stays :data:`SPAWN_CLEARANCE`
    clear of every rectangle in ``keepout``, at any yaw (:meth:`allows`).
    """

    name: str
    area: Box2D
    surface_z: float
    axis_yaw: tuple[float, float] | None = None
    either_way: bool = True
    reach: tuple[float, float] | None = None
    sector: tuple[float, float] | None = None
    keepout: tuple[Box2D, ...] = ()

    @property
    def cut(self) -> bool:
        """``reach``, ``sector`` or ``keepout`` cut the zone down from its ``area``."""
        return self.reach is not None or self.sector is not None or bool(self.keepout)

    def allows(self, x: float, y: float, radius: float) -> bool:
        """An object whose footprint reaches ``radius`` [m] from its box centre may lie with that centre at
        ``(x, y)`` (cell frame) as far as ``reach``, ``sector`` and ``keepout`` go. ``area`` is not checked."""
        dx, dy = x - ROBOT_MOUNT.pos[0], y - ROBOT_MOUNT.pos[1]
        if self.reach is not None and not self.reach[0] <= math.hypot(dx, dy) <= self.reach[1]:
            return False
        if self.sector is not None:
            off = math.remainder(math.atan2(dy, dx) - self.sector[0], math.tau)
            if abs(off) > self.sector[1]:
                return False
        for box in self.keepout:
            dx = max(abs(x - box.center[0]) - box.half[0], 0.0)
            dy = max(abs(y - box.center[1]) - box.half[1], 0.0)
            if math.hypot(dx, dy) < radius + SPAWN_CLEARANCE:
                return False
        return True


@functools.lru_cache(maxsize=64)
def spawn_free_fraction(zone: SpawnZone, area: Box2D, radius: float, steps: int = 200) -> float:
    """How much of ``area`` (the zone's area left for the box centre) :meth:`SpawnZone.allows`, on a
    ``steps`` x ``steps`` grid of cell centres: 1 for a zone that is not :attr:`~SpawnZone.cut`."""
    if not zone.cut:
        return 1.0
    x0, y0 = area.center[0] - area.half[0], area.center[1] - area.half[1]
    dx, dy = 2.0 * area.half[0] / steps, 2.0 * area.half[1] / steps
    hits = sum(
        zone.allows(x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy, radius) for i in range(steps) for j in range(steps)
    )
    return hits / steps**2


TABLE_REACH_NEAR = 0.28
"""The table's spawn zone for the 6-D task starts this far from J1's axis [m] (the object's box centre)...

The base plate keeps the hammer's centre at least 0.282 out anyway (half its 0.30 m side, the
1.5 cm clearance and the hammer's 0.117 m footprint radius); the scripted probe gripped every hammer from there.
"""

TABLE_REACH_FAR = 0.80
"""...and ends this far from it [m]: as far as the arm grips the hammer, with room for setting it down.

Measured 2026-11-01 with the 6-D scripted probe on the HammerShelfToBin task (``scripts/check_pick_to_bin.py
--zones table_reach --csv``: top-down, grip mid-handle, carry level, set down at a random place target), 2048
tries over the whole free table at any yaw, inside :data:`TABLE_REACH_SECTOR`. Jaw closed and lifted / set
down in the bin, by box centre distance from J1: [0.28, 0.65]: 100% / 77-86% per 5 cm; [0.65, 0.70]: 100% / 70%;
[0.70, 0.75]: 100% / 49%; [0.75, 0.80]: 100% / 41%; [0.80, 0.85]: 100% / 23%; [0.85, 0.90]: 93% / 23%;
[0.90, 0.95]: 49% / 12%; past 0.95 ~5% / 0. Out there the arm is stretched (the probe's hold drifted up to
0.2 m) and the long carry loses the hammer. 0.80: every grip still closes, and the probe sets 4 in 10 down.
"""

TABLE_REACH_SECTOR = (math.radians(90.0), math.radians(135.0))
"""``(heading, spread)``: the table's spawn zone lies within 135 deg of the robot's front (its base x, the
cell's +y), seen from J1's axis: the 90 deg behind the robot are out.

From the same probe run, by how far the box centre lay round from the front, out to 0.85 m: 90-105 deg 100%
gripped / 86% set down; 105-120 deg 100% / 60%; 120-135 deg 100% / 54%; 135-150 deg 91% / 9%; 150-165 deg 39% /
6%; 165-180 deg 3% / 0. Behind the robot the straight carry to the bin runs through the keep-out round J1
(``ShelfActionsCfg``'s ``wrist_keepout``) and stalls, and next to the base plate the gripper does not get down.
"""

TABLE_BACK_LEFT_CORNER = Box2D((-0.648, -0.628), (0.116, 0.132))
"""The table's corner behind the robot's left, cell x [-0.764, -0.532], y [-0.760, -0.496]: not flat.

Height-mapped 2026-11-01 from the workcell's collision mesh (4 mm grid): a pocket 12 mm deep in the plate at
x [-0.728, -0.616], y [-0.692, -0.580], a raised strip up to 70 mm along the edge at x [-0.764, -0.744], and a
raised line along the back edge at y ~ -0.726, x [-0.736, -0.532]. A hammer laid over any of them sank up to
17 mm and tilted up to 11 deg (9 of 4096 resets in ``table_reach``, every one here; none anywhere else)."""

TABLE_REACH_KEEPOUT: tuple[Box2D, ...] = (
    ROBOT_BASE_PLATE,
    PALLET_FOOTPRINT,
    SHELF_FOOTPRINT,
    TABLE_BACK_LEFT_CORNER,
    Box2D((-0.62, -0.33), (0.16, 0.43)),  # left of the robot: x [-0.78, -0.46], y [-0.76, 0.10]
    Box2D((-0.62, 0.46), (0.16, 0.36)),  # left of the bin: x [-0.78, -0.46], y [0.10, 0.82]
)
"""What stands on the table: the robot's base plate, the pallet and the shelf (the 16 cm gap under its bottom
board included), and the uneven corner behind the robot's left (:data:`TABLE_BACK_LEFT_CORNER`). The object
stays :data:`SPAWN_CLEARANCE` clear of each, at any yaw."""

TABLE_REACH_AREA = TABLE_TOP.shrunk(SPAWN_CLEARANCE)
"""The flat table top, :data:`SPAWN_CLEARANCE` in from its edges: inside the glass on every side."""

TABLE_REACH_ZONE_NAME = "table_reach"


SPAWN_ZONES: tuple[SpawnZone, ...] = (
    SpawnZone("table", SPAWN_ZONE, TABLE_TOP_Z),
    SpawnZone("bin_left", SPAWN_ZONE_BIN_LEFT, TABLE_TOP_Z),
    SpawnZone("shelf_bottom", SHELF_SPAWN_ZONES["bottom"], SHELF_BOARD_TOPS_Z["bottom"], SHELF_BOTTOM_AXIS_YAW),
    SpawnZone("shelf_middle", SHELF_SPAWN_ZONES["middle"], SHELF_BOARD_TOPS_Z["middle"], SHELF_MIDDLE_AXIS_YAW),
    SpawnZone("shelf_top", SHELF_SPAWN_ZONES["top"], SHELF_BOARD_TOPS_Z["top"], SHELF_TOP_AXIS_YAW, either_way=False),
    SpawnZone(
        TABLE_REACH_ZONE_NAME,
        TABLE_REACH_AREA,
        TABLE_TOP_Z,
        reach=(TABLE_REACH_NEAR, TABLE_REACH_FAR),
        sector=TABLE_REACH_SECTOR,
        keepout=TABLE_REACH_KEEPOUT,
    ),
)
"""Every area pick tasks lay their object in. By default a reset draws one,
weighted by the area left for the object's centre, so the centre is uniform
over all of them (``reset_object_in_spawn_zone``'s ``zone_weights`` changes that).

``table_reach`` is the table the arm reaches round it, 0.28-0.80 m from J1 and not behind it, the base plate,
the pallet and the shelf cut out (:data:`TABLE_REACH_FAR`, :data:`TABLE_REACH_SECTOR`): it takes in nearly
all of ``table`` and ``bin_left``, the 4-D task's, which stay as they were."""
