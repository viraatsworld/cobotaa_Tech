# Copyright (c) 2026, Fraunhofer IPA.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset events for pick-to-bin."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul

from techtory_cobotta_isaaclab.scene import layout

from . import state

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg

__all__ = ["StartOnTheWayIn", "reset_object_in_spawn_zone", "reset_place_target_in_bin"]

_OBJECT = SceneEntityCfg("object")
_ROBOT = SceneEntityCfg("robot")

WAY_IN_STARTS = tuple(
    Path(__file__).resolve().parents[1] / "data" / f"{zone}_way_in.pt"
    for zone in ("shelf_top", "shelf_bottom", "table_reach")
)
"""The scripted probe's way in on the top board, on the bottom board and down onto the table, one file each,
recorded by::

    python scripts/check_pick_to_bin.py --task TechtoryCobottaIsaaclab-HammerShelfToBin-COBOTTA \\
        --zones <zone> --num_envs 256 --record_way_in <that file>
"""


def reset_object_in_spawn_zone(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = _OBJECT,
    yaw_range: tuple[float, float] = (-math.pi, math.pi),
    zones: Sequence[str] | None = None,
    zone_weights: dict[str, float] | None = None,
    pose: tuple[str, float, float, float] | None = None,
) -> None:
    """Lay the object at rest in one of :data:`layout.SPAWN_ZONES` (those in ``zones``, or all), at a random yaw.

    ``pose = (zone, x, y, yaw_deg)`` lays it in the same place every time instead: box centre at cell ``(x, y)``
    on that zone's surface, turned ``yaw_deg`` about the vertical from its resting pose. Nothing is checked
    against the zone's area: for comparing runs (``scripts/play_loads.py --spawn``), not for training.

    Its box centre is uniform over the zone shrunk by the object's footprint
    (:meth:`~GraspableObject.spawn_area`), so the whole object lies inside its
    zone at any yaw the zone allows: any yaw on the table, along the board on a
    shelf (``SpawnZone.axis_yaw``, which overrides ``yaw_range``), either way round
    or one way only (``SpawnZone.either_way``). A zone cut down by its ``reach``, ``sector`` or
    ``keepout`` (``table_reach``) keeps the centre uniform over what is left of it
    (:func:`_draw_allowed`). Without
    ``zone_weights`` each zone is drawn in proportion to that shrunk area, or what is left of it;
    with them, in proportion to the given weight per zone name (zones left out
    get 0). The object lies on the zone's surface -- the table, or a shelf
    board -- which :func:`state.spawn_surface_z` keeps for the episode. The yaw is
    about the world's vertical and about the box centre -- not Isaac Lab's
    ``reset_root_state_uniform``, which applies its yaw in the body's own frame:
    for the hammer, whose body frame is turned so the part lies flat, that would
    stand it on its side.
    """
    obj = state.spec(env)
    part: RigidObject = env.scene[asset_cfg.name]
    n = len(env_ids)
    device = env.device

    names = {zone.name for zone in layout.SPAWN_ZONES}
    unknown = (set(zones or ()) | set(zone_weights or ())) - names
    if unknown:
        raise ValueError(f"Unknown spawn zones: {sorted(unknown)}")
    spawn = [zone for zone in layout.SPAWN_ZONES if zones is None or zone.name in zones]
    areas = [obj.spawn_area(zone) for zone in spawn]
    zone_center = torch.tensor([area.center for area in areas], device=device)
    zone_half = torch.tensor([area.half for area in areas], device=device)
    if zone_weights is None:
        free = [
            layout.spawn_free_fraction(zone, area, obj.footprint_radius)
            for zone, area in zip(spawn, areas, strict=True)
        ]
        weights = zone_half.prod(dim=-1) * torch.tensor(free, device=device)
    else:
        weights = torch.tensor([zone_weights.get(zone.name, 0.0) for zone in spawn], device=device)
    which = torch.multinomial(weights, n, replacement=True)
    xy = zone_center[which] + (2.0 * torch.rand(n, 2, device=device) - 1.0) * zone_half[which]
    for index, (zone, area) in enumerate(zip(spawn, areas, strict=True)):
        ids = (which == index).nonzero().flatten()
        if zone.cut and len(ids):
            xy[ids] = _draw_allowed(zone, area, obj.footprint_radius, len(ids), device)
    yaw = yaw_range[0] + torch.rand(n, device=device) * (yaw_range[1] - yaw_range[0])
    zone_yaw = torch.tensor([obj.spawn_yaws(zone) for zone in spawn], device=device)[which]
    turned = zone_yaw[:, 1] < math.pi
    either_way = torch.tensor([zone.either_way for zone in spawn], device=device)[which]
    flip = math.pi * torch.randint(0, 2, (n,), device=device) * either_way
    along = zone_yaw[:, 0] + flip + (2.0 * torch.rand(n, device=device) - 1.0) * zone_yaw[:, 1]
    yaw = torch.where(turned, along, yaw)
    if pose is not None:
        spawn_names = [zone.name for zone in spawn]
        if pose[0] not in spawn_names:
            raise ValueError(f"pose zone {pose[0]!r} is not one of this task's spawn zones {spawn_names}")
        which = torch.full((n,), spawn_names.index(pose[0]), dtype=torch.long, device=device)
        xy = torch.tensor(pose[1:3], dtype=torch.float32, device=device).repeat(n, 1)
        yaw = torch.full((n,), math.radians(pose[3]), device=device)
    surface_z = torch.tensor([zone.surface_z for zone in spawn], device=device)[which]
    state.spawn_surface_z(env)[env_ids] = surface_z
    zone_index = torch.tensor([layout.SPAWN_ZONES.index(zone) for zone in spawn], device=device)
    state.spawn_zone(env)[env_ids] = zone_index[which]

    resting = obj.resting_body
    rest_quat = torch.tensor(resting.rot, device=device).expand(n, 4)
    zeros = torch.zeros(n, device=device)
    quat = quat_mul(quat_from_euler_xyz(zeros, zeros, yaw), rest_quat)

    box_center_b = torch.tensor(obj.box_center, device=device).expand(n, 3)
    # resting is on the table; on a board it is the same, raised by the board's height over the table.
    rest_center_z = resting.pos[2] - layout.TABLE_TOP_Z + surface_z + quat_apply(rest_quat, box_center_b)[:, 2]
    center = torch.cat([xy, rest_center_z.unsqueeze(-1)], dim=-1)
    pos = center - quat_apply(quat, box_center_b) + env.scene.env_origins[env_ids]

    part.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    part.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=device), env_ids=env_ids)


def _allowed(zone: layout.SpawnZone, xy: torch.Tensor, radius: float) -> torch.Tensor:
    """:meth:`layout.SpawnZone.allows` for box centres ``xy`` ``(..., 2)``, cell frame: a bool mask ``(...)``."""
    ok = torch.ones(xy.shape[:-1], dtype=torch.bool, device=xy.device)
    rel = xy - torch.tensor(layout.ROBOT_MOUNT.pos[:2], device=xy.device)
    if zone.reach is not None:
        r = torch.linalg.norm(rel, dim=-1)
        ok &= (r >= zone.reach[0]) & (r <= zone.reach[1])
    if zone.sector is not None:
        off = torch.remainder(torch.atan2(rel[..., 1], rel[..., 0]) - zone.sector[0] + math.pi, 2.0 * math.pi) - math.pi
        ok &= off.abs() <= zone.sector[1]
    for box in zone.keepout:
        out = (xy - torch.tensor(box.center, device=xy.device)).abs() - torch.tensor(box.half, device=xy.device)
        ok &= torch.linalg.norm(out.clamp(min=0.0), dim=-1) >= radius + layout.SPAWN_CLEARANCE
    return ok


def _draw_allowed(
    zone: layout.SpawnZone, area: layout.Box2D, radius: float, n: int, device: str, tries: int = 16
) -> torch.Tensor:
    """``n`` box centres ``(n, 2)``, uniform over the part of ``area`` the zone :meth:`~layout.SpawnZone.allows`.

    Rejection sampling: ``tries`` candidates each per round, the first allowed one kept, again for the rest.
    """
    center = torch.tensor(area.center, device=device)
    half = torch.tensor(area.half, device=device)
    xy = torch.empty(n, 2, device=device)
    todo = torch.arange(n, device=device)
    for _ in range(100):
        candidates = center + (2.0 * torch.rand(len(todo), tries, 2, device=device) - 1.0) * half
        ok = _allowed(zone, candidates, radius)
        hit = ok.any(dim=1)
        first = ok.int().argmax(dim=1)
        xy[todo[hit]] = candidates[hit, first[hit]]
        todo = todo[~hit]
        if len(todo) == 0:
            return xy
    raise RuntimeError(f"Spawn zone '{zone.name}' leaves the object almost no room: check reach, sector, keepout.")


class StartOnTheWayIn(ManagerTermBase):
    """Start a ``share`` of the episodes laid in ``zones`` part way in, where the scripted probe went in and gripped.

    Each such episode takes one recorded moment of the probe's way in in its zone (``paths``,
    :data:`WAY_IN_STARTS`): on a board from lined up at the stage point, on the table from 0.25 m off the pose
    above the handle (the probe's ``TABLE_WAY_IN_BACK``), to the jaw about to close, out of probe episodes
    whose jaw then closed on the object. The arm's joints, their drive targets and the object's pose are set to
    it, everything at rest; :func:`state.started_on_the_way_in` marks the episode, so the shelf approach
    counts it as staged. Runs after :func:`reset_object_in_spawn_zone`, whose zone it reads; the object
    stays in that zone, at a recorded pose instead of the drawn one. Only moments with the object's box centre
    inside the zone's spawn area along the board (cell y), and where a cut zone (``table_reach``) still allows
    it (:func:`_allowed`), are used: the recordings went past where the zones now end
    (``layout.SHELF_*_SPAWN_FAR_Y``, trimmed to the arm's reach after they were recorded).

    ``share`` is one share for every zone in ``zones``, or a share per zone name (a zone left out: 0).
    ``max_grasp_distance``, a distance per zone name [m]: in that zone only the moments with the TCP at most
    this far from the grasp target (the recording's ``grasp_distance``), so its episodes start that close to
    the grasp, not anywhere along the way in.

    Why: model_23900 (run 2026-10-28_12-49-17) staged on 98% of the top board episodes and never went in:
    the last ~12 cm pay ~0.85 of shaping, and the grasp, pick and placing beyond had never been seen from
    up there. Started on the way in, it gets to them.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        names = [zone.name for zone in layout.SPAWN_ZONES]
        paths = list(map(Path, cfg.params.get("paths") or WAY_IN_STARTS))
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"No recorded way in at {path}; record it as WAY_IN_STARTS in events.py says.")
        max_distance: dict[str, float] = dict(cfg.params.get("max_grasp_distance") or {})
        unknown = set(max_distance) - set(names)
        if unknown:
            raise ValueError(f"max_grasp_distance for unknown spawn zones: {sorted(unknown)}")
        obj = state.spec(env)
        box_center = torch.tensor(obj.box_center)
        # Each zone's spawn area along the board, (low, high) cell y of the box centre; -1, no zone: nothing.
        along = [(a.center[1] - a.half[1], a.center[1] + a.half[1]) for a in map(obj.spawn_area, layout.SPAWN_ZONES)]
        along = torch.tensor(along + [(math.inf, -math.inf)])
        joint_pos, object_pose, zones = [], [], []
        for path in paths:
            starts = torch.load(path, map_location="cpu", weights_only=True)
            robot: Articulation = env.scene[cfg.params.get("robot_cfg", _ROBOT).name]
            recorded = list(starts["joint_names"])
            missing = set(robot.joint_names) - set(recorded)
            if missing:
                raise ValueError(f"{path} has no positions for joints {sorted(missing)}: record it again.")
            columns = [recorded.index(name) for name in robot.joint_names]
            zone = torch.tensor(
                [names.index(name) if name in names else -1 for name in starts["zone_names"]], dtype=torch.long
            )[starts["zone"]]
            pose = starts["object_pose"]
            center_xy = (pose[:, :3] + quat_apply(pose[:, 3:7], box_center.expand(len(pose), 3)))[:, :2]
            inside = (center_xy[:, 1] >= along[zone, 0]) & (center_xy[:, 1] <= along[zone, 1])
            for index in zone.unique().tolist():
                if index >= 0 and layout.SPAWN_ZONES[index].cut:
                    ids = (zone == index).nonzero().flatten()
                    inside[ids] &= _allowed(layout.SPAWN_ZONES[index], center_xy[ids], obj.footprint_radius)
            for name, limit in max_distance.items():
                here = zone == names.index(name)
                if not here.any():
                    continue
                if "grasp_distance" not in starts:
                    raise ValueError(f"{path} has no grasp distances to keep {name}'s moments within {limit} m.")
                inside &= ~here | (starts["grasp_distance"] <= limit)
            joint_pos.append(starts["joint_pos"][inside][:, columns])
            object_pose.append(pose[inside])
            zones.append(zone[inside])
        self._joint_pos = torch.cat(joint_pos).to(env.device)
        self._object_pose = torch.cat(object_pose).to(env.device)
        self._zone = torch.cat(zones).to(env.device)
        for name, limit in max_distance.items():
            if not (self._zone == names.index(name)).any():
                raise ValueError(f"No recorded moment in {name} within {limit} m of the grasp target.")

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        share: float | dict[str, float] = 0.5,
        zones: Sequence[str] = ("shelf_top", "shelf_bottom", "table_reach"),
        paths: Sequence[str] | None = None,
        max_grasp_distance: dict[str, float] | None = None,
        robot_cfg: SceneEntityCfg = _ROBOT,
        object_cfg: SceneEntityCfg = _OBJECT,
    ) -> None:
        started = state.started_on_the_way_in(env)
        started[env_ids] = False
        names = [zone.name for zone in layout.SPAWN_ZONES]
        draw = torch.rand(len(env_ids), device=env.device)
        zone = state.spawn_zone(env)[env_ids]
        for name in zones:
            index = names.index(name)
            entries = (self._zone == index).nonzero().flatten()
            zone_share = share.get(name, 0.0) if isinstance(share, dict) else share
            ids = env_ids[(draw < zone_share) & (zone == index)]
            if len(entries) == 0 or len(ids) == 0:
                continue
            entry = entries[torch.randint(len(entries), (len(ids),), device=env.device)]
            pose = self._object_pose[entry].clone()
            pose[:, :3] += env.scene.env_origins[ids]
            part: RigidObject = env.scene[object_cfg.name]
            part.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            part.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(len(ids), 6, device=env.device), env_ids=ids
            )
            robot: Articulation = env.scene[robot_cfg.name]
            joint_pos = self._joint_pos[entry]
            robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=ids)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=ids)
            # The arm action holds its drive targets for the first physics step, then anchors on the TCP.
            robot.set_joint_position_target_index(target=joint_pos, env_ids=ids)
            started[ids] = True


def reset_place_target_in_bin(env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
    """Draw where in the bin the object goes this episode: uniform over :func:`state.place_zone`.

    The zone is the release footprint shrunk by the object's footprint radius,
    so a centre on the target keeps every corner over the footprint at any yaw.
    """
    zone = state.place_zone(env)
    center = torch.tensor(zone.center, device=env.device)
    half = torch.tensor(zone.half, device=env.device)
    xy = center + (2.0 * torch.rand(len(env_ids), 2, device=env.device) - 1.0) * half
    state.place_target(env)[env_ids, :2] = xy
