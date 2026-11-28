# Copyright (c) 2026, Fraunhofer IPA.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pick-to-bin with the Cobotta + RG6: an object from the table's spawn zone into the blue pallet.

Built on the base task (:class:`BaseEnvCfg`), which keeps its own empty reward
and stays the sandbox for ``scripts/play.py``. This task swaps in:

* the pallet, the spawn zone and the object to pick, lying on the table;
* the 4-D top-down TCP action for the arm, and the gripper rule;
* actor/critic observations, staged rewards, success/failure terminations.

Which object is picked is the ``grasp_object`` name: a :data:`GRASP_OBJECTS`
entry, with its asset in :data:`GRASPABLE_OBJECT_CFGS`. To add an object, add
both and subclass :class:`PickToBinEnvCfg` with the new name.

Rewards are given per event or per step, exactly as weighted below (see
``mdp/rewards.py`` for why the reward manager's ``dt`` does not apply).
"""

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from techtory_cobotta_isaaclab.robot import (
    ARM_JOINTS,
    FT_SENSOR_ENTITY,
    TcpPoseTargetActionCfg,
    TopDownTcpTargetActionCfg,
    wrist_wrench,
)
from techtory_cobotta_isaaclab.scene.grasp_objects import GRASP_OBJECTS
from techtory_cobotta_isaaclab.scene.layout import SPAWN_ZONE, quat_rotate
from techtory_cobotta_isaaclab.scene.scene_cfg import (
    ARM_CONTACT_CFG,
    GRASPABLE_OBJECT_CFGS,
    HAMMER_CFG,
    PALLET_CFG,
    SHELF_BOARD_MARKER_CFGS,
    SPAWN_ZONE_BIN_LEFT_MARKER_CFG,
    SPAWN_ZONE_MARKER_CFG,
    SPAWN_ZONE_TABLE_REACH_MARKER_CFG,
    TechtoryCellSceneCfg,
)
from techtory_cobotta_isaaclab.tasks.base.config.cobotta.env_cfg import BaseEnvCfg, BasePhysicsCfg

from ... import mdp

##
# Physics
##


@configclass
class PickToBinPhysicsCfg(BasePhysicsCfg):
    """The base task's Isaac Sim PhysX settings, with GPU contact buffers sized for thousands of cells.

    Each cell collides as its full ~470k-triangle mesh. The 5 mm contact offset
    on it (``WORKCELL_CFG``) keeps the contact work small, but PhysX's 64 MB
    default collision stack is still sized for small scenes; these leave room for
    the arm and the object touching the table in every environment.
    """

    isaacsim_physx: PhysxCfg = PhysxCfg(
        bounce_threshold_velocity=0.01,
        friction_correlation_distance=0.00625,
        gpu_collision_stack_size=2**30,
        gpu_max_rigid_contact_count=2**24,
        gpu_max_rigid_patch_count=2**20,
        gpu_found_lost_pairs_capacity=2**23,
        gpu_heap_capacity=2**27,
        gpu_temp_buffer_capacity=2**25,
    )
    default: PhysxCfg = isaacsim_physx


##
# Scene
##


@configclass
class PickToBinSceneCfg(TechtoryCellSceneCfg):
    """The cell with the pallet, the spawn zones and one object to pick, lying in one of them.

    The cell, shelf, pallet and robot all collide (PhysX); the zones are only drawn.
    ``object`` is replaced by the asset of the environment's ``grasp_object``.
    """

    pallet = PALLET_CFG
    spawn_zone = SPAWN_ZONE_MARKER_CFG
    spawn_zone_bin_left = SPAWN_ZONE_BIN_LEFT_MARKER_CFG
    object = HAMMER_CFG.replace(prim_path="{ENV_REGEX_NS}/Object")
    hammer = None
    soda_can = None


##
# MDP settings
##

_ARM = SceneEntityCfg("robot", joint_names=list(ARM_JOINTS), preserve_order=True)
_ARM_POSTURE = SceneEntityCfg("robot", joint_names=list(ARM_JOINTS[1:5]), preserve_order=True)
"""J2-J5, the joints that shape the arm: J1 turns it towards the object, J6 turns the hand."""

_JOINT_MOTION_RATIO = (8.0, 14.0, 4.0, 2.0, 1.0, 0.5)
_JOINT_MOTION_COST = tuple(w * len(_JOINT_MOTION_RATIO) / sum(_JOINT_MOTION_RATIO) for w in _JOINT_MOTION_RATIO)
"""Per arm joint, J1-J6: 8 : 14 : 4 : 2 : 1 : 0.5, scaled to average 1 so the term's weight alone sets how
large the fine is. The shoulder dearest, then the base and the elbow, the wrist cheapest (J6, J5, J4).
Until 2026-10-31 it was 8 : 6 : 4 : 2 : 1 : 0.5, the more of the arm a joint swings the dearer; then J2 went
to 14. J2 and J3 share most TCP moves, so the dearer J2 is next to J3, the more the policy is steered to
make them with the elbow. The 6-joint IK leaves no choice of joints for a given TCP move, so this can only
steer the policy towards moves that need less of the dear ones."""

TABLE_SPAWN_ZONES = ("table", "bin_left")
"""The spawn zones on the table (``layout.SPAWN_ZONES``), the 4-D task's."""


@configclass
class ActionsCfg:
    """``[dx, dy, dz, dyaw]`` for the arm. The gripper is the rule, which takes no action."""

    # The commanded TCP stays within the spawn zones, the bin and the way between
    # them, robot base frame (x: out to the bin, y: towards the shelf is -y,
    # z: up from the base). z >= 5 mm keeps the TCP 23 mm over the table; the
    # cell's own colliders stop the arm too, this keeps exploration where the
    # task is. tests/test_pick_to_bin_layout.py checks the home pose, every
    # grasp target and the bin target are inside.
    arm: TopDownTcpTargetActionCfg = TopDownTcpTargetActionCfg(
        workspace_min=(-0.25, -0.75, 0.005), workspace_max=(0.80, 0.52, 0.45)
    )
    # 0.0 rad -> 94 mm between the pads, plenty over the hammer's 25 mm handle but far
    # less sweep than the -0.62 rad (151 mm) default: a shorter, faster close.
    gripper: mdp.ProximityGripperActionCfg = mdp.ProximityGripperActionCfg(open_position=0.0)


@configclass
class ObservationsCfg:
    """The actor sees what the real robot can provide; the critic also gets ground truth."""

    @configclass
    class PolicyCfg(ObsGroup):
        """39 values: ``6 + 6 + 3 + 2 + 4 + 1 + 3 + 2 + 3 + 2 + 3 + 4``, concatenated in this order."""

        arm_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": _ARM})
        arm_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": _ARM})
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b)
        tcp_yaw = ObsTerm(func=mdp.tcp_yaw_sincos)
        tcp_target_lead = ObsTerm(func=mdp.tcp_target_lead)
        gripper_closed = ObsTerm(func=mdp.gripper_closed)
        grasp_target = ObsTerm(func=mdp.grasp_target_b)
        object_yaw = ObsTerm(func=mdp.object_yaw_sincos)
        grasp_offset = ObsTerm(func=mdp.grasp_offset_b)
        grasp_yaw_error = ObsTerm(func=mdp.grasp_yaw_error_sincos)
        place_offset = ObsTerm(func=mdp.place_offset_b)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Simulator ground truth for the value function only: 19 values."""

        object_quat = ObsTerm(func=mdp.object_quat_b)
        object_lin_vel = ObsTerm(func=mdp.object_lin_vel_b)
        object_ang_vel = ObsTerm(func=mdp.object_ang_vel_b)
        wrist_wrench = ObsTerm(func=wrist_wrench, params={"sensor_cfg": FT_SENSOR_ENTITY})
        jaw_position = ObsTerm(func=mdp.jaw_position)
        grasped = ObsTerm(func=mdp.object_grasped)
        picked = ObsTerm(func=mdp.object_picked)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Resets run in this order: robot and scene to default, then the object to a random pose in the spawn zone."""

    # Drive targets included, or the arm would spring back towards the last command.
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    # The table's zones: the top-down gripper cannot pick from the shelf boards (layout.SHELF_BOARD_ZONE).
    # Uniform over their area; params "zone_weights" to choose the mix.
    reset_object = EventTerm(func=mdp.reset_object_in_spawn_zone, mode="reset", params={"zones": TABLE_SPAWN_ZONES})
    # No place-target event: the object goes to the centre of the bin every episode (mdp.state.place_target's
    # default, layout.BIN_TARGET; the policy sees it as ``place_offset``). For a random spot in the bin per
    # episode: EventTerm(func=mdp.reset_place_target_in_bin, mode="reset").


@configclass
class RewardsCfg:
    """The staged reward table. Weights are the reward per event or per step."""

    # Approach: k * (phi_{t-1} - phi_t), phi = distance + 0.1 m/rad * |yaw error|
    approach_progress = RewTerm(func=mdp.ApproachProgress, weight=1.0, params={"yaw_weight": 0.1})
    reached_object = RewTerm(func=mdp.ReachedObject, weight=5.0)
    # Grasp: the jaw stalled on the object, still on the table -- pays for keeping still while it closes
    grasped_object = RewTerm(func=mdp.GraspedObject, weight=5.0)
    # Pick: grasped and lifted 2.5 cm
    picked_object = RewTerm(func=mdp.PickedObject, weight=10.0)
    # Transport: k * (d_{t-1} - d_t) towards the point 12 cm above the place target, only while held.
    # k = 10 makes the ~0.6 m carry worth ~6. At k = 1 (~0.6 for all of it) the shaping
    # drowned in the action_rate noise, and a policy carried the object only as far as
    # the old vicinity bonus, beside the bin, and hovered there until the time-out.
    transport_progress = RewTerm(func=mdp.TransportProgress, weight=10.0)
    # Over the bin, every corner inside the footprint: left to do, centre on the place target and lower
    over_bin = RewTerm(func=mdp.OverBin, weight=5.0)
    # Lower: k * (phi_{t-1} - phi_t) from there, phi = lowest corner over the release height (8 cm over the bin
    # floor) + the centre's distance from the place target seen from above, while held with every corner over
    # the footprint (place_in_bin). k = 20: the ~0.1 m down is worth ~2.
    place_progress = RewTerm(func=mdp.PlaceProgress, weight=20.0)
    # Place: the rule let the object go -- level, at most 8 cm over the bin floor, its centre within 3 cm of the
    # place target
    placed_in_bin = RewTerm(func=mdp.PlacedInBin, weight=20.0)
    # Success, the largest reward: resting in the bin within 5 cm of the place target for 0.4 s (ends the episode)
    success = RewTerm(func=mdp.termination_event, weight=50.0, params={"term_name": "success"})
    # Failure
    dropped_outside_bin = RewTerm(func=mdp.termination_event, weight=-10.0, params={"term_name": "dropped_outside_bin"})
    lost_in_transport = RewTerm(func=mdp.lost_in_transport, weight=-5.0)
    # Collisions while holding the picked object: the wrist F/T beyond the gripper's and the object's
    # weight -- the gripper, or the object in it, pushing on anything -- per newton over 20 N (torque:
    # 3 N*m at the 0.25 m lever), per step. Approach and pick are not penalised. 100 N for 0.2 s
    # costs ~4, like a milestone; normal motion stays under (see wrist_overload).
    wrist_overload = RewTerm(
        func=mdp.wrist_overload,
        weight=-0.01,
        params={"sensor_cfg": FT_SENSOR_ENTITY, "force_threshold": 20.0, "torque_threshold": 3.0},
    )
    # Its counterpart before the grasp: the jaw is open, so no table press to exclude by threshold,
    # only by the jaw being open (see mdp.approach_collision) -- a board edge, a shelf leg, or
    # anything else hit while reaching for a far shelf spawn (layout.SHELF_SPAWN_ZONES).
    approach_collision = RewTerm(
        func=mdp.approach_collision,
        weight=-0.01,
        params={"sensor_cfg": FT_SENSOR_ENTITY, "force_threshold": 20.0, "torque_threshold": 3.0},
    )
    # Efficiency
    time_penalty = RewTerm(func=mdp.per_step, weight=-0.005)
    # Smoothness: small, so the policy still learns to reach the goal first; raise once
    # it does if the motion is still jerky. A jittery start (|a_t - a_(t-1)|^2 ~ 8) costs
    # ~2 over an episode, against +5..+50 for the milestones.
    action_rate = RewTerm(func=mdp.action_rate, weight=-0.0005)
    joint_acceleration = RewTerm(func=mdp.joint_acceleration, weight=-1.0e-4)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.ObjectResting, params={"hold_steps": 10})
    dropped_outside_bin = DoneTerm(func=mdp.DroppedOutsideBin, params={"hold_steps": 5, "fall_depth": 0.04})


##
# Environment configuration
##


@configclass
class PickToBinEnvCfg(BaseEnvCfg):
    """An object from the spawn zone into the bin; which object is ``grasp_object``.

    Timing: ``sim.dt = 0.01`` (the gripper's tuning) with ``decimation = 4``, so
    the policy runs at 25 Hz. A pick-and-place at the arm's real speed limits
    takes 10-14 s (scripted, scripts/check_pick_to_bin.py); 20 s episodes
    (500 policy steps) leave room for a second grasp attempt.

    Size: 4096 environments. Measured on this machine (RTX 4000 Ada 20 GB,
    125 GB RAM), stepping with zero action: 1024 envs 13k steps/s and 9.8 GB of
    GPU memory, 2048 envs 20k / 10.5 GB, 4096 envs 23k / 12.3 GB and 45 GB of
    RAM, 8192 envs 26k / 14.5 GB and 86 GB of RAM. Past 4096 the gain is 12%
    for twice the RAM and a slower start; 4096 leaves GPU memory for PPO and
    for the contacts a moving arm adds.
    """

    grasp_object: str = "hammer"
    """The object to pick: a key of :data:`GRASP_OBJECTS` and :data:`GRASPABLE_OBJECT_CFGS`."""

    grasp_anywhere: bool = False
    """The pads may close anywhere along the object's grasp axis, handle end to head end -- the point
    nearest the gripper -- instead of on its one grasp point. Round objects keep their grasp point."""

    grasp_in_zone: bool = False
    """The pads may close anywhere in the object's grasp zone (``GraspableObject.grasp_zone``: the hammer's
    handle, clear of the head) -- the point nearest the gripper. Overrides ``grasp_anywhere``. The gripper
    rule closes and the approach reward pays towards there only."""

    grasp_aligned: bool = True
    """The jaw must close across the grasp axis, within 15 deg -- the fingers parallel to it, rolled about it
    or pitched about the closing axis any amount: the gripper rule's close condition and the approach
    reward's orientation term. Off, any jaw
    orientation that holds the object will do. No switch changes the observations, so a policy trained
    with one setting fine-tunes with another."""

    place_in_bin: bool = True
    """Lower the object into the bin instead of dropping it from over the rim: the gripper rule lets go only
    with the object level (within 15 deg) and its lowest corner within 8 cm of the bin floor (2 cm over the
    rim), at the place target
    (``mdp.state.object_over_bin``). Off, it lets go anywhere up to 15 cm over the rim, at any tilt, and
    ``place_progress`` pays nothing (the object is let go before it gets low). Policies trained before
    this default (dropping, a random place target) do not fit: retrain."""

    scene: PickToBinSceneCfg = PickToBinSceneCfg(num_envs=4096, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.sim.physics = PickToBinPhysicsCfg()
        self.episode_length_s = 40.0
        # The object, resting with its box centre at the zone's centre (resets then move it about).
        obj = GRASP_OBJECTS[self.grasp_object]
        resting = obj.resting_body
        offset = quat_rotate(resting.rot, obj.box_center)
        pos = (SPAWN_ZONE.center[0] - offset[0], SPAWN_ZONE.center[1] - offset[1], resting.pos[2])
        self.scene.object = GRASPABLE_OBJECT_CFGS[self.grasp_object].replace(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=resting.rot),
        )
        # The robot's 5 N*m grip was tuned not to crush the soda can on the shelf. On
        # the hammer's 25 mm handle the jaw is nearly closed, where each pad moves
        # ~79 mm per rad of finger_joint: 5 N*m is ~32 N per pad, and the handle
        # slipped out as soon as it left the table (measured). 15 N*m is ~95 N,
        # inside the RG6's 25-120 N.
        self.scene.robot.actuators["gripper_drive"].joint_effort_limit = 15.0


@configclass
class HammerToBinEnvCfg(PickToBinEnvCfg):
    """The hammer, lying flat, gripped across its handle."""

    grasp_object: str = "hammer"


@configclass
class HammerToBinEnvCfg_PLAY(HammerToBinEnvCfg):
    """A few environments, for watching a trained policy."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16


@configclass
class SodaCanToBinEnvCfg(PickToBinEnvCfg):
    """The soda can, standing, gripped round its top."""

    grasp_object: str = "soda_can"


@configclass
class SodaCanToBinEnvCfg_PLAY(SodaCanToBinEnvCfg):
    """A few environments, for watching a trained policy."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16


##
# The shelf task: a 6-D action that can tilt the gripper, the middle and top boards as spawn zones.
##


@configclass
class ShelfPickToBinSceneCfg(PickToBinSceneCfg):
    """:class:`PickToBinSceneCfg` with the task's spawn zones drawn in green: the shelf boards', and where the
    hammer can lie in ``table_reach`` (a ring round the robot with the fixtures cut out), not the 4-D task's.

    Without the pillar in front of the shelf for now; ``shelf_pillar = SHELF_PILLAR_CFG`` puts it back.
    """

    spawn_zone = None
    spawn_zone_bin_left = None
    spawn_zone_shelf_bottom = SHELF_BOARD_MARKER_CFGS["bottom"]
    spawn_zone_shelf_middle = SHELF_BOARD_MARKER_CFGS["middle"]
    spawn_zone_shelf_top = SHELF_BOARD_MARKER_CFGS["top"]
    spawn_zone_table_reach = SPAWN_ZONE_TABLE_REACH_MARKER_CFG
    arm_contact = ARM_CONTACT_CFG


@configclass
class ShelfActionsCfg:
    """``[vx, vy, vz, wx, wy, wz]`` for the arm: the gripper may tilt. The gripper is the rule, as before."""

    # As ActionsCfg's box, out to the shelf boards: y = -1.04 (their far edge) and z = 0.95
    # (the soda can's grasp on the top board), and behind the robot to x = -0.54 (the table's
    # spawn zone, layout.TABLE_REACH_*, runs to the table's back edge, the cell's y = -0.745).
    # Inside the glass (tests/test_pick_to_bin_layout.py).
    # No tilt return (tilt_return_rate): in front of the middle board, righting the gripper needs more
    # reach than the arm has, so the spring pulled it into the stretched-elbow singularity (J3 -> 0) and
    # the TCP sank 0.1-0.2 m while the action held still. Whatever tilt the policy leaves now stays.
    # The wrist kept 0.25 m off J1's axis: model_13398 (run 2026-10-20_19-36-12) tilted the gripper ~69 deg towards
    # the shelf with the TCP only 0.37 m out, the wrist passed 7 cm from J1 at 3.8-4.3 s in all 29 grasping
    # episodes, and the IK carried on reaching over the arm's back -- J1 ~186 deg, J2 ~-97 deg, J4 on its -270 deg
    # limit to the end. The task's poses keep it >= 0.30 m out (carry; grasp 0.49 m, home 0.58 m), and from 0.2 m
    # out the Jacobian's smallest singular value stayed >= 0.059 in those episodes.
    arm: TcpPoseTargetActionCfg = TcpPoseTargetActionCfg(
        workspace_min=(-0.54, -1.04, 0.005), workspace_max=(0.96, 0.52, 0.95), wrist_keepout=0.25
    )
    # Same shorter sweep as ActionsCfg's gripper (94 mm instead of 151 mm).
    gripper: mdp.ProximityGripperActionCfg = mdp.ProximityGripperActionCfg(open_position=0.0)


@configclass
class ShelfObservationsCfg:
    """:class:`ObservationsCfg` for a gripper that tilts: its orientation as two axes, the grasp axis as it sees it."""

    @configclass
    class PolicyCfg(ObsGroup):
        """49 values: ``6 + 6 + 3 + 6 + 6 + 1 + 3 + 6 + 3 + 3 + 6``, concatenated in this order.

        ``grasp_axis`` is the handle as a line (6 values), the same whichever way round the hammer lies.
        """

        arm_pos = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": _ARM})
        arm_vel = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": _ARM})
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b)
        tcp_axes = ObsTerm(func=mdp.tcp_axes_b)
        tcp_target_lead = ObsTerm(func=mdp.tcp_target_lead)
        gripper_closed = ObsTerm(func=mdp.gripper_closed)
        grasp_target = ObsTerm(func=mdp.grasp_target_b)
        grasp_axis = ObsTerm(func=mdp.grasp_axis_tcp)
        grasp_offset = ObsTerm(func=mdp.grasp_offset_b)
        place_offset = ObsTerm(func=mdp.place_offset_b)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: ObservationsCfg.CriticCfg = ObservationsCfg.CriticCfg()


SHELF_TASK_SPAWN_ZONES = ("shelf_bottom", "shelf_middle", "shelf_top", "table_reach")
"""The 6-D task's spawn zones: all three boards, out to where the arm reaches the handle
(:data:`~techtory_cobotta_isaaclab.scene.layout.SHELF_SPAWN_ZONES`), and the table round the robot as far as
it reaches (``table_reach``: :data:`~techtory_cobotta_isaaclab.scene.layout.TABLE_REACH_FAR`). A reset draws
one by :data:`SHELF_TASK_ZONE_WEIGHTS`; ``Metrics/success_rate_<zone>`` reports each.

On the top board the hammer lies with its handle towards the robot only
(:data:`~techtory_cobotta_isaaclab.scene.layout.SHELF_TOP_AXIS_YAW`), and the gripper comes in near-horizontal
(``mdp.state.SHELF_TOP_APPROACH_TILT``). On the bottom board it comes in as on the middle one, from closer
(``mdp.state.SHELF_BOTTOM_STAGE_BACK``). On the table, at any yaw, straight down onto the handle
(``mdp.state.shelf_approach``)."""

SHELF_TASK_ZONE_WEIGHTS = {"shelf_bottom": 0.2, "shelf_middle": 0.15, "shelf_top": 0.25, "table_reach": 0.4}
"""How often a reset lays the hammer in each zone. By area alone the table would take 78% and the boards 8, 8 and
6% (the board zones as trimmed to the arm's reach on 2026-11-01): too few for a policy to keep what it learnt on
them. The table, new to the policy (no table episodes since model_8999) and its largest zone (any yaw, all round
the robot), gets the largest share, 40%; the boards keep 60% between them, by how far each still is from solved
(model_32997 from home, before the trim: top 92%, bottom 97%, middle 96%, solved longest): the top a quarter,
the bottom a fifth, the middle 15%. Half the top and bottom episodes start part way in
(:data:`SHELF_WAY_IN_SHARE`) and, for now, every table one, just over the handle (:data:`TABLE_WAY_IN_SHARE`), so
from home that is 12.5% top, 10% bottom, no table. Once the table succeeds like the boards, even them out (a
quarter each).

Before 2026-11-01 (boards only): bottom 0.5 (new then), middle 0.25, top 0.25."""


SHELF_WAY_IN_SHARE = 0.5
"""The share of top board and bottom board episodes that start part way in (``mdp.StartOnTheWayIn``), at a
moment of the scripted probe's way in there. model_23900 (run 2026-10-28_12-49-17) lined up in front of the top
board in 98% of its episodes and never went in, so never saw the grasp, the pick or the placing from up there;
on the bottom board from the start, so a policy new to it sees them from there too. Lower it, down
to 0, once the zones' own episodes (``Metrics/success_rate_<zone>``, which leaves these out) succeed; these
are logged as ``Metrics/success_rate_way_in_<zone>``."""

TABLE_WAY_IN_SHARE = 1.0
"""...and of the table episodes (2026-11-03): for now all of them, at most :data:`TABLE_WAY_IN_MAX_GRASP_DISTANCE`
over the handle. At 0.5, from anywhere in the probe's last 0.25 m down (run 2026-11-01_18-20-59, model_32997 to
model_35996), the table never succeeded once, from home or part way in: the policy ran the boards' way in and
parked 0.2-0.5 m from the handle, pulling away from starts 7-16 cm off it in 98.6% of them. Started just over
the handle, the same short way down in every episode, it sees the grasp, the pick and the carry from the table.
Once ``Metrics/success_rate_way_in_table_reach`` succeeds like the boards, lower it to 0.5 and raise
:data:`TABLE_WAY_IN_MAX_GRASP_DISTANCE` back towards the whole recording (0.31 m), then lower it again."""

TABLE_WAY_IN_MAX_GRASP_DISTANCE = 0.05
"""On the table, only the moments of the probe's way in with the TCP at most this far from the grasp target [m].
The probe stops over the handle at its pre-grasp pose (8 cm, ``SHELF_HOVER``; 7-9 cm off the target, where it
turns) and then goes straight down: within 5 cm is that last leg only, already turned to the handle, 1546 of the
10020 moments in ``data/table_reach_way_in.pt``, from all 256 of its hammer placements (0-1 cm: the jaw about to
close, 154 of them)."""

SHELF_WAY_IN_ZONES = ("shelf_top", "shelf_bottom", "table_reach")
"""The zones with a recorded way in to start part way in on (``mdp.events.WAY_IN_STARTS``)."""


@configclass
class ShelfEventCfg(EventCfg):
    """:class:`EventCfg`, laying the object on one of the shelf boards or the table, some top board, bottom board
    and table ones part way in, and drawing where in the bin it goes."""

    reset_object = EventTerm(
        func=mdp.reset_object_in_spawn_zone,
        mode="reset",
        params={"zones": SHELF_TASK_SPAWN_ZONES, "zone_weights": SHELF_TASK_ZONE_WEIGHTS},
    )
    # After reset_object: it reads the zone drawn there.
    start_on_the_way_in = EventTerm(
        func=mdp.StartOnTheWayIn,
        mode="reset",
        params={
            "share": {
                "shelf_top": SHELF_WAY_IN_SHARE,
                "shelf_bottom": SHELF_WAY_IN_SHARE,
                "table_reach": TABLE_WAY_IN_SHARE,
            },
            "zones": SHELF_WAY_IN_ZONES,
            "max_grasp_distance": {"table_reach": TABLE_WAY_IN_MAX_GRASP_DISTANCE},
        },
    )
    # Not the bin's centre every episode: anywhere the hammer's centre keeps every corner over the footprint at any
    # yaw (mdp.state.place_zone), +/-13.8 cm along x and +/-3.8 cm along y. The policy sees it as place_offset.
    reset_place_target = EventTerm(func=mdp.reset_place_target_in_bin, mode="reset")


@configclass
class ShelfRewardsCfg(RewardsCfg):
    """:class:`RewardsCfg`, with the approach by way of the stage point in front of the board.

    Straight-line approach shaping (``mdp.ApproachProgress``) left a run from scratch hovering ~1 m of
    potential in, the wrist against the board above, ``reached_object`` 0 through iteration 228. Now
    out in front and tilted first (``mdp.ShelfApproachProgress``), +2 once lined up there; weight 5, so
    the whole approach (~1 m) outweighs the time penalty (5 per 40 s episode).
    """

    # On the top board the tilt counts 0.5 m/rad: model_26696 (run 2026-10-26_17-13-33) stopped 30 deg short of
    # the 85 deg way in, which at 0.2 was worth only 0.1 m (0.5 here) next to the posture it would have cost.
    # And past the stage point too (hold_top_tilt): model_23900 (run 2026-10-28_12-49-17) let it slip to 7 deg
    # off there, where the pads have ~1 cm over the board.
    # On the table no stage point: straight at the handle, the gripper's tilt off straight down at 0.2 m/rad,
    # so the boards' 70-85 deg way in is not brought down to the table (mdp.ShelfApproachProgress).
    approach_progress = RewTerm(
        func=mdp.ShelfApproachProgress,
        weight=5.0,
        params={
            "yaw_weight": 0.1,
            "tilt_weight": 0.2,
            "top_tilt_weight": 0.5,
            "hold_top_tilt": True,
            "table_tilt_weight": 0.2,
        },
    )
    staged_for_grasp = RewTerm(func=mdp.StagedForGrasp, weight=2.0)
    # Carry and set down level. Run 2026-10-19_18-54-34 (model_3399, mean action): 77% over the bin, none let
    # go -- the gripper still tilted 75 deg from the way in, the hammer 44 deg, its lowest corner 32 cm over
    # the floor (the rule wants <= 2 cm, < 15 deg), as the tilted arm cannot reach lower. Nothing paid for
    # righting it. 0.3 m/rad: the 44 deg is worth ~2.3 in the carry, the last 30 deg ~3 while setting down.
    transport_progress = RewTerm(func=mdp.TransportProgress, weight=10.0, params={"tilt_weight": 0.3})
    # Run 2026-10-22_14-37-34 (model_20599): 96% over the bin, none let go. place_progress paid ~68 an episode
    # for bobbing a corner in and out of the footprint (a rise outside went free; mdp._Progress charges it now),
    # as much as the 70 placing paid. Lowering 15 now, placing 100: placed_in_bin 40, success 60.
    place_progress = RewTerm(func=mdp.PlaceProgress, weight=15.0, params={"tilt_weight": 0.3})
    placed_in_bin = RewTerm(func=mdp.PlacedInBin, weight=40.0)
    success = RewTerm(func=mdp.termination_event, weight=60.0, params={"term_name": "success"})
    # The raw action past the clip. model_13398 held vz, wx, wy at +-15 to 30 for ~97% of the hover over the bin,
    # ~29,700 a 1000-step episode summed past +-1: ~21 at this weight, about a placed_in_bin, and ~0 once the
    # means are back inside. A hinge, not a square: squared, the same policy would pay ~320 an episode.
    # 7e-4 -> 5e-3 (2026-11-05): over 3000 iterations at 7e-4, model_32997 -> 35996, the first action's vy only
    # came from -47 to -36. Every sample of it clips to the same full-speed move into the shelf, so on the floor
    # the policy never tried going down (a scripted descent from the same starts grasps 100%). ~-15 a board
    # episode, ~-5.5 a floor one at 35996's levels; ~0 once the means are back near +-1, where the arm moves the same.
    action_out_of_range = RewTerm(func=mdp.action_out_of_range, weight=-5.0e-3)
    # Any arm link, J1-J6, touching anything -- a board, the table, the bin, the object -- 1 a link a step,
    # however hard: what approach_collision's cap charges the gripper's hardest knock. Set for fine-tuning
    # model_23598, trained with no arm colliders: a 0.2 s bump costs 5, a milestone; one link on a board for
    # the ~2 s of a grasp 50, two links 100 -- what placing pays. Next to it, the 0.030 a step approach_progress
    # pays at full speed is nothing, so no reach that scrapes in pays. (First 0.1: too weak for a converged policy.)
    arm_contact = RewTerm(
        func=mdp.arm_contact, weight=-1.0, params={"sensor_cfg": SceneEntityCfg("arm_contact"), "threshold": 1.0}
    )
    # Regularisation, on top of action_rate and joint_acceleration. In brackets, what each cost model_20599
    # (run 2026-10-22_14-37-34) an episode, resumed with them for 22 iterations at 64 envs.
    # All six axes at the clip: 0.003 a step, -3 an episode [-1.8].
    action_magnitude = RewTerm(func=mdp.action_magnitude, weight=-5.0e-4)
    # Moving any joint, and on top of it moving the big ones: model_23598 (run 2026-10-24_12-06-55) moved all six
    # about alike (13-22% of sum q'^2 each), so pay most for J1 and J2 -- the policy learns to make what moves it
    # can with the wrist. Measured on its episodes: joint_velocity ~0.4 an episode, weighted_joint_velocity ~1.5,
    # 64% of it J1 and J2. With both terms, moving a joint costs J6 x 6.1 : 10.2 : 3.4 : 2.0 : 1.3 : 1 (J2 was x4.9
    # at 4e-2 and 8 : 6 : 4 : 2 : 1 : 0.5).
    # Against approach_progress, 0.030 a step for the TCP at full speed: the TCP at full speed (0.125 m/s,
    # orientation held) over 4000 poses in the action's box, wrist >= 0.25 m out (URDF kinematics, 2026-10-31)
    # is fined 0.012 a step for the median pose averaged over directions, never over 0.030; in the dearest
    # direction it passes 0.030 at 10% of poses (4% at the old ratio). The fine grows with speed squared and the
    # pay with speed, so there the policy approaches slower rather than not at all.
    # (joint_velocity alone was 3e-2: 0.12 an episode at 3e-3.)
    joint_velocity = RewTerm(func=mdp.joint_velocity, weight=-1.0e-2, params={"asset_cfg": _ARM})
    weighted_joint_velocity = RewTerm(
        func=mdp.weighted_joint_velocity, weight=-5.1e-2, params={"weights": _JOINT_MOTION_COST, "asset_cfg": _ARM}
    )
    # Within 10 deg of a limit. One joint on its limit: 0.0087 a step [-4.9: J5 sat on its +150 deg limit
    # about half the hover].
    joint_near_limit = RewTerm(
        func=mdp.joint_near_limit, weight=-0.05, params={"margin": 0.1745, "asset_cfg": _ARM}
    )
    # Off HOME_POSE, summed over J2-J5 [rad]: the arm's posture. J1 and J6 follow where the hammer lies and how
    # it is turned, so fining them would tax the task, not the posture. model_23598 set the hammer down with the
    # arm stretched -- J2 80 deg, J3 -7 deg (past straight), J5 on its limit: 4.1 rad off, 0.041 a step -- where
    # the same placement with the hammer turned ~85 deg needs 1.4 rad (0.014). ~6.7 an episode for that policy
    # (0.12 at the old 1e-4 over six joints); with the 100 for placing at stake, staying home still does not pay.
    # Not on the top board until the first grasp: there, with nothing yet paid past the stage point, model_26696
    # parked short of it for the rest of every episode rather than hold the ~2.3 rad the way in needs.
    # Nor on the table (2026-11-05): model_35996 (run 2026-11-03_21-10-30), started 0.6-5 cm over the handle at
    # ~1.3 rad, backed off 20 cm to ~0.83 rad and parked there, the fine it saved more than the shaping it gave back.
    home_pose_deviation = RewTerm(
        func=mdp.HomePoseDeviation,
        weight=-1.0e-2,
        params={"asset_cfg": _ARM_POSTURE, "top_board_approach_free": True, "table_approach_free": True},
    )


@configclass
class HammerShelfToBinEnvCfg(PickToBinEnvCfg):
    """The hammer, from a shelf board into the bin, with a gripper that can tilt.

    Trained from scratch: the 6-D action and the 49-D observation do not fit the 4-D task's policies.
    The grasp: anywhere on the handle (``grasp_in_zone``), the fingers parallel to it within 15 deg
    (``grasp_aligned``), the gripper pitched in towards the board as far as it needs. The policy sees the
    handle as a line (``mdp.grasp_axis_tcp``), the same whichever way round the hammer lies. Policies
    trained before the handle was a line (46 observations, not 49) do not load.
    """

    grasp_object: str = "hammer"
    grasp_in_zone: bool = True
    grasp_aligned: bool = True
    scene: ShelfPickToBinSceneCfg = ShelfPickToBinSceneCfg(num_envs=4096, env_spacing=3.0)
    observations: ShelfObservationsCfg = ShelfObservationsCfg()
    actions: ShelfActionsCfg = ShelfActionsCfg()
    events: ShelfEventCfg = ShelfEventCfg()
    rewards: ShelfRewardsCfg = ShelfRewardsCfg()


@configclass
class HammerShelfToBinEnvCfg_PLAY(HammerShelfToBinEnvCfg):
    """A few environments, for watching a trained policy."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
