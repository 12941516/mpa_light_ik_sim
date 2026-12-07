"""ROS 2 node: `ik_sim_topic_controller` -- drive the real follower arm from a
Float32MultiArray topic (no simulator window).

Subscribes to a `std_msgs/Float32MultiArray` command topic. The message layout
is (0-indexed):

    data[0] = 1.0   (header / enable flag, ignored)
    data[1] = x [m]
    data[2] = y [m]
    data[3] = z [m]

Each incoming message stores x/y/z, which are fed through the SAME 4-DOF + 1
inverse-kinematics used by `ik_sim_to_real` (`mpa_ik_sim.simulator.ik`), and the
resulting per-servo Dynamixel goal positions are written to IDs
[11, 12, 13, 14, 15] (15 = gripper), in that order.

Per the task, **J2 (servo 12 / theta2) and J4 (servo 14 / theta4) are
reversed** at the position level (|pos - 4096|, angle unchanged) -- the rest
are sent as-is.

Hardware control reference: team-ATOM ver4 follower Dynamixel SDK usage
(ports / control-table addresses mirrored from `ik_sim_to_real`).

Run:  ros2 run mpa_ik_sim ik_sim_topic_controller
Args (optional):  --port /dev/ttyMpaFollower  --baudrate 1000000
Params:  topic (str, default 'ar_result'), alpha_deg (float, -90),
         gripper_deg (float, 180 = mid), enable_torque (bool, true),
         elbow (int, -1)
Behavior: on each `ar_result` message the node first replays the prep
         motion (saved_motions.json index 7) step-by-step, THEN runs the
         IK + gripper-grasp sequence toward the commanded x/y/z.
Service: ~/set_torque (std_srvs/SetBool) to toggle torque at runtime
"""
import sys

import os
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, Bool
from std_srvs.srv import SetBool
import json
from dynamixel_sdk import (
    PortHandler, PacketHandler, GroupSyncWrite, GroupSyncRead, COMM_SUCCESS,
    DXL_LOBYTE, DXL_HIBYTE, DXL_LOWORD, DXL_HIWORD,
)

# Pure IK / mapping helpers (no GUI) -- identical math to ik_sim_to_real.
from mpa_ik_sim.simulator import (
    ik, to_position, gripper_position, ArmParams, DEG_PER_POS,
)


def _to_signed(val: int) -> int:
    """Dynamixel present-current is a 16-bit signed value in 2's complement."""
    return val - 65536 if val > 32767 else val


# ---- Dynamixel control-table addresses (Protocol 2.0, X-series) ------------
ADDR_TORQUE_ENABLE    = 64
ADDR_PROFILE_ACCEL    = 108
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION    = 116
ADDR_PRESENT_CURRENT  = 126
ADDR_PRESENT_POSITION = 132

TORQUE_ENABLE  = 1
TORQUE_DISABLE = 0

PROTOCOL_VERSION = 2.0
BAUDRATE = 1000000
DEFAULT_PORT = "/dev/ttyUSB1"    # /dev/ttyMpaFollower로 고쳐서 사용

# Servo order: 11,12,13,14,15  (15 = gripper) == theta1..theta4, gripper
SERVO_IDS = [11, 12, 13, 14, 15]
REVERSED_JOINTS = {"theta2": True, "theta4": True}   # J2 and J4 reversed
GRIPPER_ID = 15

# --- timing / grasp constants ---------------------------------------------
ARM_PROFILE_VEL_MS     = 2000   # all arm joints move in ~2 s (fixed)
GRIPPER_PROFILE_VEL_MS = 1000   # gripper moves in ~1 s (fixed)
PROFILE_ACCEL_MS       = 500

# Gripper grasp sequence (angles in DEG, converted to position via
# gripper_position()).
GRIPPER_TRAVEL_DEG = 200.0    # gripper angle while the arm is moving (open)
GRIPPER_CLOSED_DEG = 120.0    # gripper angle when closed (load-detected hold)
GRIPPER_HOLD_MS    = 2000     # wait this long after arm arrival before closing
GRIPPER_LOAD_MA    = 600      # stall threshold [mA] -> "object gripped"
# Observed: the gripper actually stops closing at ~position 1784 when it has
# a firm grip, so we command that as the close target (raw position).
GRIPPER_CLOSE_POS  = 1720

# --- place motions (played after a successful grasp) -----------------------
# After the gripper starts closing we simply send the close target (1784) and
# wait a FIXED total delay (close time + hold) before replaying the place
# motion. No arrival check is performed -- the arm moves after GRIP_TO_PLACE_S
# regardless of whether the gripper has physically reached 1784.
GRIPPER_CLOSE_S   = 1.5        # time for the gripper to close (s)
GRASP_TO_PLACE_S = 1.0        # extra hold AFTER closing before placing (s)
GRIP_TO_PLACE_S  = GRIPPER_CLOSE_S + GRASP_TO_PLACE_S   # total close->place delay
PREP_MOTION_INDEX = 7
PLACE_MOTION_BASE = 8         # first place motion index (0-indexed)
PLACE_MOTION_COUNT = 3        # indices 8,9,10
MOTION_FILE       = "saved_motions.json"

# servo order in the saved_motions step arrays (raw Dynamixel positions,
# already in ID order -- NOT re-reversed here).
MOTION_SERVO_IDS = [11, 12, 13, 14, 15]

LEN_GOAL_POSITION = 4   # bytes per Goal Position write (4-byte int32)


class IKSimTopicController(Node):
    def __init__(self):
        super().__init__("ik_sim_topic_controller")

        # --- parse optional cli args (--port / --baudrate) -------------------
        args = rclpy.utilities.remove_ros_args(args=sys.argv)
        self.port_name = DEFAULT_PORT
        self.baudrate = BAUDRATE
        for i, a in enumerate(args):
            if a == "--port" and i + 1 < len(args):
                self.port_name = args[i + 1]
            elif a == "--baudrate" and i + 1 < len(args):
                self.baudrate = int(args[i + 1])

        # --- ROS parameters -------------------------------------------------
        self.declare_parameter("topic", "ar_result")
        self.declare_parameter("alpha_deg", 120.0)
        self.declare_parameter("gripper_deg", 180.0)
        self.declare_parameter("enable_torque", True)
        self.declare_parameter("elbow", -1)   # +1 = elbow up, -1 = elbow down (reversed)
        self.topic_name  = self.get_parameter("topic").value
        self.alpha_deg   = float(self.get_parameter("alpha_deg").value)
        self.grip_deg    = float(self.get_parameter("gripper_deg").value)
        # elbow must be +1 or -1; anything else (incl. -1) is accepted as-is,
        # but we normalize non-+1 to -1 so a user passing -1 gets elbow-down.
        eb = int(self.get_parameter("elbow").value)
        self.elbow       = -1 if eb < 0 else +1
        self.enable_torque = bool(self.get_parameter("enable_torque").value)

        # --- prep-motion player state ---------------------------------------
        self._motions = None
        self._motion_times = None
        self._motion_spin = None
        self._motion_next = None
        self._load_motions()                 # read saved_motions.json
        self._prep_active = False            # True while replaying prep motion
        self._prep_steps = []                # list of (positions[5], move_s, rest_s)
        self._prep_idx = 0                   # current step index
        self._prep_step_start = 0.0          # clock time the current step began
        self._prep_phase = "move"            # "move" (travelling) | "rest" (pausing)
        self._prep_done = False              # prep finished -> IK may start

        # --- place-motion player state -------------------------------------
        # Global-ish counter: which place motion to run after each grasp.
        # 0->motion8, 1->motion9, 2->motion10, 3->motion11, then wraps to 0.
        self._place_counter = 0
        self._place_active = False           # True while replaying a place motion
        self._place_steps = []               # list of (positions[5], move_s, rest_s)
        self._place_idx = 0
        self._place_step_start = 0.0
        self._place_sent = False             # True after current step sent once
        self._place_phase = "move"
        self._grip_trigger_t = None          # when GRASP_TO_PLACE_S delay started
        self._grasped = False                # True between grip and place start
        self._prep_sent = False              # True after current prep step sent once

        # --- latest target state (filled by the subscriber) -----------------
        self._x = 0.05
        self._y = 0.0
        self._z = 0.43
        self._have_target = False
        self._dbg_count = 0     # first ~20 TX lines logged after torque ON
        self._last_pos = None   # previously commanded positions (for delta calc)
        # gripper grasp state machine
        self._grip_phase = "idle"   # idle | move | hold | closing | grasped
        self._grip_arrive_t = None  # time the arm reached the target
        self._grip_close_done_t = None  # when gripper actually reached 1784
        self._grip_blocked = False  # stall current seen -> stop closing

        # --- dynamixel hardware ---------------------------------------------
        self.portHandler = PortHandler(self.port_name)
        self.packetHandler = PacketHandler(PROTOCOL_VERSION)
        self.syncWrite = GroupSyncWrite(
            self.portHandler, self.packetHandler,
            ADDR_GOAL_POSITION, LEN_GOAL_POSITION)
        # gripper current feedback (for stall / load detection while closing)
        self.gripperRead = GroupSyncRead(
            self.portHandler, self.packetHandler,
            ADDR_PRESENT_CURRENT, 2)
        self.gripperRead.addParam(GRIPPER_ID)

        if not self.portHandler.openPort():
            self.get_logger().error(
                f"Cannot open Dynamixel port {self.port_name}. "
                "Running WITHOUT hardware writes.")
            self.hw_ok = False
        elif not self.portHandler.setBaudRate(self.baudrate):
            self.get_logger().error("Cannot set baudrate. No hardware writes.")
            self.hw_ok = False
        else:
            self.hw_ok = True
            self._configure_servos()   # profile + torque off initially

        # --- topics / services / timer --------------------------------------
        self.sub = self.create_subscription(
            Float32MultiArray, self.topic_name, self._on_cmd, 10)
        # Manipulation-finish signal: published True once the LAST place motion
        # of a grasp cycle has finished replaying, so other nodes know the
        # pick-and-place is complete. Reset to False on each new command.
        self.finish_pub = self.create_publisher(
            Bool, "manipulation_finish", 10)
        self.srv = self.create_service(
            SetBool, "~/set_torque", self._set_torque_srv)
        # ~20 Hz drive loop (servos hold position when the target is unchanged).
        self._timer = self.create_timer(0.05, self._tick)

        # Engage torque if requested (after servos are configured).
        self.torque_on = False
        if self.hw_ok and self.enable_torque:
            self._set_torque(True)

        self.get_logger().info(
            f"ik_sim_topic_controller ready. Subscribing to '{self.topic_name}' "
            f"(x=data[1], y=data[2], z=data[3]); J2/J4 reversed; "
            f"alpha={self.alpha_deg}, gripper={self.grip_deg}.")

    # ---- hardware helpers ---------------------------------------------------
    def _chk(self, dxl_id, result, msg):
        if result != COMM_SUCCESS:
            self.get_logger().error(
                f"[{dxl_id}] {msg}: {self.packetHandler.getTxRxResult(result)}")
            return False
        return True

    def _configure_servos(self):
        for dxl_id in SERVO_IDS:
            vel = (GRIPPER_PROFILE_VEL_MS if dxl_id == GRIPPER_ID
                   else ARM_PROFILE_VEL_MS)
            r1, e1 = self.packetHandler.write4ByteTxRx(
                self.portHandler, dxl_id, ADDR_PROFILE_VELOCITY, vel)
            self._chk(dxl_id, r1, "set ProfileVelocity")
            if e1 != 0:
                self.get_logger().error(
                    f"[{dxl_id}] set ProfileVelocity DXL err={e1}")
            r2, e2 = self.packetHandler.write4ByteTxRx(
                self.portHandler, dxl_id, ADDR_PROFILE_ACCEL, PROFILE_ACCEL_MS)
            self._chk(dxl_id, r2, "set ProfileAccel")
            if e2 != 0:
                self.get_logger().error(
                    f"[{dxl_id}] set ProfileAccel DXL err={e2}")
            r3, e3 = self.packetHandler.write1ByteTxRx(
                self.portHandler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            self._chk(dxl_id, r3, "torque OFF")
            if e3 != 0:
                self.get_logger().error(f"[{dxl_id}] torque OFF DXL err={e3}")
        self.get_logger().info(
            f"Servos {SERVO_IDS} configured: arm ProfileVel={ARM_PROFILE_VEL_MS}ms, "
            f"gripper ProfileVel={GRIPPER_PROFILE_VEL_MS}ms, "
            f"ProfileAcc={PROFILE_ACCEL_MS}ms, torque OFF.")

    def _set_torque(self, on: bool):
        if not self.hw_ok:
            return
        val = TORQUE_ENABLE if on else TORQUE_DISABLE
        for dxl_id in SERVO_IDS:
            r, e = self.packetHandler.write1ByteTxRx(
                self.portHandler, dxl_id, ADDR_TORQUE_ENABLE, val)
            self._chk(dxl_id, r, "torque ON" if on else "torque OFF")
            if e != 0:
                self.get_logger().error(
                    f"[{dxl_id}] torque {'ON' if on else 'OFF'} DXL err={e}")
        self.torque_on = on
        self._dbg_count = 0     # re-dump the first ~20 TX lines after each toggle
        self.get_logger().info(
            f"Torque {'ON' if on else 'OFF'} -> "
            f"{'sending positions' if on else 'free to move by hand'}.")

    @staticmethod
    def _rev_pos(pos: int, do_rev: bool) -> int:
        # reverse only the Dynamixel position: |pos - 4096|, angle unchanged.
        # Clipped to 0..4095 so the returned dict is always a valid 12-bit value
        # (ik_sim_to_real clips at send time; this is equivalent).
        if do_rev:
            return int(np.clip(abs(pos - 4096), 0, 4095))
        return int(np.clip(pos, 0, 4095))

    @staticmethod
    def _compute_servo_positions(x, y, z,
                                 alpha_deg=-90.0, grip_deg=180.0, elbow=+1):
        """Solve IK for (x, y, z) and return per-servo positions with J2/J4
        reversed, in ID order 11..15 (theta1..theta4, gripper). Standalone so it
        can be unit-tested without a live node / hardware."""
        p = ArmParams()
        alpha = np.deg2rad(alpha_deg)
        j = ik(np.array([x, y, z]), p, alpha=alpha, elbow_sign=elbow)
        if j is None:
            return None
        raw = {k: to_position(np.rad2deg(j[k]))
               for k in ("theta1", "theta2", "theta3", "theta4")}
        raw["gripper"] = gripper_position(grip_deg)
        out = {k: IKSimTopicController._rev_pos(raw[k], REVERSED_JOINTS.get(k, False))
               for k in ("theta1", "theta2", "theta3", "theta4", "gripper")}
        return out

    def _send_positions(self, pos: dict):
        # enforce fixed timing every send: arm joints 2 s, gripper 1 s.
        for dxl_id in SERVO_IDS:
            vel = (GRIPPER_PROFILE_VEL_MS if dxl_id == GRIPPER_ID
                   else ARM_PROFILE_VEL_MS)
            r, _ = self.packetHandler.write4ByteTxRx(
                self.portHandler, dxl_id, ADDR_PROFILE_VELOCITY, vel)
            self._chk(dxl_id, r, "set ProfileVelocity (fixed)")
        self.syncWrite.clearParam()
        id_keys = ("theta1", "theta2", "theta3", "theta4", "gripper")
        for i, dxl_id in enumerate(SERVO_IDS):
            key = id_keys[i]
            p = int(np.clip(pos[key], 0, 4095))
            param = [DXL_LOBYTE(DXL_LOWORD(p)), DXL_HIBYTE(DXL_LOWORD(p)),
                     DXL_LOBYTE(DXL_HIWORD(p)), DXL_HIBYTE(DXL_HIWORD(p))]
            ok = self.syncWrite.addParam(dxl_id, param)
            if not ok:
                self.get_logger().error(f"[{dxl_id}] addParam FAILED -> not sent")
            elif self._dbg_count < 20:
                self.get_logger().info(
                    f"[TX #{self._dbg_count}] id={dxl_id} key={key} pos={p} "
                    f"rev={REVERSED_JOINTS.get(key, False)}")
        self._dbg_count += 1
        res = self.syncWrite.txPacket()
        if res != COMM_SUCCESS:
            self.get_logger().error(
                f"GroupSyncWrite txPacket failed: "
                f"{self.packetHandler.getTxRxResult(res)}")

    # ---- callbacks ----------------------------------------------------------
    def _on_cmd(self, msg: Float32MultiArray):
        a = msg.data
        if len(a) < 4:
            self.get_logger().warn(
                f"Float32MultiArray too short ({len(a)}); need >=4 "
                f"(data[1..3] = x,y,z). Ignoring.")
            return
        # data[0] is the 1.0 header/enable flag -> ignored.
        self._x = float(a[1])
        self._y = float(a[2])
        self._z = float(a[3])
        self._have_target = True
        # a fresh command means a new manipulation cycle is starting; clear the
        # previous finish signal so listeners re-trigger on completion.
        self._publish_finish(False)
        # We do NOT run IK immediately: first replay the prep motion (index 7),
        # then start the IK + grasp sequence toward this target.
        self._start_prep()
        self.get_logger().info(
            f"cmd x={self._x:.3f} y={self._y:.3f} z={self._z:.3f} "
            f"-> replaying prep motion {PREP_MOTION_INDEX} first.")

    def _load_motions(self):
        """Load saved_motions.json (motions / times / spin_numbers / next_motions)."""
        if self._motions is not None:
            return
        path = os.path.join(os.path.dirname(__file__), MOTION_FILE)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._motions = data["motions"]
            self._motion_times = data.get("times", [])
            self._motion_spin = data.get("spin_numbers", [])
            self._motion_next = data.get("next_motions", [])
            self.get_logger().info(
                f"Loaded {len(self._motions)} motions from {MOTION_FILE}.")
        except Exception as e:
            self.get_logger().error(f"Failed to load {MOTION_FILE}: {e}")
            self._motions = []

    def _start_prep(self):
        """Build the step list for the prep motion and (re)start playback."""
        if not self._motions or PREP_MOTION_INDEX >= len(self._motions):
            self.get_logger().warn(
                f"Prep motion {PREP_MOTION_INDEX} not available; "
                f"skipping straight to IK.")
            self._prep_active = False
            self._prep_done = True
            return
        steps = self._motions[PREP_MOTION_INDEX]
        times = (self._motion_times[PREP_MOTION_INDEX]
                 if PREP_MOTION_INDEX < len(self._motion_times) else [])
        built = []
        for i, step in enumerate(steps):
            step = [int(round(v)) for v in step]
            mv, rt = (2.0, 0.0)
            if i < len(times) and len(times[i]) >= 2:
                mv = float(times[i][0]); rt = float(times[i][1])
            built.append((step, mv, rt))
        self._prep_steps = built
        self._prep_idx = 0
        self._prep_phase = "move"
        self._prep_active = True
        self._prep_done = False
        # reset any in-flight IK grasp state so it starts fresh after prep
        self._grip_phase = "idle"
        self._grip_arrive_t = None
        self._grip_close_start_t = None   # when closing command was sent
        self._grip_blocked = False
        self._grasped = False
        self._grip_trigger_t = None
        self._place_active = False
        self._prep_sent = False
        now = self.get_clock().now().nanoseconds * 1e-9
        self._prep_step_start = now

    def _tick_prep(self):
        """Advance the prep motion playback. Returns True while still playing."""
        if not self._prep_active or not self._prep_steps:
            self._prep_active = False
            self._prep_done = True
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        pos, move_s, rest_s = self._prep_steps[self._prep_idx]
        # Send the step target ONCE at step entry (fixed profile). Then wait the
        # full (move + rest) duration, exactly like the reference code's
        #   publish_position(value, time[step][0]); time.sleep(move + rest)
        if not self._prep_sent:
            self._send_motion_positions(pos)
            self._prep_sent = True
        if (now - self._prep_step_start) >= (move_s + rest_s):
            self._prep_idx += 1
            self._prep_sent = False
            self._prep_step_start = now
            if self._prep_idx >= len(self._prep_steps):
                self._prep_active = False
                self._prep_done = True
                self.get_logger().info("Prep motion complete; IK enabled.")
                return

    def _start_place(self):
        """Build + start the place motion for the current place_counter."""
        idx = PLACE_MOTION_BASE + (self._place_counter % PLACE_MOTION_COUNT)
        if not self._motions or idx >= len(self._motions):
            self.get_logger().warn(
                f"Place motion {idx} not available; skipping.")
            self._grasped = False
            self._grip_trigger_t = None
            return
        steps = self._motions[idx]
        times = (self._motion_times[idx] if idx < len(self._motion_times) else [])
        built = []
        for i, step in enumerate(steps):
            step = [int(round(v)) for v in step]
            mv, rt = (2.0, 0.0)
            if i < len(times) and len(times[i]) >= 2:
                mv = float(times[i][0]); rt = float(times[i][1])
            built.append((step, mv, rt))
        self._place_steps = built
        self._place_idx = 0
        self._place_phase = "move"
        self._place_active = True
        self._grasped = False
        self._grip_trigger_t = None
        self._place_sent = False
        now = self.get_clock().now().nanoseconds * 1e-9
        self._place_step_start = now
        self.get_logger().info(
            f"Starting place motion {idx} (place_counter="
            f"{self._place_counter}).")

    def _tick_place(self):
        """Advance the place-motion playback. Returns True while still playing."""
        if not self._place_active or not self._place_steps:
            self._place_active = False
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        pos, move_s, rest_s = self._place_steps[self._place_idx]
        # Send ONCE at step entry (fixed profile), then wait (move + rest),
        # matching the reference code's publish + sleep(move+rest) model.
        if not self._place_sent:
            self._send_motion_positions(pos)
            self._place_sent = True
        if (now - self._place_step_start) >= (move_s + rest_s):
            self._place_idx += 1
            self._place_sent = False
            self._place_step_start = now
            if self._place_idx >= len(self._place_steps):
                self._place_active = False
                # advance the place counter; wrap after the last place motion
                self._place_counter = (self._place_counter + 1) % PLACE_MOTION_COUNT
                # wait for the next ar_result command before doing IK again
                self._have_target = False
                self.get_logger().info(
                    f"Place motion complete. place_counter="
                    f"{self._place_counter}. Awaiting next command.")
                # signal other nodes that the full manipulation (prep + grasp
                # + place) has finished.
                self._publish_finish(True)
                return
        return True

    def _send_motion_positions(self, pos5):
        """Write raw Dynamixel positions (already in SERVO_IDS order).

        Uses a fixed ProfileVelocity (arm 2 s, gripper 1 s) exactly like the
        IK path. The per-step move/pause timing from saved_motions.json is
        handled by the player waiting (move_s + rest_s) between steps -- same
        model as the original reference code:
            for step: publish_position(value, time[step][0]); sleep(move+rest)
        """
        for dxl_id in MOTION_SERVO_IDS:
            vel = (GRIPPER_PROFILE_VEL_MS if dxl_id == GRIPPER_ID
                   else ARM_PROFILE_VEL_MS)
            r, _ = self.packetHandler.write4ByteTxRx(
                self.portHandler, dxl_id, ADDR_PROFILE_VELOCITY, vel)
            self._chk(dxl_id, r, "set ProfileVelocity (prep)")
        self.syncWrite.clearParam()
        for i, dxl_id in enumerate(MOTION_SERVO_IDS):
            p = int(np.clip(pos5[i], 0, 4095))
            param = [DXL_LOBYTE(DXL_LOWORD(p)), DXL_HIBYTE(DXL_LOWORD(p)),
                     DXL_LOBYTE(DXL_HIWORD(p)), DXL_HIBYTE(DXL_HIWORD(p))]
            ok = self.syncWrite.addParam(dxl_id, param)
            if not ok:
                self.get_logger().error(f"[{dxl_id}] prep addParam FAILED")
        res = self.syncWrite.txPacket()
        if res != COMM_SUCCESS:
            self.get_logger().error(
                f"Prep GroupSyncWrite failed: "
                f"{self.packetHandler.getTxRxResult(res)}")

    # ---- gripper grasp state machine ---------------------------------------
    def _gripper_current_ma(self) -> int:
        """Read present current of the gripper servo, signed mA.

        Mirrors worker_leader_follower_by_button.load_detected: the Present
        Current register (126) is 16-bit signed; Dynamixel reports current in
        2.69 mA units, so we convert to mA for a human-readable threshold.
        """
        if not self.hw_ok:
            return 0
        self.gripperRead.txRxPacket()
        raw = self.gripperRead.getData(GRIPPER_ID, ADDR_PRESENT_CURRENT, 2)
        return int(_to_signed(raw) * 2.69)

    def _tick(self):
        if not (self.torque_on and self.hw_ok):
            return
        # While the prep motion is playing, drive ONLY the saved-motion playback;
        # the IK + grasp sequence is suspended until prep finishes.
        if self._prep_active:
            self._tick_prep()
            return
        # After a firm grip we wait GRASP_TO_PLACE_S, then replay the place
        # motion (index 8 + place_counter). Route to the place player.
        if self._place_active:
            self._tick_place()
            return
        if not self._have_target:
            return
        pos = self._compute_servo_positions(
            self._x, self._y, self._z,
            alpha_deg=self.alpha_deg, grip_deg=self.grip_deg, elbow=self.elbow)
        if pos is None:
            self.get_logger().warn("IK target unreachable; not sending.")
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        grip_pos = self._grasp_step(now)
        pos["gripper"] = int(np.clip(grip_pos, 0, 4095))
        self._last_grip_pos = pos["gripper"]

        # --- send: arm at fixed 2 s, gripper at fixed 1 s -------------------
        self._send_positions(pos)

    def _grasp_step(self, now: float) -> int:
        """Gripper grasp state machine. Returns the commanded gripper position.

        move:    arm moving to IK target ~2 s; gripper held OPEN (230 deg).
        hold:    arm arrived; keep gripper open GRIPPER_HOLD_MS, then close.
        closing: gripper closes until stall current is sensed, then holds.
        """
        travel_pos = gripper_position(GRIPPER_TRAVEL_DEG)   # open angle -> position
        if self._grip_phase in (None, "idle"):
            # fresh move start: schedule arm arrival ~2 s from now (once).
            self._grip_phase = "move"
            self._grip_arrive_t = now + ARM_PROFILE_VEL_MS / 1000.0
            grip_pos = travel_pos
        elif self._grip_phase == "move":
            grip_pos = travel_pos
            # arrival time already set on entry; do not re-arm each tick.
        elif self._grip_phase == "hold":
            grip_pos = travel_pos
            if (self._grip_arrive_t is not None
                    and (now - self._grip_arrive_t) * 1000 >= GRIPPER_HOLD_MS):
                self._grip_phase = "closing"
                self._grip_blocked = False
                self._grip_close_done_t = None     # set when 1784 is reached
                self._grip_trigger_t = None        # armed only after arrival
                self.get_logger().info(
                    f"Gripper: starting to close toward {GRIPPER_CLOSE_POS}.")
        elif self._grip_phase == "closing":
            # Command the close target and wait a FIXED total delay
            # (GRIP_TO_PLACE_S = close time + hold). We do NOT wait for the
            # servo to actually reach 1784 -- the place motion starts after the
            # fixed delay regardless of arrival.
            grip_pos = GRIPPER_CLOSE_POS      # 1784: observed firm-grip position
            if self._grip_close_start_t is None:
                self._grip_close_start_t = now
                self._grip_trigger_t = now + GRIP_TO_PLACE_S
                self._grasped = True
                self.get_logger().warn(
                    f"Gripper: closing toward {GRIPPER_CLOSE_POS}; "
                    f"place in {GRIP_TO_PLACE_S}s (no arrival check).")
            elif now >= self._grip_trigger_t:
                self._grip_phase = "grasped"
                self._start_place()   # begins the place motion (sets _place_active)
        elif self._grip_phase == "grasped":
            # hold the grip while we wait for the place-motion delay to elapse.
            grip_pos = GRIPPER_CLOSE_POS
        else:
            grip_pos = travel_pos

        # arm has arrived (move timer elapsed) -> switch to hold
        if (self._grip_phase == "move" and self._grip_arrive_t is not None
                and now >= self._grip_arrive_t):
            self._grip_phase = "hold"
            self.get_logger().info("Arm arrived; holding gripper open 2 s.")
        return grip_pos

    def _publish_finish(self, done: bool):
        """Publish the manipulation_finish Bool signal.

        `done=True` is sent once the last place motion of a grasp cycle has
        finished; `done=False` resets the signal when a new command arrives.
        """
        if not hasattr(self, "finish_pub"):
            return
        msg = Bool()
        msg.data = bool(done)
        self.finish_pub.publish(msg)
        self.get_logger().info(f"manipulation_finish -> {msg.data}")

    def _set_torque_srv(self, request, response: SetBool.Response):
        self._set_torque(bool(request.data))
        response.success = True
        response.message = f"torque {'ON' if self.torque_on else 'OFF'}"
        return response

    # ---- shutdown -----------------------------------------------------------
    def safe_shutdown(self):
        if self.hw_ok:
            self._set_torque(False)
            self.portHandler.closePort()
            self.get_logger().info("Hardware released.")


def main(args=None):
    rclpy.init(args=args)
    node = IKSimTopicController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.safe_shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
