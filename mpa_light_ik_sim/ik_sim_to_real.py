"""ROS 2 node: `ik_sim_to_real` -- bridge the IK simulator to real Dynamixels.

Runs the interactive simulator window AND drives the real follower arm:
  - 4-DOF + gripper IK positions computed by simulator.App are sent to Dynamixel
    IDs [11, 12, 13, 14, 15] (15 = gripper), in that order.
  - Time Based Profile: Profile Velocity = 2000 ms, Profile Acceleration = 500 ms,
    so each move is scheduled to complete in ~2 s (slow, safe).
  - A "torque ON/OFF" toggle button in the simulator window gates the hardware
    writes: torque ON -> send positions; torque OFF -> release torque so the user
    can freely move the arm by hand.

Hardware control reference: team-ATOM ver4 follower Dynamixel SDK usage
(ports / control-table addresses mirrored from WorkerDatasetPlayer).

Run:  ros2 run mpa_light_ik_sim ik_sim_to_real
Args (optional):  --port /dev/ttyMpaFollower  --baudrate 1000000
"""
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node

from dynamixel_sdk import (
    PortHandler, PacketHandler, GroupSyncWrite, COMM_SUCCESS,
    DXL_LOBYTE, DXL_HIBYTE, DXL_LOWORD, DXL_HIWORD,
)

from mpa_light_ik_sim.simulator import App


# ---- Dynamixel control-table addresses (Protocol 2.0, X-series) ------------
ADDR_DRIVE_MODE         = 10
ADDR_TORQUE_ENABLE      = 64
TIME_BASED_PROFILE      = 0x04
ADDR_PROFILE_ACCEL      = 108
ADDR_PROFILE_VELOCITY   = 112
ADDR_GOAL_POSITION      = 116

TORQUE_ENABLE  = 1
TORQUE_DISABLE = 0

PROTOCOL_VERSION = 2.0
BAUDRATE = 1000000
DEFAULT_PORT = "/dev/ttyACM0"    # /dev/ttyMpaFollower로 고쳐서 사용

# Servo order requested by the user: 11,12,13,14,15  (15 = gripper)
SERVO_IDS = [11, 12, 13, 14, 15]

# Time Based Profile: 2000 ms velocity, 500 ms accel -> ~2 s slow move.
PROFILE_VELOCITY_MS   = 2000
PROFILE_ACCEL_MS      = 500

# 4-byte goal-position writes
LEN_GOAL_POSITION = 4


class IKSimToReal(Node):
    def __init__(self):
        super().__init__("ik_sim_to_real")

        # --- parse optional cli args (--port / --baudrate) -------------------
        args = rclpy.utilities.remove_ros_args(args=sys.argv)
        self.port_name = DEFAULT_PORT
        self.baudrate = BAUDRATE
        for i, a in enumerate(args):
            if a == "--port" and i + 1 < len(args):
                self.port_name = args[i + 1]
            elif a == "--baudrate" and i + 1 < len(args):
                self.baudrate = int(args[i + 1])

        # --- simulator (provides IK positions) ------------------------------
        self.get_logger().info("Opening simulator window...")
        self.app = App()
        self.torque_on = False   # start released so the user can position by hand
        self._dbg_count = 0      # diagnostic TX-log counter (reset on torque ON)
        self._last_positions = None
        self._add_torque_button()

        # --- dynamixel hardware ---------------------------------------------
        self.portHandler = PortHandler(self.port_name)
        self.packetHandler = PacketHandler(PROTOCOL_VERSION)
        self.syncWrite = GroupSyncWrite(
            self.portHandler, self.packetHandler, ADDR_GOAL_POSITION, LEN_GOAL_POSITION)

        if not self.portHandler.openPort():
            self.get_logger().error(
                f"Cannot open Dynamixel port {self.port_name}. "
                "Running simulator-only (no hardware writes).")
            self.hw_ok = False
        elif not self.portHandler.setBaudRate(self.baudrate):
            self.get_logger().error("Cannot set baudrate. Simulator-only.")
            self.hw_ok = False
        else:
            self.hw_ok = True
            self._configure_servos()   # profile + torque off initially

        # --- main loop tied to the GUI --------------------------------------
        # Drive at ~30 Hz. We use a matplotlib timer so the GUI stays responsive.
        self.app.fig.canvas.start_event_loop = lambda *_: None  # no-op safety
        self._timer = self.app.fig.canvas.new_timer(interval=33)
        self._timer.add_callback(self._tick)
        self._timer.start()

        self.get_logger().info(
            "ik_sim_to_real ready. Use the TORQUE button in the window to engage.")

    # ---- hardware helpers ---------------------------------------------------
    def _chk(self, dxl_id, result, msg):
        """Log a Dynamoel SDK write/read error so a silent failure (e.g. a servo
        that does not respond at the expected ID) is visible in the node logs."""
        if result != COMM_SUCCESS:
            self.get_logger().error(f"[{dxl_id}] {msg}: {self.packetHandler.getTxRxResult(result)}")
            return False
        return True

    def _checked(self, dxl_id, result, error, msg):
        if not self._chk(dxl_id, result, msg):
            return False
        if error:
            self.get_logger().error(
                f"[{dxl_id}] {msg}: {self.packetHandler.getRxPacketError(error)}")
            return False
        return True

    def _configure_servos(self):
        ph, port = self.packetHandler, self.portHandler
        # Release all servos before touching EEPROM. Support the arm first.
        ok = True
        for dxl_id in SERVO_IDS:
            r, e = ph.write1ByteTxRx(port, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)
            ok = self._checked(dxl_id, r, e, "torque OFF") and ok
        if not ok:
            self.hw_ok = False
            return

        for dxl_id in SERVO_IDS:
            mode, r, e = ph.read1ByteTxRx(port, dxl_id, ADDR_DRIVE_MODE)
            if not self._checked(dxl_id, r, e, "read Drive Mode"):
                self.hw_ok = False
                return
            new_mode = mode | TIME_BASED_PROFILE
            if new_mode != mode:
                r, e = ph.write1ByteTxRx(port, dxl_id, ADDR_DRIVE_MODE, new_mode)
                if not self._checked(dxl_id, r, e, "write Drive Mode"):
                    self.hw_ok = False
                    return
            actual, r, e = ph.read1ByteTxRx(port, dxl_id, ADDR_DRIVE_MODE)
            if not self._checked(dxl_id, r, e, "verify Drive Mode") or actual != new_mode:
                self.get_logger().error(f"[{dxl_id}] Drive Mode verification failed")
                self.hw_ok = False
                return
            for addr, value, name in (
                (ADDR_PROFILE_ACCEL, PROFILE_ACCEL_MS, "Profile Acceleration"),
                (ADDR_PROFILE_VELOCITY, PROFILE_VELOCITY_MS, "Profile Velocity"),
            ):
                r, e = ph.write4ByteTxRx(port, dxl_id, addr, value)
                if not self._checked(dxl_id, r, e, f"write {name}"):
                    self.hw_ok = False
                    return
                actual, r, e = ph.read4ByteTxRx(port, dxl_id, addr)
                if not self._checked(dxl_id, r, e, f"verify {name}") or actual != value:
                    self.get_logger().error(f"[{dxl_id}] {name}: expected {value}, read {actual}")
                    self.hw_ok = False
                    return
            self.get_logger().info(
                f"[ID {dxl_id}] Drive Mode: {mode} -> {new_mode}, "
                f"Profile Velocity: {PROFILE_VELOCITY_MS} ms, "
                f"Profile Acceleration: {PROFILE_ACCEL_MS} ms (verified)")
        self.get_logger().info("All servos configured with Time Based Profile.")

    def _set_torque(self, on: bool):
        if not self.hw_ok:
            return
        val = TORQUE_ENABLE if on else TORQUE_DISABLE
        ok = True
        for dxl_id in SERVO_IDS:
            r, e = self.packetHandler.write1ByteTxRx(
                self.portHandler, dxl_id, ADDR_TORQUE_ENABLE, val)
            ok = self._checked(dxl_id, r, e, "torque ON" if on else "torque OFF") and ok
        if not ok and on:
            # Avoid commanding a partially enabled arm.
            self._set_torque(False)
            return
        self.torque_on = on and ok
        self._last_positions = None
        self._dbg_count = 0
        self._update_torque_button()
        self.get_logger().info(f"Torque {'ON' if on else 'OFF'} -> "
                               f"{'sending positions' if on else 'free to move by hand'}.")

    def _send_positions(self, pos: dict):
        """pos: dict with keys theta1..theta4, gripper in ID order 11..15."""
        self.syncWrite.clearParam()
        # ID order 11..15 maps to theta1..theta4, gripper (one key per servo).
        id_keys = ("theta1", "theta2", "theta3", "theta4", "gripper")
        for i, dxl_id in enumerate(SERVO_IDS):
            key = id_keys[i]
            p = int(np.clip(pos[key], 0, 4095))
            param = [DXL_LOBYTE(DXL_LOWORD(p)), DXL_HIBYTE(DXL_LOWORD(p)),
                     DXL_LOBYTE(DXL_HIWORD(p)), DXL_HIBYTE(DXL_HIWORD(p))]
            ok = self.syncWrite.addParam(dxl_id, param)
            if not ok:
                # GroupSyncWrite silently drops a servo whose param fails to
                # register -- surface it so a missing 11..14 is visible.
                self.get_logger().error(f"[{dxl_id}] addParam FAILED -> not sent")
                self.syncWrite.clearParam()
                return False
            elif self._dbg_count < 20:
                # first ~0.7 s: log every commanded value to confirm 11..14 move
                self.get_logger().info(f"[TX #{self._dbg_count}] id={dxl_id} "
                                       f"key={key} pos={p} rev={self.app.rev[key]}")
        self._dbg_count += 1
        res = self.syncWrite.txPacket()
        if res != COMM_SUCCESS:
            self.get_logger().error(f"GroupSyncWrite txPacket failed: "
                                    f"{self.packetHandler.getTxRxResult(res)}")
            return False
        return True

    # ---- GUI torque button --------------------------------------------------
    def _add_torque_button(self):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button
        # place the torque toggle on the same row as the elbow button, to its
        # right, above the link-length boxes (so nothing overlaps the boxes).
        self.b_torque = Button(
            self.app.fig.add_axes([0.79, 0.37, 0.19, 0.04]), "torque: off")
        self.b_torque.on_clicked(lambda _: self._on_torque_toggle())

    def _on_torque_toggle(self):
        self._set_torque(not self.torque_on)

    def _update_torque_button(self):
        if hasattr(self, "b_torque"):
            self.b_torque.label.set_text("torque: " + ("on" if self.torque_on else "off"))
            self.b_torque.color = "orange" if self.torque_on else "lightgray"
            self.app.fig.canvas.draw_idle()

    # ---- periodic tick ------------------------------------------------------
    def _tick(self):
        try:
            pos = self.app.get_servo_positions()
            if pos is None:
                # unreachable target -> hold (do not command garbage).
                self.get_logger().warn("IK target unreachable; not sending positions.")
                return
            if self.torque_on and self.hw_ok:
                command = tuple(int(np.clip(pos[k], 0, 4095)) for k in
                                ("theta1", "theta2", "theta3", "theta4", "gripper"))
                if command != self._last_positions:
                    if self._send_positions(pos):
                        self._last_positions = command
        except Exception as exc:  # noqa: BLE001 - keep the GUI timer alive at all costs
            self.get_logger().error(f"_tick error (ignored): {exc}")

    # ---- shutdown ----------------------------------------------------------
    def safe_shutdown(self):
        if self.hw_ok:
            self._set_torque(False)
            self.get_logger().info("Hardware released.")
        self.portHandler.closePort()


def main(args=None):
    rclpy.init(args=args)
    node = IKSimToReal()
    try:
        # The matplotlib window blocks in plt.show(); spin the ROS node in a
        # background thread-free manner by pumping rclpy inside the GUI loop via
        # a small periodic call, then show().
        import threading
        spin_thread = threading.Thread(target=lambda: rclpy.spin(node), daemon=True)
        spin_thread.start()
        node.app.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.safe_shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
