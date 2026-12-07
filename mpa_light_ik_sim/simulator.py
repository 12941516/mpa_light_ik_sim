"""Interactive 4-DOF + 1-gripper manipulator IK visualizer (ROS-independent core).

This is the GUI core shared by the `mpa_ik_sim` ROS 2 node. It contains the
kinematics (FK/IK), the Dynamixel position mapping, and the matplotlib interactive
`App`. Running this module directly (`python simulator.py`) opens the window on a
desktop; the ROS node `ik_sim` imports `App` and calls `App().show()` under `ros2 run`.

- Sliders for x, y, z (tip position) and alpha (gripper tilt).
- Text boxes for every link length (h_base, L1, L2, L3, L4); live.
- Numeric joint-angle readout (theta1..4, in degrees) + reachability.
- Elbow up/down toggle, per-joint Dynamixel position reversal buttons.
- Gripper: rigid plate at the end of L4; 150=open, 180=mid, 240=closed.

Self-test:  python simulator.py --selftest   (headless, saves png)
Headless:    python simulator.py --save out.png
Normal run:  python simulator.py             (interactive window)
"""
import os
import sys
import numpy as np
import matplotlib
# Pick a backend that works on the Jetson / desktop Linux:
#   - DISPLAY set (monitor / ssh -X / VNC) -> TkAgg for an interactive window
#   - no DISPLAY (headless) or --selftest/--save -> Agg (save PNG only)
if "--selftest" in sys.argv or "--save" in sys.argv or not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
else:
    matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
# Register the 3D projection. On Debian/Ubuntu matplotlib builds (e.g. the
# python3-matplotlib that ships with ROS 2 Galactic) the '3d' projection is NOT
# auto-registered; importing the toolkit once makes projection="3d" available.
import mpl_toolkits.mplot3d  # noqa: F401
from matplotlib.widgets import Slider, TextBox, Button
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class ArmParams:
    h_base: float = 0.000    # yaw axis height above fixed plate [m]
    L1: float = 0.125        # vertical post yaw->J2 [m]
    L2: float = 0.195        # J2 -> J3 [m]
    L3: float = 0.180        # J3 -> J4 [m]
    L4: float = 0.120        # J4 -> gripper tip [m]
    lim_pitch: Tuple[float, float] = (-2.79, 2.79)  # ~+-160 deg (Dynamixel class)

    @property
    def reach(self) -> float:
        return self.L2 + self.L3 + self.L4


# --- Dynamixel position mapping (12-bit, 0..4095) -------------------------
# Reference: the arm straight up in an "I" (z-up, every link vertical) has
# joints other than J3 at 180 deg == position 2047. J3 has a -90 deg offset.
DYNA_MIN, DYNA_MAX, DYNA_MID = 0, 4095, 2047
DEG_PER_POS = 360.0 / 4096.0  # 0.08789 deg per position tick


JOINT_OFFSET_DEG = {"theta3": -90.0}  # ID 13: CCW +90 deg maps to 180 deg


def motor_delta_deg(key: str, radians: float) -> float:
    return float(np.rad2deg(radians)) + JOINT_OFFSET_DEG.get(key, 0.0)


def motor_angle_deg(key: str, radians: float) -> float:
    return 180.0 + motor_delta_deg(key, radians)


def motor_position(key: str, radians: float, reverse: bool = False) -> int:
    delta = motor_angle_deg(key, radians) - 180.0
    if key == "theta3" and reverse:
        delta = -delta  # reverse about 180 deg / 2047, not about 2048
    pos = to_position(delta)
    return App._rev_pos(pos, reverse) if key != "theta3" else pos


def to_position(deg: float) -> int:
    """Joint angle in degrees -> Dynamixel position 0..4095 (clipped)."""
    return int(np.clip(round(DYNA_MID + deg / DEG_PER_POS), DYNA_MIN, DYNA_MAX))


# Link colors: dark -> bright blue as the link goes up the chain.
LINK_COLORS = ["#0b1d51", "#15489b", "#2b7bd6", "#5fb0ff"]
OPEN_HALF = 0.05  # gripper fully-open finger half-width [m]


def gripper_half(grip_deg: float) -> float:
    """Gripper finger half-opening [m]. 150 deg=fully open, 180=mid, 240=closed."""
    frac = (240.0 - grip_deg) / (240.0 - 150.0)
    return OPEN_HALF * float(np.clip(frac, 0.0, 1.0))


def gripper_position(grip_deg: float) -> int:
    """Gripper servo position: absolute-angle linear map, 180 deg = 2047.

    Unlike the arm joints (measured from the I-shape), the gripper slider is an
    absolute angle, so 180 deg must read 2047 directly (not via I-shape offset).
    """
    return to_position(grip_deg - 180.0)


def fk(joints, p: ArmParams) -> dict:
    t1, t2, t3, t4 = (joints[k] for k in ("theta1", "theta2", "theta3", "theta4"))
    c1, s1 = np.cos(t1), np.sin(t1)

    def u(beta):
        # beta = angle measured FROM the vertical (z) axis; beta=0 -> straight up
        # (I-shape). Motor-specific offsets are applied separately from FK.
        sb = np.sin(beta)
        return np.array([sb * c1, sb * s1, np.cos(beta)])

    p0 = np.array([0.0, 0.0, p.h_base])
    p2 = p0 + np.array([0.0, 0.0, p.L1])
    b2, b3, b4 = t2, t2 + t3, t2 + t3 + t4
    p3 = p2 + p.L2 * u(b2)
    p4 = p3 + p.L3 * u(b3)
    pee = p4 + p.L4 * u(b4)
    # gripper: rigid plate at the end of L4, its two tip corners lie in the body
    # X direction (perpendicular to the link, horizontal) at +/- OPEN_HALF.
    screw = np.array([-s1, c1, 0.0])            # body X = horizontal, perp to link
    g0 = pee + OPEN_HALF * screw
    g1 = pee - OPEN_HALF * screw
    return {"p0": p0, "p2": p2, "p3": p3, "p4": p4, "pee": pee,
            "tilt": b4, "screw": screw, "g0": g0, "g1": g1}


def ik(target, p: ArmParams, alpha: float = -np.pi / 2, elbow_sign: int = +1):
    """Analytical IK. Joint angles are measured FROM THE VERTICAL (I-shape=0 rad).

    target  : (x, y, z) world tip position [m]
    alpha   : desired in-plane end tilt, measured FROM THE VERTICAL [rad];
              -90 deg -> gripper points straight down (good for picking).
    """
    x, y, z = target
    if np.hypot(x, y) < 1e-9:
        return None  # target on the yaw axis -> theta1 singular
    theta1 = np.arctan2(y, x)
    r = np.hypot(x, y)
    z2 = p.h_base + p.L1
    rx, rz = r, z - z2                       # target relative to J2, in the plane
    # wrist (J4) position: back off the gripper along its vertical-referenced tilt
    wx = rx - p.L4 * np.sin(alpha)
    wz = rz - p.L4 * np.cos(alpha)
    q = np.hypot(wx, wz)
    cos_g = (q * q - p.L2 ** 2 - p.L3 ** 2) / (2 * p.L2 * p.L3)
    if cos_g < -1 or cos_g > 1:
        return None  # wrist outside the 2-link reach
    gamma = elbow_sign * np.arccos(np.clip(cos_g, -1.0, 1.0))
    # 2-link solution in the standard horizontal reference (a2 = link2 dir from
    # horizontal, gamma = elbow angle). Convert to VERTICAL reference (I-shape=0)
    # to match FK: beta = pi/2 - a.
    a2 = np.arctan2(wz, wx) - np.arctan2(p.L3 * np.sin(gamma),
                                         p.L2 + p.L3 * np.cos(gamma))
    theta2 = np.pi / 2 - a2
    theta3 = -gamma
    theta4 = alpha - theta2 - theta3
    joints = {"theta1": theta1, "theta2": theta2, "theta3": theta3, "theta4": theta4}
    lo, hi = p.lim_pitch
    for k in ("theta2", "theta3", "theta4"):
        if not (lo <= joints[k] <= hi):
            joints["_limit"] = k
    return joints


class App:
    def __init__(self):
        self.p = ArmParams()
        self.elbow = +1
        self.alpha_deg = -90.0
        self.grip_deg = 180.0  # mid opening by default
        # per-joint Dynamixel position reversal (R = |val - 4096|, angle unchanged)
        self.rev = {"theta1": False, "theta2": False, "theta3": False,
                    "theta4": False, "gripper": False}
        self.rev_btns = {}

        self.fig = plt.figure(figsize=(11, 8))
        self.ax3 = self.fig.add_axes([0.06, 0.34, 0.50, 0.56], projection="3d")
        self.ax_info = self.fig.add_axes([0.60, 0.40, 0.36, 0.50])
        self.ax_info.axis("off")
        self.info_txt = self.ax_info.text(0.0, 1.0, "", va="top", ha="left",
                                          family="monospace", fontsize=10)

        self._build_sliders()
        self._build_link_boxes()
        self._build_buttons()

        # static plate circle at z = 0
        th = np.linspace(0, 2 * np.pi, 48)
        self.ax3.plot(0.18 * np.cos(th), 0.18 * np.sin(th), np.zeros_like(th),
                      color="gray", lw=1)
        self.ax3.set_xlabel("X [m]"); self.ax3.set_ylabel("Y [m]"); self.ax3.set_zlabel("Z [m]")
        try:
            self.ax3.set_box_aspect([1, 1, 1])
        except Exception:
            pass
        self._set_view()  # fix z=0 at the bottom, show >=0.35 m

    def _set_view(self):
        """Init artists once and lock the view (z=0 at bottom, whole arm visible)."""
        self._init_artists()
        self._set_limits()
        self.update()

    def _init_artists(self):
        """Create the drawable objects exactly once. Calling this again would
        accumulate extra line/scatter objects on the 3D axes (ghost trails),
        so it must only run at startup."""
        # 4 links drawn as separate colored segments (dark -> bright blue).
        self.link_lines = []
        for col in LINK_COLORS:
            ln, = self.ax3.plot([], [], [], "-", color=col, lw=5)
            self.link_lines.append(ln)
        self.jpts = self.ax3.scatter([0] * 5, [0] * 5, [0] * 5,
                                     c="#2ca02c", s=45, depthshade=False)
        self.grip_line, = self.ax3.plot([], [], [], "-", color="#0b1d51", lw=4)
        self.tip = self.ax3.scatter([], [], [], c="#2ca02c", s=55, marker="^", depthshade=False)
        self.tgt = self.ax3.scatter([], [], [], c="red", s=110, marker="*", depthshade=False)

    def _set_limits(self):
        """Update axis limits only (called on link-length change). Reuses the
        existing artist objects, so no ghost trails are created."""
        half = max(0.30, self.p.reach * 0.6)   # >=0.30 m half-width
        ztop = max(0.35, self.p.L1 + self.p.reach) + 0.03
        self.ax3.set_xlim(-half, half)
        self.ax3.set_ylim(-half, half)
        self.ax3.set_zlim(-0.45, ztop)          # allow the tip to go below z=0

    # ---- widget construction ---------------------------------------------
    def _build_sliders(self):
        def ax(y):
            return self.fig.add_axes([0.07, y, 0.34, 0.04])
        self.sx = Slider(ax(0.27), "x [m]", -0.5, 0.5, valinit=0.05)
        self.sy = Slider(ax(0.21), "y [m]", -0.5, 0.5, valinit=0.03)
        self.sz = Slider(ax(0.15), "z [m]", -0.40, 0.70, valinit=0.43)
        self.sa = Slider(ax(0.09), "alpha [deg]", -180.0, 180.0, valinit=self.alpha_deg)
        self.sg = Slider(ax(0.03), "gripper [deg]", 150.0, 240.0, valinit=self.grip_deg)
        for s in (self.sx, self.sy, self.sz, self.sa, self.sg):
            s.on_changed(self._on_slider)
        self._build_pose_entries()

    def _build_pose_entries(self):
        """Numeric text boxes for x/y/z, placed to the right of their sliders
        (mirrors the link-length TextBoxes). Typing a value and pressing Enter
        drives the matching slider."""
        def ax(y):
            return self.fig.add_axes([0.47, y, 0.10, 0.04])
        self.ent = {}
        for name, slider, y in (("x", self.sx, 0.27), ("y", self.sy, 0.21),
                                ("z", self.sz, 0.15)):
            box = TextBox(ax(y), name, initial=f"{slider.val:.3f}")
            box.on_submit(lambda txt, sl=slider: self._on_pose_entry(sl, txt))
            self.ent[name] = box

    def _on_pose_entry(self, slider, txt):
        try:
            v = float(txt)
        except ValueError:
            return  # ignore non-numeric input; slider keeps its current value
        # clip to the slider range so out-of-range typing can't break the IK
        v = max(slider.valmin, min(slider.valmax, v))
        slider.set_val(v)

    def _build_link_boxes(self):
        def ax(y):
            return self.fig.add_axes([0.60, y, 0.30, 0.045])
        self.tb = {}
        rows = [("h_base", self.p.h_base), ("L1", self.p.L1), ("L2", self.p.L2),
                ("L3", self.p.L3), ("L4", self.p.L4)]
        for i, (name, val) in enumerate(rows):
            a = ax(0.30 - i * 0.06)
            box = TextBox(a, name, initial=f"{val:.3f}")
            box.on_submit(self._on_link)
            self.tb[name] = box

    def _build_buttons(self):
        self.b_elbow = Button(self.fig.add_axes([0.60, 0.37, 0.18, 0.04]), "elbow: up")
        self.b_elbow.on_clicked(self._on_elbow)
        # per-joint position-reversal buttons, top row above the info panel.
        labels = [("theta1", "J1"), ("theta2", "J2"),
                  ("theta3", "J3"), ("theta4", "J4"),
                  ("gripper", "GRIP")]
        bw = 0.072
        for i, (key, lbl) in enumerate(labels):
            b = Button(self.fig.add_axes([0.60 + i * bw, 0.91, bw - 0.006, 0.035]),
                       lbl, color="lightgray")
            b.on_clicked(lambda _, k=key: self._on_rev(k))
            self.rev_btns[key] = b

    # ---- callbacks ---------------------------------------------------------
    def _on_slider(self, _):
        self.alpha_deg = self.sa.val
        self.grip_deg = self.sg.val
        # reflect the new slider values back into the x/y/z text boxes
        for name, slider in (("x", self.sx), ("y", self.sy), ("z", self.sz)):
            if name in self.ent:
                self.ent[name].set_val(f"{slider.val:.3f}")
        self.update()

    def _on_link(self, _):
        try:
            self.p.h_base = float(self.tb["h_base"].text)
            self.p.L1 = float(self.tb["L1"].text)
            self.p.L2 = float(self.tb["L2"].text)
            self.p.L3 = float(self.tb["L3"].text)
            self.p.L4 = float(self.tb["L4"].text)
        except ValueError:
            pass
        self._set_limits()   # reuse existing artists (no ghost trails)
        self.update()

    def _on_elbow(self, _):
        self.elbow *= -1
        self.b_elbow.label.set_text("elbow: " + ("up" if self.elbow > 0 else "down"))
        self.update()

    def _on_rev(self, key):
        self.rev[key] = not self.rev[key]
        self.rev_btns[key].color = "orange" if self.rev[key] else "lightgray"
        self.rev_btns[key].hovercolor = "orange" if self.rev[key] else "0.95"
        self.update()

    @staticmethod
    def _rev_pos(pos: int, do_rev: bool) -> int:
        # reverse only the Dynamixel position: |pos - 4096|, angle unchanged.
        return int(abs(pos - 4096)) if do_rev else pos

    def get_servo_positions(self) -> Optional[dict]:
        """Return the current per-servo Dynamixel positions in ID order
        [11, 12, 13, 14, 15] = [J1, J2, J3, J4, gripper], applying the per-joint
        reversal flags. Returns None if the IK target is currently unreachable."""
        target = np.array([self.sx.val, self.sy.val, self.sz.val])
        alpha = np.deg2rad(self.alpha_deg)
        j = ik(target, self.p, alpha=alpha, elbow_sign=self.elbow)
        if j is None:
            return None
        pos = {k: motor_position(k, j[k], self.rev[k]) for k in ("theta1", "theta2", "theta3", "theta4")}
        pos_grip = gripper_position(self.grip_deg)
        out = {
            "theta1": pos["theta1"],
            "theta2": pos["theta2"],
            "theta3": pos["theta3"],
            "theta4": pos["theta4"],
            "gripper": self._rev_pos(pos_grip, self.rev["gripper"]),
        }
        return out

    # ---- core redraw -------------------------------------------------------
    def update(self, *_):
        # The robot base frame IS the GUI world frame: yaw 0 deg (I-shape)
        # points along +x, so a +x slider target reaches straight out without
        # any 180 deg turn. Solve IK and display FK in this single frame.
        target = np.array([self.sx.val, self.sy.val, self.sz.val])
        alpha = np.deg2rad(self.alpha_deg)
        j = ik(target, self.p, alpha=alpha, elbow_sign=self.elbow)

        self.tgt._offsets3d = ([target[0]], [target[1]], [target[2]])

        if j is None:
            for ln in self.link_lines:
                ln.set_data([], [])
                ln.set_3d_properties([])
            self.jpts._offsets3d = ([], [], [])
            self.grip_line.set_data([], [])
            self.grip_line.set_3d_properties([])
            self.tip._offsets3d = ([], [], [])
            self.info_txt.set_text(
                f"TARGET   : {target[0]:+.3f}, {target[1]:+.3f}, {target[2]:+.3f}\n"
                f"ALPHA    : {self.alpha_deg:+.1f} deg\n"
                f"ELBOW    : {'up' if self.elbow>0 else 'down'}\n\n"
                f"*** UNREACHABLE ***\n"
                f"(wrist point outside L2+L3 reach = {self.p.L2+self.p.L3:.3f} m)")
            self.fig.canvas.draw_idle()
            return

        f = fk(j, self.p)
        pts = np.array([f["p0"], f["p2"], f["p3"], f["p4"], f["pee"]])
        seg = [(pts[0], pts[1]), (pts[1], pts[2]),
               (pts[2], pts[3]), (pts[3], pts[4])]
        for ln, (a, b) in zip(self.link_lines, seg):
            ln.set_data([a[0], b[0]], [a[1], b[1]])
            ln.set_3d_properties([a[2], b[2]])
        self.jpts._offsets3d = (pts[:, 0].tolist(), pts[:, 1].tolist(), pts[:, 2].tolist())
        self.tip._offsets3d = ([f["pee"][0]], [f["pee"][1]], [f["pee"][2]])

        # gripper: rigid plate at the end of L4; opening set by the gripper slider.
        gh = gripper_half(self.grip_deg)
        pee_w = pts[4]
        screw_w = f["screw"]   # body X dir
        g0 = pee_w + gh * screw_w
        g1 = pee_w - gh * screw_w
        self.grip_line.set_data([g0[0], g1[0]], [g0[1], g1[1]])
        self.grip_line.set_3d_properties([g0[2], g1[2]])
        lim = j.get("_limit")
        disp = lambda k: motor_angle_deg(k, j[k])
        # raw Dynamixel positions (per-joint, I-shape reference)
        pos = {k: motor_position(k, j[k], self.rev[k]) for k in ("theta1", "theta2", "theta3", "theta4")}
        pos_grip = gripper_position(self.grip_deg)
        # apply per-joint reversal to the DISPLAYED position only (angle unchanged)
        dpos = pos
        dpos_grip = self._rev_pos(pos_grip, self.rev["gripper"])
        rmark = lambda k: " R" if self.rev[k] else "  "
        self.info_txt.set_text(
            f"TARGET   : {target[0]:+.3f}, {target[1]:+.3f}, {target[2]:+.3f}\n"
            f"ALPHA    : {self.alpha_deg:+.1f} deg\n"
            f"ELBOW    : {'up' if self.elbow>0 else 'down'}\n"
            f"REACH    : {self.p.reach:.3f} m\n"
            f"---------------------------------\n"
            f"(I-shape: J3=90 deg; others=180 deg)\n"
            f"rev buttons above flip displayed position only\n"
            f"joint      deg        pos{'(R=reversed)'}\n"
            f"theta1    : {disp('theta1'):+7.2f}   {dpos['theta1']:>4}{rmark('theta1')}\n"
            f"theta2    : {disp('theta2'):+7.2f}   {dpos['theta2']:>4}{rmark('theta2')}\n"
            f"theta3    : {disp('theta3'):+7.2f}   {dpos['theta3']:>4}{rmark('theta3')}\n"
            f"theta4    : {disp('theta4'):+7.2f}   {dpos['theta4']:>4}{rmark('theta4')}\n"
            f"---------------------------------\n"
            f"GRIPPER   : {self.grip_deg:7.1f} deg  pos {dpos_grip:>4}{rmark('gripper')}  "
            f"{'OPEN' if self.grip_deg < 180 else ('CLOSED' if self.grip_deg > 180 else 'MID')}\n"
            f"{'OK within joint limits' if not lim else 'JOINT LIMIT! ' + lim}")
        self.fig.canvas.draw_idle()

    def show(self):
        self.fig.suptitle("4-DOF manipulator - drag sliders / edit link lengths")
        plt.show()


def _selftest():
    # Verify base mapping and J3-specific motor offset.
    assert motor_angle_deg("theta3", np.pi / 2) == 180.0
    assert motor_position("theta3", np.pi / 2, False) == 2047
    assert motor_position("theta3", np.pi / 2, True) == 2047
    assert to_position(motor_delta_deg("theta3", 0.0)) == 1023
    assert to_position(motor_delta_deg("theta3", np.pi / 2)) == 2047
    assert to_position(motor_delta_deg("theta2", 0.0)) == 2047
    assert to_position(0.0) == 2047, "I-shape must map to pos 2047"
    assert to_position(90.0) == 3071, "90 deg -> 3071"
    assert to_position(180.0) == 4095, "180 deg -> 4095 (clipped at max)"
    assert to_position(-180.0) == 0, "-180 deg -> 0 (clipped at min)"
    assert to_position(9999.0) == 4095 and to_position(-9999.0) == 0, "clip to 0..4095"
    # gripper mapping
    assert abs(gripper_half(150.0) - OPEN_HALF) < 1e-9, "150 -> fully open"
    assert abs(gripper_half(180.0) - 2.0 / 3.0 * OPEN_HALF) < 1e-9, "180 -> mid opening"
    assert abs(gripper_half(240.0)) < 1e-9, "240 -> closed"
    assert abs(gripper_half(120.0) - OPEN_HALF) < 1e-9, "clamped open below 150"
    assert abs(gripper_half(260.0)) < 1e-9, "clamped closed above 240"
    # gripper position: absolute-angle map, 180 deg -> 2047 (NOT I-shape based).
    assert gripper_position(180.0) == 2047, "gripper 180 -> 2047"
    assert gripper_position(150.0) == 1706, "gripper 150 -> 1706"
    assert gripper_position(240.0) == 2730, "gripper 240 -> 2730"
    # reversal: |pos - 4096|, angle untouched.
    assert App._rev_pos(2047, True) == 2049, "rev 2047 -> 2049"
    assert App._rev_pos(0, True) == 4096, "rev 0 -> 4096"
    assert App._rev_pos(4095, True) == 1, "rev 4095 -> 1"
    assert App._rev_pos(2047, False) == 2047, "no rev keeps value"
    # I-shape FK tip height
    p = ArmParams()
    f = fk({"theta1": 0.0, "theta2": 0.0, "theta3": 0.0, "theta4": 0.0}, p)
    expect_z = p.h_base + p.L1 + p.L2 + p.L3 + p.L4
    assert abs(f["pee"][2] - expect_z) < 1e-9, "I-shape tip height wrong"
    # IK -> FK round trip
    tgt = np.array([0.04, 0.03, 0.42])
    jr = ik(tgt, p, alpha=-np.pi / 2, elbow_sign=+1)
    assert jr is not None, "reachable target failed IK"
    resid = np.linalg.norm(fk(jr, p)["pee"] - tgt)
    assert resid < 1e-9, f"IK/FK round trip residual too large: {resid}"
    # Base-frame convention: yaw 0 deg (I-shape) points along +x, so a +x
    # target must NOT require a 180 deg turn (theta1 ~ 0, not ~pi).
    w = np.array([0.05, 0.0, 0.43])            # straight out along +x
    jx = ik(w, p, alpha=-np.pi / 2, elbow_sign=+1)
    assert abs(jx["theta1"]) < 1e-9, f"+x target should keep yaw ~0, got {jx['theta1']}"
    # I-shape (all joints 0) tip must point straight up, not lean toward -x.
    f0 = fk({"theta1": 0.0, "theta2": 0.0, "theta3": 0.0, "theta4": 0.0}, p)
    assert abs(f0["pee"][0]) < 1e-9 and abs(f0["pee"][1]) < 1e-9, "I-shape must be on z axis"
    # FK tip must hit the world target exactly (no frame transform).
    assert np.linalg.norm(fk(jx, p)["pee"] - w) < 1e-9, "FK must hit +x target"
    # -x target should require a ~180 deg yaw turn (opposite direction).
    jxm = ik(np.array([-0.05, 0.0, 0.43]), p, alpha=-np.pi / 2, elbow_sign=+1)
    assert abs(abs(jxm["theta1"]) - np.pi) < 1e-9, "opposite target should yaw ~180 deg"
    # ghost-trail regression: changing link lengths must NOT accumulate artists.
    app = App()
    app.sx.set_val(0.04); app.sy.set_val(0.03); app.sz.set_val(0.42)
    app.sa.set_val(-90)
    for g, name in ((150.0, "open"), (180.0, "mid"), (240.0, "closed")):
        app.sg.set_val(g)
        app.update()
        app.fig.savefig(f"ik_gui_gripper_{name}.png", dpi=110)
    n0 = len(app.ax3.collections) + len(app.ax3.lines)
    for _ in range(5):
        app.p.L2 = 0.30
        app._on_link("")
        app.p.L2 = 0.195
        app._on_link("")
    n1 = len(app.ax3.collections) + len(app.ax3.lines)
    assert n1 == n0, f"link change accumulated artists: {n0} -> {n1} (ghost trails)"
    app.sg.set_val(180.0); app.update()
    app.fig.savefig("ik_gui_selftest.png", dpi=110)
    print("selftest OK -> ik_gui_selftest.png (+ gripper open/mid/closed, ghost-check)")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    elif "--save" in sys.argv:
        out = "ik_gui_render.png"
        for a in sys.argv[sys.argv.index("--save") + 1:]:
            if not a.startswith("-"):
                out = a
                break
        app = App()
        app.update()
        app.fig.savefig(out, dpi=120)
        print(f"rendered -> {out}")
    else:
        App().show()
