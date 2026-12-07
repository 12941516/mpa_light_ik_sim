"""ROS 2 node: runs the interactive IK simulator GUI.

Launched via `ros2 run mpa_light_ik_sim ik_sim`.
This node ONLY opens the matplotlib interactive window (same as the desktop GUI);
it does not yet drive any Dynamixel hardware. The window runs on the X display
available to the Jetson (monitor, ssh -X, or VNC). If no DISPLAY is present the
node logs an error and exits instead of crashing.

Backend selection lives in simulator.py (TkAgg when DISPLAY is set, Agg otherwise).
"""
import rclpy
from rclpy.node import Node

from mpa_light_ik_sim.simulator import App


class IKSimulatorNode(Node):
    def __init__(self):
        super().__init__("mpa_ik_sim")
        self.get_logger().info(
            "Starting 4-DOF IK simulator window... "
            "(needs a DISPLAY: Jetson monitor / ssh -X / VNC)"
        )
        try:
            self._app = App()
            self._app.show()
        except Exception as e:  # noqa: BLE001 - surface GUI backend errors clearly
            self.get_logger().error(
                f"Failed to open simulator window: {e}. "
                "Set DISPLAY (monitor / ssh -X / VNC) and ensure python3-tk + "
                "matplotlib TkAgg backend are installed."
            )
            raise


def main(args=None):
    rclpy.init(args=args)
    node = IKSimulatorNode()
    # App.show() blocks in plt.show(); rclpy.spin is not strictly needed, but we
    # keep the node alive/clean so Ctrl-C shuts everything down properly.
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
