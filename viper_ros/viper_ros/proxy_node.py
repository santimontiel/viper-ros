#!/usr/bin/env python3
"""
Proxy node for ViPER: Semantic Segmentation and Depth Estimation
from DINOv3 features.

Publishes an example image periodically on a ROS2 topic.
"""

import rclpy
import requests
import numpy as np
from rclpy.node import Node
import torch
from PIL import Image as PILImage

from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class ProxyNode(Node):
    """Proxy node for ViPER inference pipeline."""

    def __init__(
        self,
        input_topic: str = "/camera/image_raw",
    ) -> None:
        """
        Initialize the node and prepare publishers.

        Args:
            input_topic: Topic to publish the camera image.
            output_depth_topic: Placeholder topic for depth map output.
            output_features_topic: Placeholder topic for feature tensor.
        """
        super().__init__("proxy_node")

        self.bridge = CvBridge()

        # Download example image
        url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        self.get_logger().info(f"Downloading example image from {url}")
        image = PILImage.open(requests.get(url, stream=True).raw)
        self.cv_image = np.array(image)

        # Convert to RGB if grayscale
        if len(self.cv_image.shape) == 2:
            self.cv_image = np.stack([self.cv_image] * 3, axis=-1)

        # Create publishers
        self.camera_pub = self.create_publisher(Image, input_topic, 10)

        # Timer for periodic publication
        self.timer = self.create_timer(2.0, self.timer_callback)

        self.get_logger().info("ProxyNode initialized and running.")


    def timer_callback(self) -> None:
        """Periodically publish the image and dummy outputs."""
        # Convert image (numpy) to ROS Image
        msg = self.bridge.cv2_to_imgmsg(self.cv_image, encoding="rgb8")

        # Publish input image
        self.camera_pub.publish(msg)
        self.get_logger().info("Published input image.")


def main(args: list[str] | None = None) -> None:
    """Run the ProxyNode."""
    rclpy.init(args=args)
    proxy_node = ProxyNode()
    rclpy.spin(proxy_node)
    proxy_node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
