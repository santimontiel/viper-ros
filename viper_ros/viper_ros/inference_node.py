from typing import Literal

import rclpy
from rclpy.node import Node
import torch
import rootutils
import cv2
import numpy as np

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1" 

from viper_ros.viper.modeling.models.dinov3_timm import DinoV3FromTimm
from viper_ros.viper.utils import labels_to_colors, extract_pca_features


class InferenceNode(Node):
    """ROS2 node for ViPER: Semantic Segmentation and Depth Estimation from
    DINOv3 features.
    """

    def __init__(
        self,
        model_path: str,
        device: str,
        input_topic: str = "/camera/image_raw",
        output_segmentation_topic: str = "/viper/semantics",
        output_depth_topic: str = "/viper/depth",
        output_features_topic: str = "/viper/features",
        enable_segmentation: bool = True,
        enable_depth: bool = True,
        enable_features: bool = True,
        inference_dtype: Literal["float32", "bfloat16"] = "float32",
    ) -> None:
    
        super().__init__('inference_node')

        # Declare parameters.
        self.declare_parameter("model_path", model_path)
        self.declare_parameter("device", device)
        self.declare_parameter("input_topic", input_topic)
        self.declare_parameter("output_segmentation_topic", output_segmentation_topic)
        self.declare_parameter("output_depth_topic", output_depth_topic)
        self.declare_parameter("output_features_topic", output_features_topic)
        self.declare_parameter("enable_segmentation", enable_segmentation)
        self.declare_parameter("enable_depth", enable_depth)
        self.declare_parameter("enable_features", enable_features)
        self.declare_parameter("inference_dtype", inference_dtype)
        self.model_path = self.get_parameter("model_path").get_parameter_value().string_value
        self.device = self.get_parameter("device").get_parameter_value().string_value
        self.enable_segmentation = self.get_parameter("enable_segmentation").get_parameter_value().bool_value
        self.enable_depth = self.get_parameter("enable_depth").get_parameter_value().bool_value
        self.enable_features = self.get_parameter("enable_features").get_parameter_value().bool_value
        self.inference_dtype = self.get_parameter("inference_dtype").get_parameter_value().string_value

        # Instantiate CvBridge.
        self.bridge = CvBridge()

        # Declare publishers and subscribers.
        self.segmentation_pub = self.create_publisher(Image, output_segmentation_topic, 10)
        self.depth_pub = self.create_publisher(Image, output_depth_topic, 10)
        self.features_pub = self.create_publisher(Image, output_features_topic, 10)
        self.camera_sub = self.create_subscription(
            Image, input_topic, self.on_image_callback, 10
        )

        # Load model.
        self.model = DinoV3FromTimm(
            model_name="small_plus",
            pretrained=True,
            inplanes=32,
        )
        checkpoint = torch.load(self.model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device).eval()
        if self.inference_dtype == "bfloat16":
            self.model = self.model.to(torch.bfloat16)


    def preprocess_image(self, cv_image: np.ndarray) -> torch.Tensor:
        """Preprocess the input image for the model.
        """

        # Convert to tensor, normalize, resize, etc.
        original_shape = cv_image.shape[:2]
        
        # Check if divisible by 16.
        if original_shape[0] % 16 != 0 or original_shape[1] % 16 != 0:
            new_height = (original_shape[0] // 16) * 16
            new_width = (original_shape[1] // 16) * 16
            cv_image = cv2.resize(cv_image, (new_width, new_height))
            self.get_logger().info(f"Resized image to {new_width}x{new_height} for model compatibility.")

        # Convert to tensor.
        tensor = torch.from_numpy(cv_image).permute(2, 0, 1).float()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor / 255.0 - mean) / std
        tensor = tensor.unsqueeze(0)  # Add batch dimension

        # Send to device.
        tensor = tensor.to(self.device)
        if self.inference_dtype == "bfloat16":
            tensor = tensor.to(torch.bfloat16)

        return tensor


    def on_image_callback(self, msg: Image) -> None:
        """Callback function for image subscriber.
        """
        # Convert ROS Image message to OpenCV image.
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # Preprocess image.
        input_tensor = self.preprocess_image(cv_image)
        self.get_logger().info(f"Preprocessed image shape: {input_tensor.shape}")

        # Perform inference.
        with torch.inference_mode():
            results = self.model(input_tensor)
        if self.inference_dtype == "bfloat16":
            results = {k: v.float() for k, v in results.items()}

        # Post-process and publish results.
        stamp = self.get_clock().now().to_msg()

        if self.enable_depth:
            depth_res = results["depth"].squeeze().cpu().numpy()
            depth_msg = self.bridge.cv2_to_imgmsg(
                depth_res.astype(np.float32), encoding="32FC1"
            )
            depth_msg.header.stamp = stamp
            self.depth_pub.publish(depth_msg)

        if self.enable_segmentation:
            segmentation_res = torch.softmax(results["seg"], dim=1)
            segmentation_res = torch.argmax(segmentation_res, dim=1, keepdim=True)
            segmentation_res = labels_to_colors(segmentation_res[0].cpu().squeeze().numpy())
            segmentation_msg = self.bridge.cv2_to_imgmsg(
                segmentation_res.astype(np.uint8), encoding="rgb8"
            )
            segmentation_msg.header.stamp = stamp
            self.segmentation_pub.publish(segmentation_msg)

        if self.enable_features:
            feats_res = results["feats"]
            feats_res = extract_pca_features(feats_res, n_components=3)
            feats_res = feats_res.squeeze().permute(1, 2, 0).cpu().numpy() * 255
            feats_res = feats_res.astype(np.uint8)
            features_msg = self.bridge.cv2_to_imgmsg(
                feats_res.astype(np.uint8), encoding="rgb8"
            )
            features_msg.header.stamp = stamp
            self.features_pub.publish(features_msg)


def main(args=None):
    rclpy.init(args=args)
    inference_node = InferenceNode(
        model_path="/ros2_ws/src/model_weights.pth",
        device="cuda"
    )
    rclpy.spin(inference_node)
    inference_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()