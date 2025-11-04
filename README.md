# viper-ros

**Deploying Fine-Tuned DINOv3 Backbones for Robot Perception in ROS2**

This repository offers a modular ROS2 package for deploying fine-tuned DINOv3 backbones (from [viper-core](https://github.com/santimontiel/viper-core)) in robot perception pipelines.  
It currently supports **semantic segmentation** and **depth estimation** tasks, leveraging a shared DINOv3 encoder for efficient multi-task adaptation.

## 🚀 Overview

**Key Features:**

- 🧩 **ROS2 Nodes for Semantic Segmentation and Depth Estimation:** Accurate pixel-wise semantic and metric scene parsing for robust robot navigation.
- 🐳 **Dockerized Environment:** Streamlined setup with GPU support for rapid prototyping and deployment.
- 🚀 **Launch Files for Fast Deployment:** Predefined ROS2 launch files enable quick startup and configuration of perception nodes for different tasks.
- 🧮 **Flexible Inference Precision:** Supports both bfloat16 and float32 inference for optimized performance on compatible hardware.

## 🧠 Architecture

```
          ┌──────────────────────┐
          │ DINOv3 ViT + Adapter │  ← fine-tune pretrained backbone
          └──────────┬───────────┘
                     │
       ┌─────────────┴─────────────┐
       │                           │
┌──────▼──────┐           ┌────────▼────────┐
│   Seg Dec.  │           │   Depth Dec.    │
└─────────────┘           └─────────────────┘
       │                           │
┌──────▼──────┐           ┌────────▼────────┐
│   Seg Head  │           │   Depth Head    │
└─────────────┘           └─────────────────┘

```

## ⚙️ Installation

We provide a Dockerfile and Makefile for easy setup. Please ensure you have Docker and nvidia-docker pre-installed. Current setup is tested with CUDA 12.4 and Ubuntu 22.04.

We only target ROS2 Humble Hawksbill for now. It will be installed inside the Docker container.

```bash
git clone https://github.com/santimontiel/viper-ros.git
cd viper-ros

# Setup the Docker environment.
make build

# Launch a container and start playing!
make run

```

## 🧩 Usage
Inside the Docker container, uv manages Python environments and dependencies from the `viper-ros` repo. We hacked the `PYTHONPATH` to make ROS2 nodes and uv work together (this can be done better, for sure..., PRs are welcome).

0. Compile the ROS2 workspace:
```bash
cd /ros2_ws
colcon build
set_ros # alias for . install/setup.bash
```

1. To run the inference node:
```bash
ros2 run viper_ros inference_node
```

1. Or alternatively, use a launch file:
```bash
ros2 launch viper_ros inference_launch.py
```

2. You can run a proxy node that downloads an image and serves it to the inference node with a timer, so you can test the
repository:
```bash
ros2 run viper_ros proxy_node
```
Tested on an NVIDIA RTX 4090, the inference node runs at ~20 FPS for both tasks at 512 x 1024 resolution using float32 precision, that can be boosted to ~35 FPS using bfloat16 precision.

## 🫂 Acknowledgements

This work is supported by project PID2024-161576OB-I00, funded by MCIN/AEI/10.13039/501100011033 and co-funded by the European Regional Development Fund (ERDF, “A way of making Europe”).