from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Generate launch description for ViPER inference node."""
    
    # Declare launch arguments
    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value='/ros2_ws/src/model_weights.pth',
        description='Path to the model weights file'
    )
    
    device_arg = DeclareLaunchArgument(
        'device',
        default_value='cuda',
        description='Device to run inference on (cuda or cpu)'
    )
    
    input_topic_arg = DeclareLaunchArgument(
        'input_topic',
        default_value='/camera/image_raw',
        description='Input image topic'
    )
    
    output_segmentation_topic_arg = DeclareLaunchArgument(
        'output_segmentation_topic',
        default_value='/viper/semantics',
        description='Output segmentation topic'
    )
    
    output_depth_topic_arg = DeclareLaunchArgument(
        'output_depth_topic',
        default_value='/viper/depth',
        description='Output depth topic'
    )
    
    output_features_topic_arg = DeclareLaunchArgument(
        'output_features_topic',
        default_value='/viper/features',
        description='Output features topic'
    )
    
    # Enable/disable individual outputs
    enable_depth_arg = DeclareLaunchArgument(
        'enable_depth',
        default_value='true',
        description='Enable depth estimation output'
    )
    
    enable_segmentation_arg = DeclareLaunchArgument(
        'enable_segmentation',
        default_value='true',
        description='Enable semantic segmentation output'
    )
    
    enable_features_arg = DeclareLaunchArgument(
        'enable_features',
        default_value='true',
        description='Enable PCA features output'
    )

    # Datatype for torch inference.
    inference_dtype_arg = DeclareLaunchArgument(
        'inference_dtype',
        default_value='float32',
        description='Data type for torch inference (float32 or bfloat16)'
    )

    # Create the inference node
    inference_node = Node(
        package='viper_ros',  # Replace with your actual package name
        executable='inference_node',
        name='viper_inference_node',
        output='screen',
        parameters=[{
            'model_path': LaunchConfiguration('model_path'),
            'device': LaunchConfiguration('device'),
            'input_topic': LaunchConfiguration('input_topic'),
            'output_segmentation_topic': LaunchConfiguration('output_segmentation_topic'),
            'output_depth_topic': LaunchConfiguration('output_depth_topic'),
            'output_features_topic': LaunchConfiguration('output_features_topic'),
            'enable_depth': LaunchConfiguration('enable_depth'),
            'enable_segmentation': LaunchConfiguration('enable_segmentation'),
            'enable_features': LaunchConfiguration('enable_features'),
        }]
    )
    
    return LaunchDescription([
        model_path_arg,
        device_arg,
        input_topic_arg,
        output_segmentation_topic_arg,
        output_depth_topic_arg,
        output_features_topic_arg,
        enable_depth_arg,
        enable_segmentation_arg,
        enable_features_arg,
        inference_node,
    ])