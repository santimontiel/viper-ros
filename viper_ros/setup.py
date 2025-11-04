from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'viper_ros'

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(
        include=[f"{package_name}", f"{package_name}.*"], exclude=["test"]
    ),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),

    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="robesafe",
    maintainer_email="robesafe@todo.todo",
    description="TODO: Package description",
    license="TODO: License declaration",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "inference_node = viper_ros.inference_node:main",
            "proxy_node = viper_ros.proxy_node:main",
        ],
    },
)
