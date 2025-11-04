FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS base
ENV FORCE_CUDA="1"

# Obtain the UID and GID of the current user to create a user with the same ID, this is to avoid permission issues when mounting local volumes.
ARG USER
ARG UID
ARG GID

# Timezone. Avoid user interaction.
ENV TZ=Europe/Madrid
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Add user.
RUN groupadd -g $GID $USER \
    && useradd --uid $UID --gid $GID -m $USER \
    # [Optional] Add sudo support. Omit if you don't need to install software after connecting.
    && apt-get update \
    && apt-get install -y sudo \
    && echo $USER ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USER \
    && chmod 0440 /etc/sudoers.d/$USER

# Install Python and some utilities.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-dev \
    python-is-python3 \
    python3-pip \
    python3-setuptools \
    # Graphics libraries.
    libgl1-mesa-glx \
    mesa-utils \
    libglapi-mesa \
    libqt5gui5 \
    # Utilities.
    curl \
    wget \
    git \
    build-essential \
    ca-certificates \
    cmake \
    jupyter-notebook \
    figlet

# Install UV
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
ENV UV_LINK_MODE=copy

# Copy requirements.txt and install Python packages.
USER $USER
WORKDIR /.cache

# Disable jupyter authentication
USER $USER
RUN jupyter notebook --generate-config
RUN echo "c.NotebookApp.token = ''" >> /home/$USER/.jupyter/jupyter_notebook_config.py
RUN echo "c.NotebookApp.password = ''" >> /home/$USER/.jupyter/jupyter_notebook_config.py

# # Workaround to avoid permission issues when going to uni computers.
# USER root
# RUN echo "$USER ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers \
#     && chmod 0440 /etc/sudoers.d/$USER
# USER $USER

# Change terminal color
ENV TERM=xterm-256color
RUN echo "PS1='\[\e[1;34m\]\u\[\e[1;37m\]@\[\e[1;33m\]\h\[\e[1;37m\]:\[\e[0;37m\]\w\[\e[1;37m\] → \[\e[0m\]'" >> ~/.bashrc
RUN echo "source ~/.bashrc" >> ~/.bash_profile


RUN sudo apt update && sudo apt install locales -y
RUN sudo locale-gen en_US en_US.UTF-8 && sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
ENV LANG=en_US.UTF-8
RUN sudo apt install software-properties-common -y
RUN sudo add-apt-repository universe

RUN ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F 'tag_name' | awk -F\" '{print $4}') \
    && curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"

RUN sudo dpkg -i /tmp/ros2-apt-source.deb
RUN sudo rm /tmp/ros2-apt-source.deb
RUN sudo apt update
RUN sudo apt install ros-humble-desktop python3-colcon-common-extensions ros-humble-cv-bridge -y

RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
RUN echo "alias set_ros='. install/setup.bash'" >> ~/.bashrc

# Create ROS2 workspace
WORKDIR /ros2_ws/src
WORKDIR /ros2_ws
RUN colcon build
RUN . install/setup.bash

ENV PYTHONPATH=$PYTHONPATH:/ros2_ws/src/.venv/lib/python3.10/site-packages

WORKDIR /ros2_ws/src
CMD [ "/bin/bash" ]