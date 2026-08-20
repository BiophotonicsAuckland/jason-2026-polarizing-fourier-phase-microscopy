FROM ubuntu:22.04 AS builder

# Avoid prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive
COPY ./lib/Arena_SDK_Linux_x64_small.tar.gz /tmp/lib/ArenaSDK_Linux_x64.tar.gz
COPY ./lib/arena_api-2.9.5-py3-none-any.whl /tmp/lib/arena_api-2.9.5-py3-none-any.whl

RUN echo 'root:oplk' | chpasswd
RUN tar -xvzf /tmp/lib/ArenaSDK_Linux_x64.tar.gz -C /opt/

RUN apt-get update && apt-get install -y \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update

RUN apt-get install -y \
    python3-venv \
    g++ \
    make \
    sudo

RUN cd opt/ArenaSDK_Linux_x64/ && sh Arena_SDK_Linux_x64.conf

RUN apt install -y \
    libgl1 \
    libegl1 \
    libglx0 \
    libxkbcommon0 \
    libxkbcommon-x11-0 \
    libxcb-cursor0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-shape0 \
    libxcb-xinerama0 \
    libxcb-xfixes0

RUN python3 -m venv /opt/venv \
    && . /opt/venv/bin/activate \
    && pip install \
    matplotlib \
    pydantic \
    pyyaml \
    pyfftw \
    pyqt6 \
    pyqtgraph \
    opencv-python-headless \
    /tmp/lib/arena_api-2.9.5-py3-none-any.whl

ARG USERNAME=ws
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# RUN apt-get update && apt-get install -y \
#     software-properties-common \
#     && add-apt-repository ppa:deadsnakes/ppa \
#     && apt-get update

# RUN apt-get install -y \
#     sudo

# # Delete user if it exists in container (e.g Ubuntu Noble: ubuntu)
RUN if id -u $USER_UID ; then userdel `id -un $USER_UID` ; fi

# Create the user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    # [Optional] Add sudo support. Omit if you don't need to install software after connecting.
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

# # CMD ["/bin/sh", "-c"]
USER $USERNAME
SHELL ["/bin/bash", "-c"]
