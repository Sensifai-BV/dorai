# dorai — ROS 2 mic-array speech pipeline
#
# Runs ROS 2 Humble in-container, the distribution every FORTIS participant uses
# (deployment/README.md), so the host OS is irrelevant. CPU only. The
# same image serves every node (voice_mod, stt_mod, intent_mod, doa_mod, and
# the simulator's virtual microphones): by default it starts the whole solution
# (dorai_bringup solution.launch.py); the development docker-compose.yml picks one
# node per service. Repo layout: ros2/ holds the ROS packages, simulator/acoustic the
# virtual acoustic lab (offline, not in the image), config/ the array, room and scenario files.
FROM ros:humble-ros-base-jammy

ENV DEBIAN_FRONTEND=noninteractive

# --- System libraries -------------------------------------------------------
# libportaudio2      : PortAudio backend for `sounddevice` (mic capture)
# libsamplerate0-dev : libsamplerate for the variable-ratio drift resampler
# python3-pip        : to install the pure-Python runtime deps below
# rmw-cyclonedds-cpp  : the pilot's .env selects RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
RUN apt-get update && apt-get install -y --no-install-recommends \
        libportaudio2 \
        libsamplerate0-dev \
        python3-pip \
        python3-yaml \
        ros-humble-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

# --- Python runtime dependencies --------------------------------------------
# Not covered by rosdep, and pinned so a rebuild gives the same image. numpy and scipy
# come from pip: onnxruntime needs a newer numpy than Ubuntu 22.04 ships. numpy stays
# below 2 because Humble's message extensions are compiled against numpy 1.
# sherpa-onnx runs the STT engines (stt_mod): fine-tuned Whisper (default) and Nemotron;
# jinja2 renders the intent GGUF's chat template. The model files (from
# huggingface.co/sensifai/dorai) are NOT baked in: mount them at $DORAI_MODELS_DIR.
# Ubuntu 22.04's own pip leaks old system packages into source builds (samplerate): replace it.
RUN pip3 install --no-cache-dir pip==25.3
RUN pip3 install --no-cache-dir \
        numpy==1.26.4 \
        scipy==1.15.3 \
        onnxruntime==1.23.2 \
        sounddevice==0.5.6 \
        samplerate==0.2.4 \
        sherpa-onnx==2.0.4 \
        soundfile==0.14.0 \
        jinja2==3.1.6

# dorai_simulator plays scenes that are already rendered (WAV + truth.json),
# which needs only soundfile. Scenes are rendered outside the image by
# simulator/acoustic (pip install -r requirements.txt).

# intent_mod's LLM runtime. Built from source (no aarch64 wheel): several minutes on a Pi.
# 0.3.36 is the first llama.cpp with Qwen3.5 (Gated DeltaNet) support. The intent GGUF
# (2.6 GB) is NOT baked in either.
RUN CMAKE_BUILD_PARALLEL_LEVEL=4 pip3 install --no-cache-dir llama-cpp-python==0.3.36

# --- Build the ROS 2 workspace ----------------------------------------------
WORKDIR /ros2_ws
COPY shared_interfaces src/shared_interfaces
COPY ros2/voice_mod src/voice_mod
COPY ros2/stt_mod   src/stt_mod
COPY ros2/doa_mod   src/doa_mod
COPY ros2/intent_mod src/intent_mod
COPY ros2/dorai_simulator src/dorai_simulator
COPY ros2/dorai_bringup src/dorai_bringup

# Source the ROS base, then colcon-build the packages.
RUN . /opt/ros/humble/setup.sh && \
    colcon build --symlink-install

ENV DORAI_MODELS_DIR=/srv/models

# Entrypoint sources both the ROS base and this workspace overlay before exec.
COPY ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x /ros_entrypoint.sh
ENTRYPOINT ["/ros_entrypoint.sh"]

# `ros2 launch` stops its nodes on SIGINT; SIGTERM, Docker's default, it ignores as PID 1.
STOPSIGNAL SIGINT

# The deployed solution; the development docker-compose.yml overrides it per service.
CMD ["ros2", "launch", "dorai_bringup", "solution.launch.py"]
