"""ros2 launch dorai_bringup solution.launch.py

The whole DORAI solution in one container, configured by the DORAI_* environment
variables (deployment/.env.example). When any node exits, the launch stops with a
non-zero code, so Docker restarts the solution as a whole.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node

from dorai_bringup import contract, settings

EXECUTABLES = {
    "voice": ("voice_mod", "voice", None),
    "stt": ("stt_mod", "stt", "stt.yaml"),
    "intent": ("intent_mod", "intent", "intent.yaml"),
    "doa": ("doa_mod", "doa", None),
}


def _stop_on_exit(event, context):
    if not context.is_shutdown:
        raise RuntimeError(f"{event.process_name} exited with code {event.returncode}; stopping DORAI")


def generate_launch_description():
    contract.check(contract.load(contract.interfaces_file()))
    selected, params = settings.read()
    nodes = []
    for key in selected:
        package, executable, config = EXECUTABLES[key]
        files = [os.path.join(get_package_share_directory(package), "config", config)] if config else []
        nodes.append(Node(
            package=package, executable=executable, name=package, output="screen",
            parameters=files + [params[key]], remappings=contract.remappings()))
    return LaunchDescription([RegisterEventHandler(OnProcessExit(on_exit=_stop_on_exit))] + nodes)
