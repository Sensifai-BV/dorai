"""Example: read endpoint names, types and QoS from interfaces.yaml.

Copy this file into your own package and adapt it as needed. Usage in a node:

    from shared_interfaces.msg import Template

    interfaces = load_interfaces()
    topic = "/fortis/toolkit/module/TEMPLATE/TOPIC"
    spec = get_endpoint(interfaces, "topics", topic, Template)
    publisher = node.create_publisher(Template, topic, qos_profile(spec["qos"]))

Services work the same way (pass `qos_profile=qos_profile(spec["qos"])` to `create_service` /
`create_client`). For actions, pass `**action_qos_profiles(spec["qos"], server=True)` to
`ActionServer` (or `server=False` for `ActionClient`).
"""

from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

SUPPORTED_SCHEMA_VERSION = 1

_RELIABILITY = {
    "reliable": ReliabilityPolicy.RELIABLE,
    "best_effort": ReliabilityPolicy.BEST_EFFORT,
}
_DURABILITY = {
    "volatile": DurabilityPolicy.VOLATILE,
    "transient_local": DurabilityPolicy.TRANSIENT_LOCAL,
}


def load_interfaces(path: str | Path | None = None) -> dict:
    """Load interfaces.yaml, by default from the installed shared_interfaces package."""
    if path is None:
        path = Path(get_package_share_directory("shared_interfaces")) / "interfaces.yaml"
    with open(path, encoding="utf-8") as f:
        interfaces = yaml.safe_load(f)
    version = interfaces.get("schema_version")
    if version != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {version} in {path}, expected {SUPPORTED_SCHEMA_VERSION}"
        )
    return interfaces


def get_endpoint(interfaces: dict, kind: str, name: str, ros_type: type) -> dict:
    """Return the entry of endpoint *name* in section *kind* ("topics", "services" or
    "actions"), after checking that it is registered with the type *ros_type*."""
    entries = interfaces.get(kind) or {}
    if name not in entries:
        raise ValueError(
            f"'{name}' is not listed under '{kind}' in interfaces.yaml. "
            f"Available: {', '.join(sorted(entries))}"
        )
    spec = entries[name]
    # The ROS name of a generated class, e.g. shared_interfaces/msg/Template.
    package, kind_dir = ros_type.__module__.split(".")[:2]
    expected = f"{package}/{kind_dir}/{ros_type.__name__}"
    registered = spec["type"].rsplit(".", 1)[0]  # strip .msg/.srv/.action
    if registered != expected:
        raise ValueError(
            f"'{name}' has type '{registered}' in interfaces.yaml, but '{expected}' is used"
        )
    return spec


def qos_profile(qos: dict) -> QoSProfile:
    """Build a QoS profile from a topic or service `qos` entry."""
    return QoSProfile(
        depth=qos["depth"],
        reliability=_RELIABILITY[qos["reliability"]],
        durability=_DURABILITY[qos["durability"]],
    )


def action_qos_profiles(qos: dict, server: bool) -> dict:
    """Build the keyword arguments for ActionServer (server=True) or ActionClient."""
    suffix = "pub" if server else "sub"
    return {
        "goal_service_qos_profile": qos_profile(qos["goal_service"]),
        "result_service_qos_profile": qos_profile(qos["result_service"]),
        "cancel_service_qos_profile": qos_profile(qos["cancel_service"]),
        f"feedback_{suffix}_qos_profile": qos_profile(qos["feedback"]),
        f"status_{suffix}_qos_profile": qos_profile(qos["status"]),
    }
