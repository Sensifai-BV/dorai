"""The DORAI endpoints in the FORTIS graph, checked against interfaces.yaml.

The nodes keep their short /dorai_* names (tests and simulation use those). In the
integrated system solution.launch.py remaps them to /fortis/dorai/*. Names, types and
QoS of the public endpoints are the ones registered in shared_interfaces; check()
raises when the nodes and the contract disagree, so a drift stops the container at
startup instead of showing up as a topic on which nothing arrives.
"""
import os

import yaml

SUPPORTED_SCHEMA_VERSION = 1
NAMESPACE = "/fortis/dorai"

# node topic -> (registered endpoint, type, publisher depth in the node)
PUBLIC = {
    "/dorai_clean_audio": ("clean_audio", "std_msgs/msg/Float32MultiArray", 10),
    "/dorai_partial_transcript": ("partial_transcript", "std_msgs/msg/String", 10),
    "/dorai_transcript": ("transcript", "std_msgs/msg/String", 10),
    "/dorai_stt/status": ("stt_status", "std_msgs/msg/String", 10),
    "/dorai_plan": ("plan", "std_msgs/msg/String", 10),
    "/dorai_say": ("say", "std_msgs/msg/String", 10),
    "/dorai_stop": ("stop", "std_msgs/msg/String", 10),
    "/dorai_intent/status": ("intent_status", "std_msgs/msg/String", 10),
    "/dorai_doa": ("doa", "std_msgs/msg/Float32", 10),
    "/dorai_doa/state": ("doa_state", "std_msgs/msg/Float32MultiArray", 10),
}
PUBLIC = {k: (f"{NAMESPACE}/{name}", t, d) for k, (name, t, d) in PUBLIC.items()}

# Debug topics: not registered and free to change, but kept inside our namespace.
DEBUG = {
    "/dorai_raw_audio": f"{NAMESPACE}/debug/raw_audio",
    "/dorai_raw_audio/sync": f"{NAMESPACE}/debug/raw_audio/sync",
    "/dorai_stt/metrics": f"{NAMESPACE}/debug/stt_metrics",
    "/dorai_intent/decision": f"{NAMESPACE}/debug/intent_decision",
    "/dorai_doa/human": f"{NAMESPACE}/debug/doa_human",
    "/voice_mod/diagnostics": f"{NAMESPACE}/debug/voice_diagnostics",
    "/doa_mod/diagnostics": f"{NAMESPACE}/debug/doa_diagnostics",
}


def interfaces_file():
    """$DORAI_INTERFACES_FILE, else the file installed with shared_interfaces."""
    path = os.environ.get("DORAI_INTERFACES_FILE", "").strip()
    if path:
        return path
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("shared_interfaces"), "interfaces.yaml")


def load(path):
    with open(path, encoding="utf-8") as f:
        contract = yaml.safe_load(f)
    version = contract.get("schema_version")
    if version != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {version}, expected {SUPPORTED_SCHEMA_VERSION}")
    return contract


def check(contract):
    """Raise ValueError listing every public endpoint the contract does not match."""
    topics = contract.get("topics") or {}
    problems = []
    for name, ros_type, depth in PUBLIC.values():
        spec = topics.get(name)
        if spec is None:
            problems.append(f"{name}: not registered")
            continue
        registered = str(spec.get("type", ""))
        registered = registered[:-len(".msg")] if registered.endswith(".msg") else registered
        if registered != ros_type:
            problems.append(f"{name}: registered as {registered}, the node uses {ros_type}")
        qos = {"reliability": "reliable", "durability": "volatile", "depth": depth}
        if spec.get("qos") != qos:
            problems.append(f"{name}: registered QoS {spec.get('qos')}, the node uses {qos}")
    if problems:
        raise ValueError("DORAI does not match interfaces.yaml:\n  " + "\n  ".join(problems))


def remappings():
    return [(k, v[0]) for k, v in PUBLIC.items()] + list(DEBUG.items())
