"""python3 -m pytest ros2/dorai_bringup/test  (needs only pyyaml; no ROS)"""
import copy
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROS2 = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))

from dorai_bringup import contract, settings  # noqa: E402

INTERFACES = os.path.join(ROS2, "..", "shared_interfaces", "shared_interfaces", "interfaces.yaml")


@pytest.fixture
def registered():
    if not os.path.isfile(INTERFACES):
        pytest.skip("shared_interfaces checkout not next to ros2/")
    return contract.load(INTERFACES)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("DORAI_"):
            monkeypatch.delenv(k)


def test_contract_matches(registered):
    contract.check(registered)


def test_every_registered_dorai_topic_is_ours(registered):
    ours = {v[0] for v in contract.PUBLIC.values()}
    assert {t for t in registered["topics"] if t.startswith("/fortis/dorai/")} == ours


@pytest.mark.parametrize("change", [
    lambda t: t.pop("/fortis/dorai/plan"),
    lambda t: t["/fortis/dorai/plan"].update(type="std_msgs/msg/Int32.msg"),
    lambda t: t["/fortis/dorai/plan"]["qos"].update(reliability="best_effort"),
])
def test_drift_is_an_error(registered, change):
    bad = copy.deepcopy(registered)
    change(bad["topics"])
    with pytest.raises(ValueError, match="/fortis/dorai/plan"):
        contract.check(bad)


def test_every_topic_of_the_nodes_is_remapped():
    """A topic added to a node must be given a /fortis/dorai name here."""
    found = set()
    for rel in ("voice_mod/voice.py", "stt_mod/stt_mod/node.py", "intent_mod/intent_mod/node.py", "doa_mod/doa.py"):
        with open(os.path.join(ROS2, rel), encoding="utf-8") as f:
            found |= set(re.findall(r'"(/(?:dorai_|voice_mod/|doa_mod/)[a-z_/]+)"', f.read()))
    found = {t for t in found if not t.startswith("/dorai_sim/")}
    assert found and found <= {k for k, _ in contract.remappings()}


def test_defaults_and_overrides(monkeypatch):
    nodes, p = settings.read()
    assert nodes == ["voice", "stt", "intent"]
    assert p["intent"]["engine"] == "llm" and p["stt"]["engine_fallback"] is False
    monkeypatch.setenv("DORAI_NODES", "voice, doa")
    monkeypatch.setenv("DORAI_REQUIRE_WAKE", "false")
    monkeypatch.setenv("DORAI_DENOISE_LEVEL", "")
    nodes, p = settings.read()
    assert nodes == ["voice", "doa"]
    assert p["intent"]["require_wake"] is False and p["voice"]["denoise_level"] == 0.75


@pytest.mark.parametrize("name,value", [
    ("DORAI_NODES", "voice,tts"), ("DORAI_REQUIRE_WAKE", "maybe"),
    ("DORAI_STT_ENGINE", "gpt"), ("DORAI_STT_NUM_THREADS", "two")])
def test_bad_value_names_the_variable(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        settings.read()
