"""The DORAI_* environment variables -> node parameters.

An unset or empty variable means the default. deployment/.env.example documents each one.
"""
import os

NODES = ("voice", "stt", "intent", "doa")


def env(name, default, cast=str):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError as e:
        raise ValueError(f"{name}={raw!r}: {e}") from None


def boolean(raw):
    low = raw.lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    raise ValueError("expected true or false")


def choice(*allowed):
    def cast(raw):
        if raw not in allowed:
            raise ValueError("expected " + " | ".join(allowed))
        return raw
    return cast


def nodes(raw):
    names = [n.strip() for n in raw.split(",") if n.strip()]
    unknown = [n for n in names if n not in NODES]
    if unknown or not names:
        raise ValueError("expected a comma-separated list of " + ", ".join(NODES))
    return names


def read():
    """-> (nodes to start, {node: parameters})."""
    selected = env("DORAI_NODES", ["voice", "stt", "intent"], nodes)
    audio = env("DORAI_AUDIO_SOURCE", "mic", choice("mic", "topic"))
    doa_source = env("DORAI_DOA_SOURCE", "mic", choice("mic", "topic"))
    params = {
        "voice": {
            "source": audio,
            "mic_name_filter": env("DORAI_MIC_NAME_FILTER", ""),
            "publish_interval": env("DORAI_PUBLISH_INTERVAL", 1.0, float),
            "denoise_level": env("DORAI_DENOISE_LEVEL", 0.75, float),
            "input_latency": env("DORAI_INPUT_LATENCY", 0.25, float),
            "publish_raw": env("DORAI_PUBLISH_RAW", False, boolean),
        },
        "stt": {
            "engine": env("DORAI_STT_ENGINE", "whisper", choice("whisper", "nemotron")),
            # A missing model stops the container instead of changing the recogniser.
            "engine_fallback": False,
            "num_threads": env("DORAI_STT_NUM_THREADS", 2, int),
        },
        "intent": {
            # llm, not auto: auto drops to the rule parser when the model is missing.
            "engine": env("DORAI_INTENT_ENGINE", "llm", choice("llm", "auto", "rules")),
            "auto_download": False,          # models are mounted read-only
            "require_wake": env("DORAI_REQUIRE_WAKE", True, boolean),
            "num_threads": env("DORAI_INTENT_NUM_THREADS", 2, int),
            "locations_file": env("DORAI_LOCATIONS_FILE", ""),
        },
        "doa": {
            "source": doa_source,
            "device": env("DORAI_DOA_DEVICE", -1, int),
            "input_topic": env("DORAI_DOA_INPUT_TOPIC", "/dorai_raw_audio"),
        },
    }
    return selected, params
