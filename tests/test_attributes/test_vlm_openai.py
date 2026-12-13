"""Verify provider request contracts without sending images to external services."""

import io
import json

import pytest

from src.attributes.vlm_demo import chat_completion_options, read_config
from src.config import Settings
from src.services.search import auto_ingest_service as ingestion


@pytest.mark.parametrize("model,api_type,effort", [
    ("gpt-6-luna", "openai", "none"),
    ("qwen/qwen3-vl-4b", "openai", ""),
    ("qwen/qwen3-vl-4b", "predict", "none"),
])
@pytest.mark.parametrize("vlm_key,expected_key", [("", "chatbot-key"), ("vlm-key", "vlm-key")])
def test_ingestion_provider_request(monkeypatch, model, api_type, effort, vlm_key, expected_key):
    settings = Settings(
        _env_file=None, vlm_endpoint_url="https://vlm.example.test/" + (
            "predict" if api_type == "predict" else "v1/chat/completions"
        ), vlm_model=model, vlm_api_type=api_type, vlm_reasoning_effort=effort,
        vlm_api_key=vlm_key, openai_api_key="chatbot-key", vlm_timeout_seconds=300,
    )
    monkeypatch.setattr(ingestion, "get_settings", lambda: settings)
    monkeypatch.setattr(ingestion, "create_composite_image", lambda *args, **kwargs: "image-bytes")
    raw = {"hat": "no", "upper_color": "blue", "lower_color": "black",
           "handbag": "no", "backpack": "no", "description": "Person in blue."}

    def urlopen(request, timeout):
        payload = json.loads(request.data)
        assert request.full_url == settings.vlm_endpoint_url
        assert request.get_header("Authorization") == f"Bearer {expected_key}"
        assert timeout == 300
        if api_type == "predict":
            assert "reasoning_effort" not in payload
            assert "model" not in payload
            body = {"response": json.dumps(raw)}
        else:
            assert payload["model"] == model
            assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
            if model == "gpt-6-luna":
                assert payload["reasoning_effort"] == "none"
                assert payload["max_completion_tokens"] == 512
                assert "max_tokens" not in payload
                assert "temperature" not in payload
            else:
                assert payload["max_tokens"] == 512
                assert "reasoning_effort" not in payload
            body = {"choices": [{"message": {"content": json.dumps(raw)}}]}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(ingestion.urllib.request, "urlopen", urlopen)
    observations, description = ingestion._call_vlm([], ["sample_001"])
    assert observations["attributes"]["upper_clothing"]["colors"] == ["blue"]
    assert description == "Person in blue."


def test_script_config_reads_dotenv_and_reuses_chatbot_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("VLM_ENDPOINT_URL", "VLM_MODEL", "VLM_API_TYPE", "VLM_API_KEY",
                "VLM_REASONING_EFFORT", "VLM_TIMEOUT_SECONDS", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=chatbot-key\nVLM_API_KEY=\nVLM_MODEL=gpt-6-luna\n"
        "VLM_ENDPOINT_URL=https://api.openai.com/v1/chat/completions\n"
        "VLM_REASONING_EFFORT=none\nVLM_TIMEOUT_SECONDS=300\n", encoding="utf-8",
    )
    config_path = tmp_path / "vlm.json"
    config_path.write_text('{"api_key": "old-key", "model": "qwen/qwen3-vl-4b"}')
    config = read_config(config_path)
    assert config["api_key"] == "chatbot-key"
    assert config["reasoning_effort"] == "none"
    assert config["timeout_seconds"] == 300
    monkeypatch.setenv("VLM_MODEL", "qwen/qwen3-vl-4b")
    assert read_config(config_path)["model"] == "qwen/qwen3-vl-4b"


def test_namespaced_gpt6_proxy_alias_uses_reasoning_parameters():
    assert chat_completion_options("cx/gpt-6-luna", "none") == {
        "max_completion_tokens": 512,
        "reasoning_effort": "none",
    }


def test_ingestion_maps_luna_to_gateway_alias(monkeypatch):
    settings = Settings(
        _env_file=None,
        vlm_endpoint_url="http://localhost:20128/v1/chat/completions",
        vlm_model="gpt-6-luna",
        vlm_api_type="openai",
    )
    monkeypatch.setattr(ingestion, "get_settings", lambda: settings)
    assert ingestion._get_vlm_config() == (
        "http://localhost:20128/v1/chat/completions",
        "cx/gpt-6-luna",
        "openai",
    )
