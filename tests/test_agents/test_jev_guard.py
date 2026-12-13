from types import SimpleNamespace

from src.agents.guardrails import jev_guard


def test_jev_keeps_external_state_as_current_message(monkeypatch):
    captured = {}

    class Response:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "answers": {
                    "intent_class": {"choice": "person_search", "confidence": 0.9},
                    "is_attack_or_injection": {"bool": False},
                }
            }

    def post(*args, **kwargs):
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr(
        jev_guard,
        "get_settings",
        lambda: SimpleNamespace(
            jev_api_key="test-key",
            jev_endpoint_url="https://example.invalid/jev",
            jev_model="jev-test",
        ),
    )
    monkeypatch.setattr(jev_guard._HTTP_SESSION, "post", post)

    result = jev_guard.evaluate_with_jev(
        "tìm người áo đen",
        conversation_context={"active_domain": "person", "last_search_query": "secret"},
    )

    assert result is not None and result.passed
    assert captured["json"]["state"] == "tìm người áo đen"
    assert "secret" not in captured["json"]["state"]
