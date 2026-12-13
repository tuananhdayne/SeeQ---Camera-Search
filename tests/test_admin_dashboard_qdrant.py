from types import SimpleNamespace

from src.api.routes import _qdrant_dashboard_info


class _Client:
    def __init__(self, collections=None, error=None):
        self.collections = collections or []
        self.error = error

    def get_collections(self):
        if self.error:
            raise self.error
        return SimpleNamespace(collections=[SimpleNamespace(name=name) for name in self.collections])

    def get_collection(self, name):
        return SimpleNamespace(points_count=0)


def _settings():
    return SimpleNamespace(qdrant_collection="person_tracks", embedding_model="embedding-model")


def test_qdrant_dashboard_reports_reachable_empty_instance():
    info = _qdrant_dashboard_info(_settings(), SimpleNamespace(client=_Client()))

    assert info["status"] == "connected"
    assert info["collection_status"] == "not_initialized"
    assert info["points_count"] == 0


def test_qdrant_dashboard_reports_unavailable_instance():
    info = _qdrant_dashboard_info(
        _settings(), SimpleNamespace(client=_Client(error=ConnectionError("offline")))
    )

    assert info["status"] == "offline"
    assert info["collection_status"] == "unavailable"
    assert "offline" in info["error"]
