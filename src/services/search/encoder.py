"""Lazy CPU encoder for the pinned local-only multilingual sentence model."""

from pathlib import Path

from src.services.search.embedding_cache import EmbeddingConfig

MODEL_CONFIG = EmbeddingConfig(
    model_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    revision="e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
    dimension=384,
    pooling="mean",
    normalize=True,
    prefix_policy="none",
    max_length=128,
)


def snapshot_path(model_root: Path, config: EmbeddingConfig = MODEL_CONFIG) -> Path:
    name = "models--" + config.model_id.replace("/", "--")
    return Path(model_root) / name / "snapshots" / config.revision


class LocalSentenceEncoder:
    """Import sentence-transformers only when an operator requests semantic work."""

    def __init__(self, model_root: Path, config: EmbeddingConfig = MODEL_CONFIG, *, local_only: bool = True):
        if config != MODEL_CONFIG:
            raise ValueError("the real encoder only supports its pinned model configuration")
        self.config = config
        model_path = snapshot_path(model_root, config)
        if local_only and not (model_path / "modules.json").is_file():
            raise FileNotFoundError("prepared semantic model is unavailable")
        import torch
        from sentence_transformers import SentenceTransformer

        from src.config import get_settings

        torch.set_num_threads(get_settings().embedding_threads)

        kwargs = {
            "device": "cpu",
            "trust_remote_code": False,
            "model_kwargs": {"use_safetensors": True, "local_files_only": local_only},
            "local_files_only": local_only,
            "token": False,
        }
        if local_only:
            self._model = SentenceTransformer(str(model_path), **kwargs)
        else:
            self._model = SentenceTransformer(
                config.model_id,
                revision=config.revision,
                cache_folder=str(model_root),
                device="cpu",
                trust_remote_code=False,
                model_kwargs={"use_safetensors": True},
                token=False,
            )
        get_dimension = getattr(self._model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = self._model.get_sentence_embedding_dimension
        dimension = get_dimension()
        modules = list(self._model._modules.values())
        pooling = [module for module in modules if module.__class__.__name__ == "Pooling"]
        max_length = getattr(modules[0], "max_seq_length", None) if modules else None
        pooling_module = pooling[0] if pooling else None
        pooling_config = pooling_module.get_config_dict() if pooling_module is not None else {}
        mode_mean = pooling_config.get("pooling_mode") == "mean" or bool(
            getattr(pooling_module, "pooling_mode_mean_tokens", False)
        )
        if dimension != config.dimension or max_length != config.max_length or not mode_mean:
            raise ValueError("prepared model configuration does not match the pinned semantic configuration")

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def encode_query(self, text: str) -> list[float]:
        return self._encode([text])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
        )
        return [[float(value) for value in row] for row in vectors]


def prepare_model(model_root: Path, config: EmbeddingConfig = MODEL_CONFIG) -> Path:
    """Download one pinned model revision when explicitly invoked by an operator."""
    from huggingface_hub import snapshot_download

    destination = Path(model_root)
    snapshot_download(
        repo_id=config.model_id,
        revision=config.revision,
        cache_dir=str(destination),
        local_files_only=False,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.py"],
    )
    path = snapshot_path(destination, config)
    if not (path / "modules.json").is_file():
        raise ValueError("model preparation did not produce the expected immutable snapshot")
    return path
