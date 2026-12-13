"""Validate and publish a prepared normalized search dataset."""

import argparse
from pathlib import Path

from src.services.search.json_repository import DatasetPaths, load_snapshot, publish_snapshot


def build_index(paths: DatasetPaths, output_dir: Path, data_root: Path = Path("data")):
    snapshot = load_snapshot(paths, Path(data_root))
    publish_snapshot(snapshot, Path(output_dir))
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Build search index snapshot from prepared demo manifest")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--prepare-semantic-model", action="store_true", help="explicitly download the pinned local model")
    parser.add_argument("--ingest-semantic-embeddings", action="store_true", help="explicitly build the description embedding cache")
    args = parser.parse_args()
    manifest = args.manifest
    paths = DatasetPaths(manifest.parent / "videos.jsonl", manifest.parent / "records.jsonl", manifest)
    snapshot = build_index(paths, args.output, args.data_root)
    print(f"Published snapshot {snapshot.snapshot_id} ({len(snapshot.records)} mock tracks)")
    if args.prepare_semantic_model:
        from src.services.search.encoder import prepare_model

        print(f"Prepared model at {prepare_model(args.data_root / 'index' / 'search_ui' / 'models')}")
    if args.ingest_semantic_embeddings:
        from src.services.search.embedding_cache import update_cache
        from src.services.search.encoder import MODEL_CONFIG, LocalSentenceEncoder

        models = args.data_root / "index" / "search_ui" / "models"
        cache = args.data_root / "index" / "search_ui" / "embeddings"
        report = update_cache(
            snapshot,
            LocalSentenceEncoder(models, MODEL_CONFIG, local_only=True),
            MODEL_CONFIG,
            cache,
            data_root=args.data_root,
        )
        print(f"Embedding cache: encoded={report.encoded} reused={report.reused} removed={report.removed}")


if __name__ == "__main__":
    main()
