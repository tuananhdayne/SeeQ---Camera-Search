"""Export current OSNet-AIN weights to dynamic-batch FP32 IR, without training."""

import argparse
import json
from pathlib import Path

if __package__:
    from .download_osnet_ain import DEFAULT_WEIGHTS, sha256_file
else:
    from download_osnet_ain import DEFAULT_WEIGHTS, sha256_file

DEFAULT_OPENVINO_MODEL = DEFAULT_WEIGHTS.parent / "osnet_ain_openvino" / "osnet_ain_x1_0.xml"


def export_model(weights=DEFAULT_WEIGHTS, destination=DEFAULT_OPENVINO_MODEL):
    import openvino as ov
    import torch

    if __package__:
        from .osnet_reid import OSNetAINEncoder
    else:
        from osnet_reid import OSNetAINEncoder

    weights, destination = Path(weights), Path(destination)
    source_hash = sha256_file(weights)
    metadata_path = destination.with_suffix(".json")
    if destination.is_file() and destination.with_suffix(".bin").is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("source_sha256") == source_hash and metadata.get("precision") == "FP32":
            if all(sha256_file(destination.with_suffix(f".{key}")) == metadata["files"][key] for key in ("xml", "bin")):
                return destination
    torch.set_num_threads(2)
    encoder = OSNetAINEncoder(weights, device="cpu")
    try:
        model = ov.convert_model(encoder.model, example_input=torch.zeros(1, 3, 256, 128))
        model.reshape({model.input(0): ov.PartialShape([-1, 3, 256, 128])})
        destination.parent.mkdir(parents=True, exist_ok=True)
        ov.save_model(model, destination, compress_to_fp16=False)
        metadata_path.write_text(json.dumps({
            "source_sha256": source_hash, "precision": "FP32", "preprocessing": "RGB_ImageNet_256x128",
            "files": {key: sha256_file(destination.with_suffix(f".{key}")) for key in ("xml", "bin")},
        }, indent=2), encoding="utf-8")
    finally:
        encoder.close()
    return destination


if __name__ == "__main__":
    from src.config import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=settings.tracking_reid_model)
    parser.add_argument("--output", type=Path, default=settings.tracking_reid_openvino_model)
    args = parser.parse_args()
    print(f"OSNet FP32 OpenVINO: {export_model(args.weights, args.output)}")
