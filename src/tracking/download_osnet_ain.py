"""Explicitly install checksum-pinned, author-published MSMT17 OSNet-AIN weights."""

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "data/models/osnet_ain_x1_0_msmt17.pth"
MODEL_REVISION = "a5c5cc037c24235cda3b21085b93ad77c9616224"
MODEL_FILENAME = "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"
MODEL_URL = f"https://huggingface.co/kaiyangzhou/osnet/resolve/{MODEL_REVISION}/{MODEL_FILENAME}"
MODEL_SHA256 = "8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_weights(destination: Path = DEFAULT_WEIGHTS) -> Path:
    destination = destination.resolve()
    if destination.is_file():
        if sha256_file(destination) != MODEL_SHA256:
            raise ValueError(f"Existing file has unexpected SHA-256: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".download", delete=False) as target:
            temporary = Path(target.name)
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    target.write(chunk)
        if sha256_file(temporary) != MODEL_SHA256:
            raise ValueError("Downloaded OSNet-AIN weights failed the pinned SHA-256 check")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    print(f"OSNet-AIN weights: {download_weights(args.output)}")


if __name__ == "__main__":
    main()
