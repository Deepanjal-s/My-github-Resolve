"""Download the third-party LongMemEval-S file at the pinned revision and check its SHA-256.

The dataset is not redistributed in this bundle; run this once before verify_artifact.py.
"""
import hashlib
from pathlib import Path
import urllib.request

REPO = "xiaowu0162/longmemeval-cleaned"
REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
NAME = "longmemeval_s_cleaned.json"
SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
TARGET = Path(__file__).resolve().parent / "kaggle" / "longmemeval-full" / "data" / NAME


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if not (TARGET.is_file() and sha256(TARGET) == SHA256):
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{NAME}"
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, TARGET)
    got = sha256(TARGET)
    if got != SHA256:
        raise SystemExit(f"SHA-256 mismatch for {TARGET}: {got}")
    print(f"OK {TARGET} ({SHA256[:12]}...)")


if __name__ == "__main__":
    main()
