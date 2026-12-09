"""Download the original ULB/Worldline credit-card fraud dataset, verifying SHA-256."""
from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ARCHIVE_URL = "https://codeload.github.com/imsanjoykb/Credit-Card-Fraud-Detection/zip/refs/heads/master"
INNER_ZIP = "Credit-Card-Fraud-Detection-master/Data/compressed_creditcard.csv.zip"
SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
TARGET = Path(__file__).resolve().parent.parent / "data" / "creditcard.csv"


def main() -> None:
    if TARGET.exists():
        print(f"{TARGET} already exists")
        return
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading dataset (~70 MB archive)...")
    with tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=120) as response:
            while chunk := response.read(1 << 20):
                tmp.write(chunk)
        tmp.flush()
        with zipfile.ZipFile(tmp.name) as outer:
            with zipfile.ZipFile(io.BytesIO(outer.read(INNER_ZIP))) as inner:
                data = inner.read("creditcard.csv")
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        sys.exit(f"Checksum mismatch ({digest}); expected {SHA256}. Obtain original dataset from Kaggle instead.")
    TARGET.write_bytes(data)
    print(f"Saved {TARGET} ({len(data) / 1e6:.0f} MB); checksum verified.")


if __name__ == "__main__":
    main()
