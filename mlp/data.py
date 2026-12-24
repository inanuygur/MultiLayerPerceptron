"""Download, verify and parse MNIST."""

from __future__ import annotations

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path("data")
MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)
SHA256 = {
    "train-images-idx3-ubyte.gz": (
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"
    ),
    "train-labels-idx1-ubyte.gz": (
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"
    ),
    "t10k-images-idx3-ubyte.gz": (
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"
    ),
    "t10k-labels-idx1-ubyte.gz": (
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"
    ),
}
SPLIT_PREFIX = {"train": "train", "test": "t10k"}


def sha256_of(path: Path) -> str:
    """Hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str, data_dir: Path = DATA_DIR) -> Path:
    """Return the verified local copy of a file, downloading it if needed."""
    target = data_dir / name
    if target.exists() and sha256_of(target) == SHA256[name]:
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    partial = data_dir / (name + ".part")
    errors = []
    for mirror in MIRRORS:
        try:
            with urllib.request.urlopen(mirror + name, timeout=30) as response:
                partial.write_bytes(response.read())
        except OSError as error:
            errors.append(f"{mirror}: {error}")
            continue
        if sha256_of(partial) == SHA256[name]:
            partial.replace(target)
            return target
        errors.append(f"{mirror}: checksum mismatch")
        partial.unlink()
    raise RuntimeError(f"could not download {name}: " + "; ".join(errors))


def parse_idx(path: Path) -> np.ndarray:
    """Read a gzipped IDX file of unsigned bytes."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 4 or raw[:3] != b"\x00\x00\x08":
        raise ValueError(f"{path} is not an unsigned-byte IDX file")
    header = 4 + 4 * raw[3]
    if len(raw) < header:
        raise ValueError(f"{path} has a truncated header")
    shape = tuple(int.from_bytes(raw[i : i + 4], "big") for i in range(4, header, 4))
    values = np.frombuffer(raw, dtype=np.uint8, offset=header)
    if values.size != int(np.prod(shape)):
        raise ValueError(f"{path} holds {values.size} values, header says {shape}")
    return values.reshape(shape)


def load_split(split: str, data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Images as float32 rows in [0, 1] and integer labels for "train" or "test"."""
    prefix = SPLIT_PREFIX[split]
    images = parse_idx(fetch(f"{prefix}-images-idx3-ubyte.gz", data_dir))
    labels = parse_idx(fetch(f"{prefix}-labels-idx1-ubyte.gz", data_dir))
    if len(images) != len(labels):
        raise ValueError("image and label counts differ")
    return images.reshape(len(images), -1).astype(np.float32) / 255.0, labels.astype(np.int64)
