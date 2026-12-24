import gzip
import hashlib

import numpy as np
import pytest

from mlp import data


def write_idx(path, array):
    header = bytes([0, 0, 8, array.ndim])
    header += b"".join(n.to_bytes(4, "big") for n in array.shape)
    with gzip.open(path, "wb") as f:
        f.write(header + array.tobytes())


def test_parse_idx_reads_a_synthetic_file(tmp_path):
    images = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    path = tmp_path / "images.gz"
    write_idx(path, images)
    np.testing.assert_array_equal(data.parse_idx(path), images)


@pytest.mark.parametrize(
    "payload",
    [b"\x00\x00\x0d\x01\x00\x00\x00\x00", b"\x00\x00\x08\x01\x00\x00\x00\x05ab", b"\x00\x00"],
)
def test_parse_idx_rejects_bad_files(tmp_path, payload):
    path = tmp_path / "bad.gz"
    with gzip.open(path, "wb") as f:
        f.write(payload)
    with pytest.raises(ValueError):
        data.parse_idx(path)


def test_load_split_scales_and_flattens(tmp_path, monkeypatch):
    write_idx(tmp_path / "t10k-images-idx3-ubyte.gz", np.full((3, 2, 2), 255, np.uint8))
    write_idx(tmp_path / "t10k-labels-idx1-ubyte.gz", np.array([1, 2, 3], np.uint8))
    for path in tmp_path.iterdir():
        monkeypatch.setitem(data.SHA256, path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    images, labels = data.load_split("test", tmp_path)
    np.testing.assert_array_equal(images, np.ones((3, 4), np.float32))
    np.testing.assert_array_equal(labels, [1, 2, 3])


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


def test_fetch_falls_back_and_verifies(tmp_path, monkeypatch):
    good = b"payload"
    monkeypatch.setitem(data.SHA256, "x.gz", hashlib.sha256(good).hexdigest())
    bodies = iter([b"corrupted", good])
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: FakeResponse(next(bodies)))
    assert data.fetch("x.gz", tmp_path).read_bytes() == good


def test_fetch_fails_when_no_mirror_matches(tmp_path, monkeypatch):
    monkeypatch.setitem(data.SHA256, "x.gz", "0" * 64)
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: FakeResponse(b"bad"))
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        data.fetch("x.gz", tmp_path)
    assert not list(tmp_path.iterdir())
