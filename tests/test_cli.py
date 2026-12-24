import numpy as np

from mlp import evaluate, train


def fake_split(split, data_dir):
    rng = np.random.default_rng(0)
    return rng.random((5200, 784), dtype=np.float32), rng.integers(0, 10, 5200)


def test_train_then_evaluate(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "load_split", fake_split)
    monkeypatch.setattr(evaluate, "load_split", fake_split)
    model = tmp_path / "model.npz"
    train.main(["--layers", "784", "8", "10", "--epochs", "2", "--out", str(model)])
    evaluate.main(["--model", str(model), "--docs-dir", str(tmp_path)])
    assert "test accuracy" in capsys.readouterr().out
    assert (tmp_path / "confusion_matrix.png").stat().st_size > 0
    assert (tmp_path / "training_curve.png").stat().st_size > 0


def test_confusion_matrix_counts_repeated_pairs():
    matrix = evaluate.confusion_matrix(np.array([0, 0, 1]), np.array([1, 1, 1]), 2)
    np.testing.assert_array_equal(matrix, [[0, 2], [0, 1]])


def test_validation_split_is_disjoint():
    x = np.arange(100)
    train_x, _, val_x, _ = train.split_validation(x, x, size=10)
    assert len(val_x) == 10
    np.testing.assert_array_equal(np.sort(np.concatenate([train_x, val_x])), x)
