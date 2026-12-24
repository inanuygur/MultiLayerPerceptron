import numpy as np
import pytest

from mlp.network import ACTIVATIONS, MLP, SGD, log_softmax, sigmoid, softmax


def batch(n=6, features=5, classes=3, seed=1):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, features)), rng.integers(0, classes, n)


@pytest.mark.parametrize("activation", sorted(ACTIVATIONS))
def test_gradients_match_finite_differences(activation):
    x, y = batch()
    model = MLP([5, 7, 4, 3], activation, seed=0, dtype=np.float64)
    model.forward(x)
    grads = model.backward(y)
    eps = 1e-6
    for i, (grad_w, grad_b) in enumerate(grads):
        for param, grad in ((model.weights[i], grad_w), (model.biases[i], grad_b)):
            numeric = np.zeros_like(param)
            for index in np.ndindex(param.shape):
                original = param[index]
                param[index] = original + eps
                plus = model.loss(x, y)
                param[index] = original - eps
                minus = model.loss(x, y)
                param[index] = original
                numeric[index] = (plus - minus) / (2 * eps)
            error = np.linalg.norm(grad - numeric) / (
                np.linalg.norm(grad) + np.linalg.norm(numeric)
            )
            assert error < 1e-5


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sigmoid_and_softmax_are_stable_at_extremes(dtype):
    z = np.array([[-1e4, 0.0, 1e4]], dtype=dtype)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        np.testing.assert_allclose(sigmoid(z), [[0.0, 0.5, 1.0]])
        np.testing.assert_allclose(softmax(z), [[0.0, 0.0, 1.0]])
        assert np.isfinite(log_softmax(z)).all()


def test_momentum_matches_hand_computed_steps():
    model = MLP([1, 1], dtype=np.float64)
    model.weights[0][:] = 1.0
    optimizer = SGD(model, lr=0.1, momentum=0.5)
    grads = [(np.array([[2.0]]), np.array([4.0]))]
    optimizer.step(grads)
    # v = -0.2, w = 0.8; then v = 0.5 * -0.2 - 0.2 = -0.3, w = 0.5
    assert model.weights[0][0, 0] == pytest.approx(0.8)
    assert model.biases[0][0] == pytest.approx(-0.4)
    optimizer.step(grads)
    assert model.weights[0][0, 0] == pytest.approx(0.5)
    assert model.biases[0][0] == pytest.approx(-1.0)


def test_per_layer_rates():
    model = MLP([2, 2, 2], dtype=np.float64)
    before = [w.copy() for w in model.weights]
    optimizer = SGD(model, lr=[0.1, 0.01], momentum=[0.0, 0.5])
    grads = [(np.ones((2, 2)), np.ones(2))] * 2
    optimizer.step(grads)
    optimizer.step(grads)
    np.testing.assert_allclose(before[0] - model.weights[0], 0.2)
    np.testing.assert_allclose(before[1] - model.weights[1], 0.025)


@pytest.mark.parametrize("kwargs", [{"lr": [0.1, 0.1, 0.1]}, {"momentum": [0.9, 0.9, 0.9]}])
def test_wrong_number_of_rates_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SGD(MLP([2, 2, 2]), **kwargs)


@pytest.mark.parametrize("activation", sorted(ACTIVATIONS))
def test_save_load_round_trip(tmp_path, activation):
    x, _ = batch()
    model = MLP([5, 4, 3], activation, seed=3)
    path = tmp_path / "model.npz"
    model.save(path)
    loaded = MLP.load(path)
    assert loaded.layer_sizes == model.layer_sizes
    assert loaded.activation == activation
    for a, b in zip(model.weights + model.biases, loaded.weights + loaded.biases):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(model.forward(x), loaded.forward(x))


@pytest.mark.parametrize("activation", sorted(ACTIVATIONS))
def test_overfits_a_tiny_batch(activation):
    x, y = batch(n=12, features=8, classes=4)
    model = MLP([8, 32, 4], activation, seed=0)
    optimizer = SGD(model, lr=0.2, momentum=0.9)
    for _ in range(500):
        model.forward(x)
        optimizer.step(model.backward(y))
    assert (model.predict(x) == y).all()
    assert model.loss(x, y) < 0.05


def test_same_seed_gives_identical_training():
    x, y = batch()

    def run(seed):
        model = MLP([5, 6, 3], seed=seed)
        optimizer = SGD(model)
        for _ in range(5):
            model.forward(x)
            optimizer.step(model.backward(y))
        return model.weights

    for a, b in zip(run(7), run(7)):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(run(7)[0], run(8)[0])
