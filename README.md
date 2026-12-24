# MultiLayerPerceptron

A multilayer perceptron for MNIST written from scratch in NumPy: forward pass, backpropagation,
softmax cross-entropy and SGD with momentum, with no ML framework or autograd. The design follows
Simon Haykin, *Neural Networks: A Comprehensive Foundation*, chapter 4 (Multilayer Perceptrons).

[Türkçe](#türkçe)

## Result

The default 784-128-64-10 sigmoid network reaches **98.11% test accuracy** (9811/10000).

```
python -m mlp.train
python -m mlp.evaluate
```

| Split | Images | Accuracy |
|---|---|---|
| Train | 55,000 | 99.99% |
| Validation | 5,000 | 97.76% |
| Test | 10,000 | 98.11% |

The defaults are 30 epochs, batch size 64, learning rate 0.3, momentum 0.9 and seed 0. The saved
weights are those of the best validation epoch (16). Training took about 70 to 80 seconds on the CPU
of a Windows 11 laptop with `OPENBLAS_NUM_THREADS=4`. Two runs on that machine produced identical
weights; other CPUs or BLAS builds may differ slightly.

Activation and learning rate were chosen on the validation set only, from eight runs (ReLU, tanh
and sigmoid at several rates). Their best validation accuracies ranged from 97.40% to 97.76%, so
the choice between the leading ones is within noise. These are single-seed numbers. The test set
was evaluated once, for the final model.

![Training and validation curves](docs/training_curve.png)

Training error reaches zero while validation loss slowly rises after about epoch 10: the network
overfits, and there is no regularisation beyond keeping the best validation epoch.

![Test confusion matrix](docs/confusion_matrix.png)

## Setup

Python 3.11 or newer.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Usage

Run from the repository root. The first run downloads MNIST into `data/` and verifies each file
against a pinned SHA-256.

```
python -m mlp.train --layers 784 256 10 --activation relu --lr 0.05 --epochs 20 --out weights/relu.npz
python -m mlp.evaluate --model weights/relu.npz --docs-dir weights/relu_report
```

| Option | Default | Meaning |
|---|---|---|
| `--layers` | `784 128 64 10` | layer sizes, any depth |
| `--activation` | `sigmoid` | hidden activation: `sigmoid`, `tanh`, `relu` |
| `--epochs` | `30` | passes over the training images |
| `--batch-size` | `64` | mini-batch size |
| `--lr` | `0.3` | one value, or one per weight layer |
| `--momentum` | `0.9` | one value, or one per weight layer |
| `--seed` | `0` | initialisation and shuffling (the validation split is fixed) |
| `--out` | `weights/model.npz` | model file; history is written next to it |

As in the original project, each layer can have its own learning rate and momentum, listed from
the input side:

```
python -m mlp.train --lr 0.3 0.2 0.1 --momentum 0.9 0.8 0.7
```

`evaluate` prints accuracy and per-class precision and recall, and writes the two figures to
`docs/` (change with `--docs-dir`).

## Layout

| Path | Contents |
|---|---|
| `mlp/network.py` | layers, forward, backward, save/load, SGD with momentum |
| `mlp/data.py` | download, checksum, IDX parsing |
| `mlp/train.py`, `mlp/evaluate.py` | command line tools |
| `tests/` | gradient checks, numerical stability, optimiser, data parsing, CLI smoke test |

`ruff check .` and `pytest` run in CI; the tests use synthetic data and download nothing.

## What changed since 2021

The first version was a student project, kept in the git history. Its problems:

- Training started as soon as the script was imported or run; there were no functions to reuse it.
- The five layers were unrolled by hand, so changing the depth meant editing many places.
- Weights were updated one sample at a time.
- The reported "accuracy" counted test samples whose squared error was at most 0.01, not whether
  the largest output matched the label.
- Data preparation imported TensorFlow just for one-hot encoding, although the README said no ML
  libraries were used. The lines that saved the prepared arrays were commented out.
- Paths were built with backslashes and worked on Windows only.
- The README pointed to the old MNIST download page.

The original was not re-run, so no comparison of results is made. The rewrite also replaces the
sigmoid output with squared error by softmax with cross-entropy.

## License

[MIT](LICENSE)

---

## Türkçe

NumPy ile sıfırdan yazılmış, MNIST için çok katmanlı algılayıcı: ileri yayılım, geri yayılım,
softmax çapraz entropi ve momentumlu SGD. Hiçbir ML kütüphanesi veya otomatik türev kullanılmaz.
Temel kaynak Simon Haykin, *Neural Networks: A Comprehensive Foundation*, 4. bölümdür (Çok
Katmanlı Algılayıcılar). Katman başına ayrı öğrenme oranı ve momentum özelliği korunmuştur.

### Kurulum ve çalıştırma

```
python -m venv .venv
.venv\Scripts\activate           # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m mlp.train
python -m mlp.evaluate
```

MNIST ilk çalıştırmada `data/` dizinine indirilir ve SHA-256 ile doğrulanır.

### Sonuç

Varsayılan 784-128-64-10 sigmoid ağı test kümesinde **%98,11** doğruluğa ulaşır (9811/10000).
Doğrulama doğruluğu %97,76'dır. Aktivasyon ve öğrenme oranı yalnızca doğrulama kümesine göre
seçilmiş, test kümesi son model için bir kez değerlendirilmiştir. Ayrıntılar ve şekiller
yukarıdaki İngilizce bölümdedir.

### Lisans

[MIT](LICENSE)
