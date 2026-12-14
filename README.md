# A neural network from scratch — following Nielsen

A learning project: a fully connected neural network in plain numpy that learns
to recognize MNIST handwritten digits. Written by hand while working through
Michael Nielsen's
[*Neural Networks and Deep Learning*](http://neuralnetworksanddeeplearning.com)
— no PyTorch, no ready-made layers, so that every line is understood.

**Result:** **98.25%** on the MNIST test set after the last epoch (98.19%
mean of the last ten, best epoch 98.29%) with a `[784, 400, 10]` network,
cross-entropy cost, L2 regularization and scaled weight initialization.
With 100 hidden neurons: 97.94%.

**Demo:** draw a digit in the browser and watch the trained network answer,
every neuron shaded by its activation:
[mnist-draw-digit-demo](https://github.com/ndatg/mnist-draw-digit-demo)
([live page](https://ndatg.github.io/mnist-draw-digit-demo/)).

**Goal (milestone 1):** own `network.py`, **≥ 97%** on the MNIST test set,
backpropagation derived on paper and implemented independently. ✅ Reached.

## Status

| Chapter | What | Status |
|---|---|---|
| 1 | loader, network, `feedforward`, `evaluate`, `SGD`, `update_mini_batch` | ✅ done, **95.1%** |
| 2 | derive BP1–BP4, write own `backprop` | ✅ done, **95.35%** |
| 3 | cross-entropy cost (`network2.py`) | ✅ done, **96.81%** with 100 hidden neurons |
| 3 | L2 regularization | ✅ done, **97.89%** with 100 hidden neurons, 60 epochs |
| 3 | weight initialization | ✅ done, **97.94%**, the same accuracy, reached faster |
| 3 | early stopping | ✅ done, no-improvement-in-n on the validation data |
| 3 | dropout (`network2_dropout.py`) | ✅ done, no gain on top of L2 with λ = 5 |
| 3 | wider hidden layer, 400 neurons | ✅ done, **98.25%** |

## Derivations

Backpropagation derived by hand on a small 2-2-1 network. Read in this order:

1. [Deriving backpropagation, step by step](docs/BACKPROP.md): forward pass,
   quadratic cost, the chain rule for one weight, then BP1–BP4 neuron by
   neuron and in vector form, mapped to the lines of `backprop`.
2. [Backpropagation with the cross-entropy cost](docs/BACKPROP-CROSS-ENTROPY.md):
   the same derivation with the cross-entropy cost. The factor $\sigma'(z^L)$
   cancels in BP1, so $\delta^L = a^L - y$, BP2–BP4 stay the same.
3. [L2 regularization](docs/L2-REGULARIZATION.md): the penalty term in the cost,
   its derivatives, and the weight decay factor $1 - \eta\lambda/n$ in the
   gradient descent update.
4. [L1 regularization](docs/L1-REGULARIZATION.md): the same steps with the
   penalty $|w|$, the update that pulls every weight towards zero by a fixed
   $\eta\lambda/n$, and how it differs from L2.

## Results

Accuracy on the 10,000 test images after every epoch, mini-batch 10.

### Quadratic cost (`network.py`)

All runs: `[784, 30, 10]`, η = 3.0, 30 epochs.

| `backprop` | Epoch 1 | Best | Last |
|---|---|---|---|
| copied from the book | 90.94% | 95.10% (epoch 25) | 94.89% |
| own, run 1 | 82.05% | **95.35%** (epoch 28) | 94.95% |
| own, run 2 | 81.51% | 94.26% (epoch 27) | 94.19% |
| own, run 3 | 90.39% | 94.93% (epoch 27) | 94.88% |

Runs differ by about one percentage point with the same code: only the random
initial weights and the shuffling change. So own vs copied `backprop` is a tie,
not a win. The own `backprop` also passes a gradient check against finite
differences (max difference 2.3e-11 on a `[5, 4, 3, 2]` network). Two of three
runs started slowly (~82% after epoch 1) — likely saturated sigmoid neurons,
which chapter 3 addresses. "Best" is the best of 30 test-set evaluations, so it
is optimistic, "Last" is the fairer number.

For reference: an untrained network scores 7–10% (random guessing),
the book reports 95.42% for the same setup (best of three runs).

### Cross-entropy cost (`network2.py`)

All runs: `CrossEntropyCost`, η = 0.5, 30 epochs.

| Network | Epoch 1 | Best | Last |
|---|---|---|---|
| `[784, 30, 10]`, run 1 | 91.46% | 95.08% (epoch 26) | 94.76% |
| `[784, 30, 10]`, run 2 | 91.73% | 95.17% (epoch 18) | 94.86% |
| `[784, 30, 10]`, run 3 | 91.28% | **95.67%** (epoch 29) | 95.67% |
| `[784, 100, 10]` | 92.67% | **96.81%** (epoch 26) | 96.72% |

The slow start is gone: after epoch 1 all three `[784, 30, 10]` runs are at
91.3–91.7%, while two of the three quadratic runs were at about 82%. The final
accuracy is in the same range as with the quadratic cost, so with this network
the gain is in how fast it learns, not in where it ends up (the book reports
95.49% vs 95.42%). With 100 hidden neurons the network reaches 96.81%
(the book: 96.82%), but it stops improving after about epoch 8: it starts to
overfit, which the next sections of chapter 3 address.

### Cross-entropy cost with L2 regularization (`network2.py`)

All runs: `CrossEntropyCost`, λ = 5.0, trained on all 50,000 images.

| Network | η | Epochs | Epoch 1 | Best | Last |
|---|---|---|---|---|---|
| `[784, 30, 10]`, run 1 | 0.5 | 30 | 90.93% | 96.15% (epoch 20) | 95.77% |
| `[784, 30, 10]`, run 2 | 0.5 | 30 | 92.10% | 96.27% (epoch 15) | 96.13% |
| `[784, 30, 10]`, run 3 | 0.5 | 30 | 91.55% | **96.31%** (epoch 29) | 95.84% |
| `[784, 100, 10]` | 0.5 | 30 | 92.81% | 97.64% (epoch 25) | 97.49% |
| `[784, 100, 10]` | 0.1 | 60 | 89.53% | **97.89%** (epoch 57) | 97.75% |

With 30 hidden neurons all three regularized runs end above all three
unregularized ones (best 96.15–96.31% vs 95.08–95.67%, the book: 96.49%).
With 100 hidden neurons the overfitting seen above is gone: without
regularization the network stopped improving after about epoch 8 at 96.8%,
with it the accuracy keeps rising and passes 97% (milestone 1). The book
reports 97.92% for `[784, 100, 10]` with η = 0.5 and 98.04% for the 60-epoch
setup, both on the validation data, not the test data.

On 1000 training images (`figures/overfitting.py`, 400 epochs) the effect is
larger: test accuracy rises from 82.2% without regularization to 87.5% with
λ = 0.1. The penalty scales with λ/n, so λ must be chosen for the size of the
training set: λ = 5.0 on 1000 images is too strong (training accuracy drops to
about 95%, test accuracy jumps by ±1 point from epoch to epoch).

### Weight initialization (`network2.py`)

All runs above use `large_weight_initializer`: weights and biases with
standard deviation 1. `default_weight_initializer`, now used by `Network`,
divides each weight by $\sqrt{n_{in}}$, so the weighted input $z$ of a hidden
neuron stays small and the sigmoid does not start saturated.

`[784, 100, 10]`, `CrossEntropyCost`, η = 0.1, λ = 5.0, 60 epochs, accuracy
on the test data:

| Initialization | Epoch 1 | Epoch 10 | First ≥ 97% | Best | Last |
|---|---|---|---|---|---|
| `large_weight_initializer` | 89.53% | 95.66% | epoch 22 | 97.89% (epoch 57) | 97.75% |
| `default_weight_initializer` | 92.65% | 97.12% | epoch 10 | **97.94%** (epoch 55) | 97.87% |

The new initialization starts about 3 points higher and passes 97% twelve
epochs earlier. The final accuracy is about the same (mean of the last ten
epochs: 97.77% vs 97.83%, one run each, so the 0.06-point gap is within run
to run noise). This matches the book: the new initialization speeds up
learning, it does not change where the network ends up.

### Early stopping (`network2.py`)

`SGD(..., early_stopping_n=n)` stops when the validation accuracy has not
improved for n epochs. All runs: `[784, 30, 10]`, `CrossEntropyCost`, 1000
training images, η = 0.5, λ = 0, at most 400 epochs, seeds 0, 1, 2 (the same
seed gives the same run up to the stop).

| n | Epochs run | Best validation accuracy | Test accuracy, final weights |
|---|---|---|---|
| 10 | 17 / 32 / 27 | 88.36 / 88.46 / 88.79% | 87.57% (mean) |
| 20 | 45 / 42 / 37 | 88.43 / 88.46 / 88.79% | 87.53% (mean) |
| 50 | 75 / 72 / 67 | 88.43 / 88.46 / 88.79% | 87.54% (mean) |

n = 10 finds the same best accuracy as n = 50 in two runs of three and misses
it by 0.07 points in one, with about a third of the epochs (25 vs 71 on
average). Larger n finds nothing more: the accuracy plateaus by epoch 16–24.

### Dropout and a wider hidden layer (`network2_dropout.py`)

Dropout switches off each hidden neuron with probability p on every training
example and scales the rest by 1/(1 − p) (inverted dropout), so the network is
used unchanged at test time. All runs: `CrossEntropyCost`,
`default_weight_initializer`, η = 0.1, λ = 5.0, mini-batch 10, 60 epochs,
seed 0, one run each. "Training" is the accuracy on the first 10,000 training
images after the last epoch.

| Network | Dropout p | Training | Best | Last | Mean of last 10 |
|---|---|---|---|---|---|
| `[784, 100, 10]` | 0 | 99.46% | 97.93% (epoch 51) | 97.88% | 97.85% |
| `[784, 100, 10]` | 0.5 | 97.47% | 96.89% (epoch 59) | 96.81% | 96.78% |
| `[784, 400, 10]` | 0.5 | 98.67% | 97.77% (epoch 58) | 97.77% | 97.73% |
| `[784, 400, 10]` | 0 | 99.65% | **98.29%** (epoch 49) | **98.25%** | **98.19%** |

<div align="center">

![Test and training accuracy per epoch of [784, 400, 10] with and without dropout](figures/dropout-400-hidden.svg)

</div>

With dropout (orange) both curves sit lower than without it (blue): the
dashed training curve ends a full point lower (98.67% vs 99.65%), and the
test curve follows it down (97.77% vs 98.25%). Dropout keeps the network
from fitting the training data, but here it had no overfitting to remove
that L2 had not already removed.

- **A wider layer helps.** 400 hidden neurons instead of 100, with the same
  λ, add 0.34 points (mean of the last ten epochs), about 34 more test images.
- **Dropout on top of L2 hurts here.** At both widths dropout narrows the gap
  between training and test accuracy (1.6 → 0.7 points with 100 neurons), but
  by lowering both. With 400 neurons it loses 0.46 points to the same network
  without dropout. The network underfits: two regularizers at once (λ = 5 and
  p = 0.5) are too strong.
- **What the paper did differently.** Hinton et al. (2012) used dropout
  without L2, with a max-norm constraint on the weights instead, and much
  larger networks.

One seed per row, so differences of about 0.1 point are within run to run
noise. Larger ones are likely real but not confirmed with more seeds.

## Layout

| File | Contents |
|---|---|
| `src/mnist_loader.py` | `MNISTLoader`: reads `data/mnist.pkl.gz` and returns three lists of `(x, y)` pairs, `one_hot` |
| `src/network.py` | `Network`: weights and biases, forward pass, accuracy, training with stochastic gradient descent, `backprop` (BP1–BP4) |
| `src/network2.py` | `Network` with a choice of cost: `QuadraticCost` or `CrossEntropyCost` (default), only BP1 depends on the cost, two weight initializations, L2 regularization, `save` and `load` |
| `src/network2_dropout.py` | the same `Network` as `network2.py` plus inverted dropout on the hidden layers (`SGD(..., dropout=0.5)`), `dropout=0.0` trains exactly like `network2.py` |
| `figures/overfitting.py` | Nielsen's overfitting script adapted to this code: trains on 1000 images, saves the results as JSON and the plots as PNG |
| `docs/BACKPROP.md` | step-by-step derivation of BP1–BP4 on a 2-2-1 network, the general vector form, and where each equation is in `backprop` |
| `docs/BACKPROP-CROSS-ENTROPY.md` | the same derivation with the cross-entropy cost: how BP1 changes and why BP2–BP4 do not |
| `docs/L2-REGULARIZATION.md` | L2 regularization: the regularized cost, its derivatives and the gradient descent update rules |
| `docs/L1-REGULARIZATION.md` | L1 regularization: the same derivation with $\lvert w \rvert$, and a comparison with L2 |
| `figures/` | the 2-2-1 network diagram: TikZ source and the SVG built from it. `abs-derivative.py` draws $\lvert w \rvert$ and its derivative for the L1 notes. `dropout-400-hidden.py` plots the two 400-neuron runs from `dropout-400-hidden.csv` |
| `data/` | put `mnist.pkl.gz` here (ignored by git) |

Data format — the contract between the loader and the network:

| Split | Pairs | `x` | `y` |
|---|---|---|---|
| `training` | 50,000 | column `(784, 1)` | one-hot column `(10, 1)` |
| `validation` | 10,000 | column `(784, 1)` | int 0–9 |
| `test` | 10,000 | column `(784, 1)` | int 0–9 |

## Setup

Python 3.13, numpy 2.5 (tested with 3.13.5 and numpy 2.5.3), matplotlib 3.11 for `figures/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib   # matplotlib only for figures/

mkdir -p data
curl -L -o data/mnist.pkl.gz \
  https://github.com/mnielsen/neural-networks-and-deep-learning/raw/72db53d750f571bef8804de4a52224e44dcab3a1/data/mnist.pkl.gz
```

## Usage

From the project root, with `.venv` active and `src/` on the import path
(`PYTHONPATH=src python3`):

```python
from mnist_loader import MNISTLoader
import network

training, validation, test = MNISTLoader().prepare_data()
net = network.Network([784, 30, 10])
net.SGD(training, 30, 10, 3.0, test)   # epochs, mini-batch size, eta, eval data
```

With the cross-entropy cost:

```python
import network2

net = network2.Network([784, 30, 10], cost=network2.CrossEntropyCost)
net.SGD(training, 30, 10, 0.5, lmbda=0.0, evaluation_data=test,
        monitor_evaluation_accuracy=True)   # lmbda > 0 turns on L2 regularization
```

`Network` starts with `default_weight_initializer`. To repeat the runs made
before it, call `net.large_weight_initializer()` right after creating the
network. A trained network can be saved and loaded back:

```python
net.save("net.json")
net = network2.load("net.json")
```

## License

MIT, see [LICENSE](LICENSE). `figures/overfitting.py` is adapted from
Michael Nielsen's code, also MIT, with his copyright notice in LICENSE.

## References

- Michael A. Nielsen, *Neural Networks and Deep Learning*, Determination Press, 2015.
- MNIST (LeCun, Cortes, Burges), in the format from the
  [book's repository](https://github.com/mnielsen/neural-networks-and-deep-learning).
