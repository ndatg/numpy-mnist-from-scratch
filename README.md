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
| 3 | softmax output and log-likelihood cost (`network2_log_likelihood.py`) | ✅ done, **98.05%** with 100 hidden neurons, the same as cross-entropy within run to run noise |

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
5. [Dropout](docs/DROPOUT.md): switching off random hidden neurons on every
   training example, the mask and the division by $q = 1 - p$ in the forward
   pass, the extra factor in BP2, and why the full network is used unchanged
   at test time.
6. [Backpropagation with softmax and the log-likelihood cost](docs/LOG-LIKELIHOOD-SOFTMAX.md):
   the same derivation on a 2-2-2 network with a softmax output layer. Every
   output depends on every $z^L_j$, so the chain rule gets a second path, and
   the output error is again $\delta^L = a^L - y$, BP2–BP4 stay the same.

## Results

The best network, `[784, 400, 10]` with L2 regularization (λ = 5.0), with and
without dropout (p = 0.5). Dropout on top of L2 lowers both training and test
accuracy.

<div align="center">

![Test and training accuracy per epoch of [784, 400, 10] with and without dropout](figures/dropout-400-hidden.svg)

</div>

Every run with its settings, the run to run spread and a comparison with the
book: [docs/RESULTS.md](docs/RESULTS.md).

## Layout

| File | Contents |
|---|---|
| `src/mnist_loader.py` | `MNISTLoader`: reads `data/mnist.pkl.gz` and returns three lists of `(x, y)` pairs, `one_hot` |
| `src/network.py` | `Network`: weights and biases, forward pass, accuracy, training with stochastic gradient descent, `backprop` (BP1–BP4) |
| `src/network2.py` | `Network` with a choice of cost: `QuadraticCost` or `CrossEntropyCost` (default), only BP1 depends on the cost, two weight initializations, L2 regularization, `save` and `load` |
| `src/network2_dropout.py` | the same `Network` as `network2.py` plus inverted dropout on the hidden layers (`SGD(..., dropout=0.5)`), `dropout=0.0` trains exactly like `network2.py` |
| `src/network2_log_likelihood.py` | `network2.py` with a third cost, `LogLikelihoodCost` ($-\ln a_y$). Each cost class also sets the output layer activation: softmax for `LogLikelihoodCost`, sigmoid for the other two |
| `figures/overfitting.py` | Nielsen's overfitting script adapted to this code: trains on 1000 images, saves the results as JSON and the plots as PNG |
| `docs/BACKPROP.md` | step-by-step derivation of BP1–BP4 on a 2-2-1 network, the general vector form, and where each equation is in `backprop` |
| `docs/BACKPROP-CROSS-ENTROPY.md` | the same derivation with the cross-entropy cost: how BP1 changes and why BP2–BP4 do not |
| `docs/L2-REGULARIZATION.md` | L2 regularization: the regularized cost, its derivatives and the gradient descent update rules |
| `docs/L1-REGULARIZATION.md` | L1 regularization: the same derivation with $\lvert w \rvert$, and a comparison with L2 |
| `docs/DROPOUT.md` | dropout: the mask in the forward pass, the change in BP2, the network at test time |
| `docs/LOG-LIKELIHOOD-SOFTMAX.md` | the same derivation with a softmax output layer and the log-likelihood cost on a 2-2-2 network: the derivative of softmax, how BP1 changes and why BP2–BP4 do not |
| `docs/RESULTS.md` | every measured run: settings, accuracy per run, comparison with the book |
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
