# Results

Every measured run of this project, with its settings, and a comparison
with the numbers in Nielsen's book. The short version is in the
[README](../README.md#results).

Accuracy on the 10,000 test images after every epoch, mini-batch 10.

## Quadratic cost (`network.py`)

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

## Cross-entropy cost (`network2.py`)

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

## Cross-entropy cost with L2 regularization (`network2.py`)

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

## Weight initialization (`network2.py`)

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

## Early stopping (`network2.py`)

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

## Dropout and a wider hidden layer (`network2_dropout.py`)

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

![Test and training accuracy per epoch of [784, 400, 10] with and without dropout](../figures/dropout-400-hidden.svg)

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

## Softmax output and the log-likelihood cost (`network2_log_likelihood.py`)

The output layer computes softmax instead of the sigmoid: $a_j = e^{z_j} / \sum_k e^{z_k}$,
so the ten outputs are positive and sum to 1, one probability per digit. The
cost is the log-likelihood $C = -\ln a_y$, where $y$ is the correct digit. The
output error is again $\delta^L = a^L - y$, as with the cross-entropy cost, and
BP2–BP4 do not change. The hidden layer stays sigmoid.

Both runs: `[784, 100, 10]`, `default_weight_initializer`, η = 0.1,
λ = 5.0, mini-batch 10, 60 epochs, seed 0. The same seed gives the same
initial weights and the same order of mini-batches, so only the output layer
and the cost differ. "Training" is the accuracy on the first 10,000 training
images after the last epoch.

| Output layer and cost | Training | Best | Last | Mean of last 10 |
|---|---|---|---|---|
| sigmoid, cross-entropy | 99.46% | 97.93% (epoch 51) | 97.88% | 97.85% |
| softmax, log-likelihood | 99.54% | **98.05%** (epoch 58) | **97.97%** | **97.94%** |

Softmax with the log-likelihood cost is 0.09 points ahead on the mean of the
last ten epochs, less than the epoch to epoch spread within one run
(97.80–98.05% over the last ten). With one seed per row this is a tie, as in
the book. What softmax adds is outputs that can be read as probabilities.
