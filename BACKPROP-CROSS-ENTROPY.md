# Backpropagation with the cross-entropy cost

**Goal.** With the quadratic cost, BP1 contains the factor $\sigma'(z^L)$.
It is at most $0.25$ and close to zero when an output neuron is saturated,
so a neuron that is confidently wrong learns slowest of all. The
cross-entropy cost is chosen so that this factor cancels. Here we redo the
derivation from [BACKPROP.md](BACKPROP.md) with the new cost and see which
equations change.

**Plan.** We keep the same 2-2-1 network and forward pass and replace only
the cost. Then we follow the same chain rule as before: only the derivative
$\partial C / \partial a^3_1$ is new, and it changes BP1, while BP2–BP4 keep
their form.

<div align="center">

![A 2-2-1 network](figures/network-2-2-1-latex.svg)

</div>

The forward pass of this network is

```math
\left\{\begin{aligned}
z^2_1 &= w^2_{11} a^1_1 + w^2_{12} a^1_2 + b^2_1 \\
z^2_2 &= w^2_{21} a^1_1 + w^2_{22} a^1_2 + b^2_2 \\
z^3_1 &= w^3_{11} a^2_1 + w^3_{12} a^2_2 + b^3_1,
\end{aligned}\right.
```

where

```math
\left\{\begin{aligned}
a^2_1 &= \sigma\left(z^2_1\right) \\
a^2_2 &= \sigma\left(z^2_2\right) \\
a^3_1 &= \sigma\left(z^3_1\right),
\end{aligned}\right.
```

and $\sigma$ is the sigmoid function:

```math
\sigma(z) = \frac{1}{1 + e^{-z}}.
```

The cost for one training example is the cross-entropy cost

```math
C = -\left[\,y \ln\left(a^3_1\right) + (1 - y) \ln\left(1 - a^3_1\right)\right],
```

where $y$ is the target output and $a^3_1$ is the network's output.

## Example: chain rule for $w^2_{11}$

To make the idea concrete, we first derive $\partial C / \partial w^2_{11}$
directly, following the whole path from this weight to the cost. The general
equations start with BP1 below.

Intuition (not literal algebra): insert factors $\partial a / \partial a$ that
"equal 1", then shift each numerator one place left so it pairs with the next
denominator, the leftover $1/1$ drops out.

```math
\frac{\partial C}{\partial w^2_{11}} =
\frac{\partial C}{1} \cdot
\frac{\partial a^3_1}{\partial a^3_1} \cdot
\frac{\partial z^3_1}{\partial z^3_1} \cdot
\frac{\partial a^2_1}{\partial a^2_1} \cdot
\frac{\partial z^2_1}{\partial z^2_1} \cdot
\frac{1}{\partial w^2_{11}} =
\frac{\partial C}{\partial a^3_1} \cdot
\frac{\partial a^3_1}{\partial z^3_1} \cdot
\frac{\partial z^3_1}{\partial a^2_1} \cdot
\frac{\partial a^2_1}{\partial z^2_1} \cdot
\frac{\partial z^2_1}{\partial w^2_{11}}
```

Grouping the factors shows the structure that the general equations will
use:

```math
\frac{\partial C}{\partial w^2_{11}} =
\underbrace{
\underbrace{\frac{\partial C}{\partial a^3_1} \cdot \frac{\partial a^3_1}{\partial z^3_1}}_{\delta^3}
\cdot \frac{\partial z^3_1}{\partial a^2_1} \cdot \frac{\partial a^2_1}{\partial z^2_1}
}_{\delta^2_1}
\cdot \frac{\partial z^2_1}{\partial w^2_{11}}
```

The inner group is the error $\delta^3$ of the output neuron (BP1 below), the
outer group is the error $\delta^2_1$ of the hidden neuron (BP2), and the last
factor turns an error into a weight gradient (BP4).

## Derivatives of the chain rule terms

```math
\frac{\partial C}{\partial a^3_1} =
-\left[\frac{y}{a^3_1} - \frac{1 - y}{1 - a^3_1}\right] =
\frac{1 - y}{1 - a^3_1} - \frac{y}{a^3_1} =
\frac{(1 - y) \cdot a^3_1 - y \cdot \left(1 - a^3_1\right)}{\left(1 - a^3_1\right) \cdot a^3_1} =
\frac{a^3_1 - y a^3_1 - y + y a^3_1}{\left(1 - a^3_1\right) \cdot a^3_1} =
\frac{a^3_1 - y}{\left(1 - a^3_1\right) \cdot a^3_1}
```

```math
\frac{\partial a^3_1}{\partial z^3_1} = \sigma\left(z^3_1\right)\left(1 - \sigma\left(z^3_1\right)\right)
```

```math
\frac{\partial z^3_1}{\partial a^2_1} = w^3_{11}
```

```math
\frac{\partial a^2_1}{\partial z^2_1} = \sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right)
```

```math
\frac{\partial z^2_1}{\partial w^2_{11}} = a^1_1
```

Substituting these derivatives into the chain rule gives

```math
\frac{\partial C}{\partial w^2_{11}} =
\frac{a^3_1 - y}{\left(1 - a^3_1\right) \cdot a^3_1} \cdot
\sigma\left(z^3_1\right)\left(1 - \sigma\left(z^3_1\right)\right) \cdot
w^3_{11} \cdot
\sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right) \cdot
a^1_1 =
\frac{a^3_1 - y}{\left(1 - a^3_1\right) \cdot a^3_1} \cdot
a^3_1\left(1 - a^3_1\right) \cdot
w^3_{11} \cdot
\sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right) \cdot
a^1_1 =
\left(a^3_1 - y\right) \cdot
w^3_{11} \cdot
\sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right) \cdot
a^1_1
```

Thus,

<div align="center">

| $\displaystyle \frac{\partial C}{\partial w^2_{11}} = \left(a^3_1 - y\right) \cdot w^3_{11} \cdot \sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right) \cdot a^1_1$ |
|:---:|

</div>

## BP1: error of the output layer

```math
\delta^3 = \delta^L = \frac{\partial C}{\partial z^3_1} =
\frac{\partial C}{1} \cdot
\frac{\partial a^3_1}{\partial a^3_1} \cdot
\frac{1}{\partial z^3_1} =
\frac{\partial C}{\partial a^3_1} \cdot
\frac{\partial a^3_1}{\partial z^3_1} =
\frac{a^3_1 - y}{\left(1 - a^3_1\right) \cdot a^3_1} \cdot
\sigma\left(z^3_1\right)\left(1 - \sigma\left(z^3_1\right)\right) =
\frac{a^3_1 - y}{\left(1 - a^3_1\right) \cdot a^3_1} \cdot
a^3_1\left(1 - a^3_1\right) =
a^3_1 - y
```

Thus,

<div align="center">

| $\displaystyle \delta^3 = a^3_1 - y$ |
|:---:|

</div>

## BP2: error of a hidden layer

```math
\delta^2_1 = \delta^l_j = \frac{\partial C}{\partial z^2_1} =
\frac{\partial C}{1} \cdot
\frac{\partial a^3_1}{\partial a^3_1} \cdot
\frac{\partial z^3_1}{\partial z^3_1} \cdot
\frac{\partial a^2_1}{\partial a^2_1} \cdot
\frac{1}{\partial z^2_1} =
\frac{\partial C}{\partial a^3_1} \cdot
\frac{\partial a^3_1}{\partial z^3_1} \cdot
\frac{\partial z^3_1}{\partial a^2_1} \cdot
\frac{\partial a^2_1}{\partial z^2_1} =
\delta^3 \cdot w^3_{11} \cdot
\sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right)
```

The first two factors are $\delta^3$ from BP1.

Thus,

<div align="center">

| $\displaystyle \delta^2_1 = \delta^3 \cdot w^3_{11} \cdot \sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right)$ |
|:---:|

</div>

## BP3: gradient with respect to a bias

```math
\frac{\partial C}{\partial b^3_1} =
\frac{\partial C}{1} \cdot
\frac{\partial a^3_1}{\partial a^3_1} \cdot
\frac{\partial z^3_1}{\partial z^3_1} \cdot
\frac{1}{\partial b^3_1} =
\frac{\partial C}{\partial a^3_1} \cdot
\frac{\partial a^3_1}{\partial z^3_1} \cdot
\frac{\partial z^3_1}{\partial b^3_1} =
\delta^3 \cdot 1
```

The first two factors are $\delta^3$ from BP1, and $\partial z^3_1 / \partial b^3_1 = 1$.

Thus,

<div align="center">

| $\displaystyle \frac{\partial C}{\partial b^3_1} = \delta^3$ |
|:---:|

</div>

## BP4: gradient with respect to a weight

```math
\frac{\partial C}{\partial w^3_{11}} =
\frac{\partial C}{1} \cdot
\frac{\partial a^3_1}{\partial a^3_1} \cdot
\frac{\partial z^3_1}{\partial z^3_1} \cdot
\frac{1}{\partial w^3_{11}} =
\frac{\partial C}{\partial a^3_1} \cdot
\frac{\partial a^3_1}{\partial z^3_1} \cdot
\frac{\partial z^3_1}{\partial w^3_{11}} =
\delta^3 \cdot a^2_1
```

The first two factors are $\delta^3$ from BP1, and $\partial z^3_1 / \partial w^3_{11} = a^2_1$.

Thus,

<div align="center">

| $\displaystyle \frac{\partial C}{\partial w^3_{11}} = \delta^3 \cdot a^2_1$ |
|:---:|

</div>

## The four equations in vector form

For a network with any number of layers and neurons, the same four equations
hold for whole layers at once. Here $\delta^l$, $z^l$, $a^l$, $b^l$ are column
vectors with one entry per neuron of layer $l$, $w^l$ is the matrix of weights
into layer $l$ (entry $w^l_{jk}$ in row $j$, column $k$), $L$ is the output
layer, $\odot$ is elementwise multiplication, and
$\sigma'(z) = \sigma(z)\left(1 - \sigma(z)\right)$ is applied to every entry.
With several output neurons, the cross-entropy cost sums over all of them:

```math
C = -\sum_j \left[\,y_j \ln\left(a^L_j\right) + (1 - y_j) \ln\left(1 - a^L_j\right)\right].
```

Each output neuron $j$ appears in only one term of this sum, so the
derivation above holds for every one of them, which gives BP1 in vector form.

<div align="center">

| Equation | Vector form |
|---|---|
| BP1 | $\displaystyle \delta^L = a^L - y$ |
| BP2 | $\displaystyle \delta^l = \left(\left(w^{l+1}\right)^T \delta^{l+1}\right) \odot \sigma'(z^l)$ |
| BP3 | $\displaystyle \dfrac{\partial C}{\partial b^l} = \delta^l$ |
| BP4 | $\displaystyle \dfrac{\partial C}{\partial w^l} = \delta^l \left(a^{l-1}\right)^T$ |

</div>

Compared with the quadratic cost, only BP1 changes: the factor
$\sigma'(z^L)$ cancels, so the error of an output neuron depends only on how
wrong it is, not on how saturated it is. BP2–BP4 do not depend on the cost.
In BP2 the product $\left(w^{l+1}\right)^T \delta^{l+1}$ sums over
all neurons of layer $l+1$: when a neuron feeds several neurons, its error
collects a contribution from each of them. Our 2-2-1 network has a single
output neuron, so every sum above had one term. In components, BP4 reads
$\partial C / \partial w^l_{jk} = a^{l-1}_k \delta^l_j$.

<div align="center">

| Equation | In `backprop` (`network.py`) |
|---|---|
| BP1 | `delta = activations[-1] - y` |
| BP2 | `delta = np.dot(self.weights[-l+1].T, delta) * sigmoid_derivative(zs[-l])` |
| BP3 | `nabla_b[-l] = delta * 1` |
| BP4 | `nabla_w[-l] = np.dot(delta, activations[-l-1].T)` |

</div>

Only the BP1 line differs from the quadratic cost: the output error is
$a^L - y$, with no `sigmoid_derivative` factor.
