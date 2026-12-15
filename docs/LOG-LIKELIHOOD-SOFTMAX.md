# Backpropagation with softmax and the log-likelihood cost

**Goal.** With the cross-entropy cost the output neurons are sigmoid, and
each output $a^L_j$ depends only on its own $z^L_j$. A softmax output layer
turns the outputs into probabilities: they are positive and sum to 1. The
price is that every output now depends on every $z^L_j$. Here we redo the
derivation from [BACKPROP-CROSS-ENTROPY.md](BACKPROP-CROSS-ENTROPY.md) with a
softmax output layer and the log-likelihood cost and see which equations
change.

**Plan.** Softmax needs at least two outputs, so we take a 2-2-2 network: the
2-2-1 network from [BACKPROP.md](BACKPROP.md) with a second output neuron.
The hidden layer stays sigmoid. We follow the chain rule for one weight as
before. The new part is that one path through the output layer becomes two,
because $a^3_1$ depends on both $z^3_1$ and $z^3_2$. This changes BP1, while
BP2–BP4 keep their form.

The forward pass of this network is

```math
\left\{\begin{aligned}
z^2_1 &= w^2_{11} a^1_1 + w^2_{12} a^1_2 + b^2_1 \\
z^2_2 &= w^2_{21} a^1_1 + w^2_{22} a^1_2 + b^2_2 \\
z^3_1 &= w^3_{11} a^2_1 + w^3_{12} a^2_2 + b^3_1 \\
z^3_2 &= w^3_{21} a^2_1 + w^3_{22} a^2_2 + b^3_2,
\end{aligned}\right.
```

where the hidden layer is sigmoid and the output layer is softmax:

```math
\left\{\begin{aligned}
a^2_1 &= \sigma\left(z^2_1\right) \\
a^2_2 &= \sigma\left(z^2_2\right) \\
a^3_1 &= \frac{e^{z^3_1}}{e^{z^3_1} + e^{z^3_2}} \\
a^3_2 &= \frac{e^{z^3_2}}{e^{z^3_1} + e^{z^3_2}}.
\end{aligned}\right.
```

The two outputs share the denominator, so they always sum to 1:

```math
a^3_1 + a^3_2 = \frac{e^{z^3_1} + e^{z^3_2}}{e^{z^3_1} + e^{z^3_2}} = 1.
```

The log-likelihood cost for one training example looks only at the output of
the correct class $y$:

```math
C = -\ln\left(a^3_y\right).
```

Let the correct class be the first one, so $y = 1$, the one-hot target is
$(y_1, y_2) = (1, 0)$, and

```math
C = -\ln\left(a^3_1\right).
```

## Example: chain rule for $w^2_{11}$

$w^2_{11}$ changes $z^2_1$, which changes $a^2_1$. $a^2_1$ feeds both output
neurons, so it changes both $z^3_1$ and $z^3_2$. The cost contains only
$a^3_1$, but $a^3_1$ depends on both of them: $z^3_1$ through the numerator
and the denominator, $z^3_2$ through the denominator. So there are two paths
from $w^2_{11}$ to $C$:

```math
w^2_{11} \rightarrow z^2_1 \rightarrow a^2_1 \rightarrow z^3_1 \rightarrow a^3_1 \rightarrow C
```

```math
w^2_{11} \rightarrow z^2_1 \rightarrow a^2_1 \rightarrow z^3_2 \rightarrow a^3_1 \rightarrow C
```

The chain rule adds the two paths:

```math
\frac{\partial C}{\partial w^2_{11}} =
\frac{\partial C}{\partial a^3_1} \cdot
\left[
\frac{\partial a^3_1}{\partial z^3_1} \cdot \frac{\partial z^3_1}{\partial a^2_1} +
\frac{\partial a^3_1}{\partial z^3_2} \cdot \frac{\partial z^3_2}{\partial a^2_1}
\right] \cdot
\frac{\partial a^2_1}{\partial z^2_1} \cdot
\frac{\partial z^2_1}{\partial w^2_{11}}
```

Grouping the factors shows the structure that the general equations will
use:

```math
\frac{\partial C}{\partial w^2_{11}} =
\underbrace{
\left[
\underbrace{\frac{\partial C}{\partial a^3_1} \cdot \frac{\partial a^3_1}{\partial z^3_1}}_{\delta^3_1}
\cdot \frac{\partial z^3_1}{\partial a^2_1} +
\underbrace{\frac{\partial C}{\partial a^3_1} \cdot \frac{\partial a^3_1}{\partial z^3_2}}_{\delta^3_2}
\cdot \frac{\partial z^3_2}{\partial a^2_1}
\right]
\cdot \frac{\partial a^2_1}{\partial z^2_1}
}_{\delta^2_1}
\cdot \frac{\partial z^2_1}{\partial w^2_{11}}
```

The inner groups are the errors $\delta^3_1$ and $\delta^3_2$ of the output
neurons (BP1 below), the outer group is the error $\delta^2_1$ of the hidden
neuron (BP2), and the last factor turns an error into a weight gradient
(BP4). The second output neuron has an error even though the cost does not
contain $a^3_2$: its $z^3_2$ still moves $a^3_1$.

## Derivatives of the chain rule terms

The cost:

```math
\frac{\partial C}{\partial a^3_1} = -\frac{1}{a^3_1}
```

For softmax, write the denominator as $S = e^{z^3_1} + e^{z^3_2}$, so
$a^3_1 = e^{z^3_1} / S$. Each $z^3_j$ appears in only one term of $S$, so
$\partial S / \partial z^3_j = e^{z^3_j}$. By the quotient rule,
$(u/v)' = (u'v - uv')/v^2$.

$z^3_1$ is both in the numerator and in the denominator:

```math
\frac{\partial a^3_1}{\partial z^3_1} =
\frac{e^{z^3_1} \cdot S - e^{z^3_1} \cdot e^{z^3_1}}{S^2} =
\frac{e^{z^3_1}}{S} - \left(\frac{e^{z^3_1}}{S}\right)^2 =
a^3_1 - \left(a^3_1\right)^2 =
a^3_1\left(1 - a^3_1\right)
```

This has the same form as the derivative of the sigmoid.

$z^3_2$ is only in the denominator, the numerator does not depend on it:

```math
\frac{\partial a^3_1}{\partial z^3_2} =
\frac{0 \cdot S - e^{z^3_1} \cdot e^{z^3_2}}{S^2} =
-\frac{e^{z^3_1}}{S} \cdot \frac{e^{z^3_2}}{S} =
-a^3_1 a^3_2
```

The minus sign says that when $z^3_2$ grows, $a^3_1$ falls.

The other terms are the same as in [BACKPROP.md](BACKPROP.md):

```math
\frac{\partial z^3_1}{\partial a^2_1} = w^3_{11}, \qquad
\frac{\partial z^3_2}{\partial a^2_1} = w^3_{21}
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
-\frac{1}{a^3_1} \cdot
\left[
a^3_1\left(1 - a^3_1\right) \cdot w^3_{11} - a^3_1 a^3_2 \cdot w^3_{21}
\right] \cdot
\sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right) \cdot
a^1_1 =
\left[
\left(a^3_1 - 1\right) \cdot w^3_{11} + a^3_2 \cdot w^3_{21}
\right] \cdot
\sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right) \cdot
a^1_1
```

Thus,

<div align="center">

| $\displaystyle \frac{\partial C}{\partial w^2_{11}} = \left[\left(a^3_1 - 1\right) \cdot w^3_{11} + a^3_2 \cdot w^3_{21}\right] \cdot \sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right) \cdot a^1_1$ |
|:---:|

</div>

## BP1: error of the output layer

For the output neuron of the correct class:

```math
\delta^3_1 = \frac{\partial C}{\partial z^3_1} =
\frac{\partial C}{\partial a^3_1} \cdot
\frac{\partial a^3_1}{\partial z^3_1} =
-\frac{1}{a^3_1} \cdot
a^3_1\left(1 - a^3_1\right) =
-\left(1 - a^3_1\right) =
a^3_1 - 1
```

For the other output neuron, $z^3_2$ reaches the cost only through $a^3_1$:

```math
\delta^3_2 = \frac{\partial C}{\partial z^3_2} =
\frac{\partial C}{\partial a^3_1} \cdot
\frac{\partial a^3_1}{\partial z^3_2} =
-\frac{1}{a^3_1} \cdot
\left(-a^3_1 a^3_2\right) =
a^3_2
```

In both cases $a^3_1$ cancels. The two results differ only in whether 1 is
subtracted, and the one-hot target says exactly that: $y_1 = 1$ for the
correct class and $y_2 = 0$ for the other. So $\delta^3_1 = a^3_1 - y_1$ and
$\delta^3_2 = a^3_2 - y_2$.

Thus,

<div align="center">

| $\displaystyle \delta^3_j = a^3_j - y_j$ |
|:---:|

</div>

The errors sum to zero: $\delta^3_1 + \delta^3_2 = a^3_1 + a^3_2 - 1 = 0$.
The correct output is pushed up by $1 - a^3_1$, the other is pushed down by
$a^3_2$, by the same amount, because the outputs always sum to 1.

## BP2: error of a hidden layer

```math
\delta^2_1 = \frac{\partial C}{\partial z^2_1} =
\left[
\frac{\partial C}{\partial a^3_1} \cdot \frac{\partial a^3_1}{\partial z^3_1} \cdot \frac{\partial z^3_1}{\partial a^2_1} +
\frac{\partial C}{\partial a^3_1} \cdot \frac{\partial a^3_1}{\partial z^3_2} \cdot \frac{\partial z^3_2}{\partial a^2_1}
\right] \cdot
\frac{\partial a^2_1}{\partial z^2_1} =
\left(\delta^3_1 \cdot w^3_{11} + \delta^3_2 \cdot w^3_{21}\right) \cdot
\sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right)
```

The first two factors of each term are $\delta^3_1$ and $\delta^3_2$ from BP1.

Thus,

<div align="center">

| $\displaystyle \delta^2_1 = \left(\delta^3_1 \cdot w^3_{11} + \delta^3_2 \cdot w^3_{21}\right) \cdot \sigma\left(z^2_1\right)\left(1 - \sigma\left(z^2_1\right)\right)$ |
|:---:|

</div>

This is BP2 as before. The hidden neuron feeds two output neurons, so its
error collects a contribution from each.

## BP3: gradient with respect to a bias

The bias of the second output neuron is the interesting one: the cost does
not contain $a^3_2$, but $b^3_2$ still moves $a^3_1$ through $z^3_2$.

```math
\frac{\partial C}{\partial b^3_2} =
\frac{\partial C}{\partial a^3_1} \cdot
\frac{\partial a^3_1}{\partial z^3_2} \cdot
\frac{\partial z^3_2}{\partial b^3_2} =
\delta^3_2 \cdot 1
```

The first two factors are $\delta^3_2$ from BP1, and $\partial z^3_2 / \partial b^3_2 = 1$.

Thus,

<div align="center">

| $\displaystyle \frac{\partial C}{\partial b^3_2} = \delta^3_2$ |
|:---:|

</div>

## BP4: gradient with respect to a weight

```math
\frac{\partial C}{\partial w^3_{21}} =
\frac{\partial C}{\partial a^3_1} \cdot
\frac{\partial a^3_1}{\partial z^3_2} \cdot
\frac{\partial z^3_2}{\partial w^3_{21}} =
\delta^3_2 \cdot a^2_1
```

The first two factors are $\delta^3_2$ from BP1, and $\partial z^3_2 / \partial w^3_{21} = a^2_1$.

Thus,

<div align="center">

| $\displaystyle \frac{\partial C}{\partial w^3_{21}} = \delta^3_2 \cdot a^2_1$ |
|:---:|

</div>

## The four equations in vector form

For any number of outputs, softmax is

```math
a^L_j = \frac{e^{z^L_j}}{\sum_k e^{z^L_k}},
```

and the two cases of its derivative are one formula with the Kronecker delta
$\delta_{ij}$, which is 1 if $i = j$ and 0 otherwise (not the error
$\delta^l_j$):

```math
\frac{\partial a^L_i}{\partial z^L_j} = a^L_i \left(\delta_{ij} - a^L_j\right).
```

Every output depends on every $z^L_j$, so the error of an output neuron sums
over all outputs:

```math
\delta^L_j = \frac{\partial C}{\partial z^L_j} =
\sum_k \frac{\partial C}{\partial a^L_k} \cdot \frac{\partial a^L_k}{\partial z^L_j}.
```

The cost $C = -\ln\left(a^L_y\right)$ contains only $a^L_y$, so only the term
$k = y$ is not zero:

```math
\delta^L_j =
-\frac{1}{a^L_y} \cdot a^L_y \left(\delta_{yj} - a^L_j\right) =
a^L_j - \delta_{yj} =
a^L_j - y_j,
```

because the one-hot target is $y_j = \delta_{yj}$.

<div align="center">

| Equation | Vector form |
|---|---|
| BP1 | $\displaystyle \delta^L = a^L - y$ |
| BP2 | $\displaystyle \delta^l = \left(\left(w^{l+1}\right)^T \delta^{l+1}\right) \odot \sigma'(z^l)$ |
| BP3 | $\displaystyle \dfrac{\partial C}{\partial b^l} = \delta^l$ |
| BP4 | $\displaystyle \dfrac{\partial C}{\partial w^l} = \delta^l \left(a^{l-1}\right)^T$ |

</div>

The table is the same as for the sigmoid and the cross-entropy cost. There
$\sigma'(z^L)$ cancels in BP1, here the logarithm cancels the exponent of
softmax, and both give $\delta^L = a^L - y$. BP2 still multiplies by
$\sigma'(z^l)$, because the hidden layers are sigmoid.

<div align="center">

| Step | In `network2_log_likelihood.py` |
|---|---|
| softmax output | `activations.append((self.cost).output_activation(z))`, `LogLikelihoodCost.output_activation` returns `softmax(z)` |
| BP1 | `delta = (self.cost).delta(zs[-1], activations[-1], y)`, `LogLikelihoodCost.delta` returns `a - y` |
| BP2 | `delta = np.dot(self.weights[-l+1].T, delta) * sigmoid_derivative(zs[-l])` |
| BP3 | `nabla_b[-l] = delta * 1` |
| BP4 | `nabla_w[-l] = np.dot(delta, activations[-l-1].T)` |

</div>

Only the output activation and the cost class are new. `backprop` itself is
the same as with the cross-entropy cost.

## Why the log-likelihood works as a cost

Averaged over all $n$ training inputs $x$, the cost is

```math
C = -\frac{1}{n} \sum_x \ln\left(a^L_y\right),
```

where $a^L_y$ is the network's output for the correct class of input $x$. If
the network is confident and right for every input, $a^L_y \approx 1$ and

```math
C \approx -\frac{1}{n} \sum_x \ln(1) = 0.
```

If it is wrong for an input, $a^L_y$ is close to 0, and
$-\ln\left(a^L_y\right)$ is large. Because the outputs sum to 1, raising
$a^L_y$ lowers all the other outputs, so the cost needs no separate term for
the wrong classes.

> **Hint.** Like the cross-entropy, the log-likelihood avoids the learning
> slowdown at the output layer: by BP4, a weight into the output layer learns
> at a rate set by $a^L_j - y_j$, the error in the output. Unlike the
> sigmoid outputs, the softmax outputs can be read as the probabilities of the
> classes.

> **Hint.** $e^{z}$ overflows to `inf` for $z$ above about 709, and then
> softmax is $\infty / \infty$, which is `nan`. Subtracting
> $m = \max_k z^L_k$ from every $z^L_k$ does not change softmax, because the
> factor $e^{-m}$ cancels:
>
> ```math
> \frac{e^{z^L_j - m}}{\sum_k e^{z^L_k - m}} =
> \frac{e^{z^L_j} \cdot e^{-m}}{e^{-m} \cdot \sum_k e^{z^L_k}} =
> \frac{e^{z^L_j}}{\sum_k e^{z^L_k}}
> ```
>
> After the shift the largest exponent is $e^0 = 1$, so nothing overflows,
> and the sum is at least 1, so it is never 0. This is what `softmax` in
> `network2_log_likelihood.py` does.
