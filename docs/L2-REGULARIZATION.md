# L2 regularization

**Goal.** Show how gradient descent must change the weights and biases to
apply L2 regularization. We add a penalty for large weights to the
cross-entropy cost, take the partial derivatives with respect to a weight
and a bias, and put them into the update rules. Backpropagation itself does
not change.

## The regularized cost

The regularized cross-entropy cost is

```math
C = -\frac{1}{n} \sum_{xj} \left[\,y_j \ln\left(a^L_j\right) + (1 - y_j) \ln\left(1 - a^L_j\right)\right] + \frac{\lambda}{2n} \sum_w w^2,
```

where the second sum runs over all weights in the network, $n$ is the size of
the training set and $\lambda > 0$ is the regularization parameter. The
biases are not in the penalty.

The first term is the original, unregularized cost $C_0$, so

```math
C = C_0 + \frac{\lambda}{2n} \sum_w w^2.
```

## Partial derivatives

The penalty depends on the weights, so it adds a term to the derivative with
respect to a weight:

```math
\frac{\partial C}{\partial w} = \frac{\partial C_0}{\partial w} + \frac{\lambda}{n} w
```

The penalty does not contain the biases, so the derivative with respect to a
bias does not change:

```math
\frac{\partial C}{\partial b} = \frac{\partial C_0}{\partial b}
```

$\partial C_0 / \partial w$ and $\partial C_0 / \partial b$ are computed by
backpropagation exactly as before (BP1–BP4 in
[BACKPROP-CROSS-ENTROPY.md](BACKPROP-CROSS-ENTROPY.md)).

## Gradient descent update rules

The bias update uses $\partial C / \partial b = \partial C_0 / \partial b$:

```math
b \rightarrow b - \eta \frac{\partial C}{\partial b} = b - \eta \frac{\partial C_0}{\partial b}
```

Thus,

<div align="center">

| $\displaystyle b \rightarrow b - \eta \frac{\partial C_0}{\partial b}$ |
|:---:|

</div>

The weight update uses $\partial C / \partial w$ with the extra term:

```math
w \rightarrow
w - \eta \left(\frac{\partial C_0}{\partial w} + \frac{\lambda}{n} w\right) =
w - \eta \frac{\partial C_0}{\partial w} - \eta w \frac{\lambda}{n} =
w \left(1 - \eta \frac{\lambda}{n}\right) - \eta \frac{\partial C_0}{\partial w}
```

Thus,

<div align="center">

| $\displaystyle w \rightarrow w \left(1 - \eta \frac{\lambda}{n}\right) - \eta \frac{\partial C_0}{\partial w}$ |
|:---:|

</div>

The factor $1 - \eta\lambda/n$ is slightly less than 1, so before every step
each weight shrinks towards zero (hence "weight decay"). The gradient term
then moves it as usual. A weight stays large only if the gradient of $C_0$
keeps pushing it there.
