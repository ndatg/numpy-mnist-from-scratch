# L1 regularization

**Goal.** Show how gradient descent must change the weights and biases to
apply L1 regularization, and how it differs from L2
([L2-REGULARIZATION.md](L2-REGULARIZATION.md)). We add a penalty on the
absolute values of the weights to the cost, take the partial derivatives
with respect to a weight and a bias, and put them into the update rules.
Backpropagation itself does not change.

## The regularized cost

The L1-regularized cost is

```math
C = C_0 + \frac{\lambda}{n} \sum_w |w|,
```

where $C_0$ is the original, unregularized cost (for example, the
cross-entropy), the sum runs over all weights in the network, $n$ is the
size of the training set and $\lambda > 0$ is the regularization parameter.
As with L2, the biases are not in the penalty.

The only change from L2 is the penalty: $|w|$ instead of $w^2$, and
$\lambda/n$ instead of $\lambda/2n$. The $1/2$ in L2 is there to cancel the
2 from the derivative of $w^2$. The derivative of $|w|$ has no such factor,
so L1 does not need it.

## Partial derivatives

The derivative of $|w|$ is the sign of $w$:

```math
\frac{d\,|w|}{dw} = \mathrm{sgn}(w) =
\begin{cases}
+1, & w > 0 \\
-1, & w < 0
\end{cases}
```

So the penalty adds a term to the derivative with respect to a weight:

```math
\frac{\partial C}{\partial w} = \frac{\partial C_0}{\partial w} + \frac{\lambda}{n} \mathrm{sgn}(w)
```

**The case $w = 0$.** At $w = 0$, $|w|$ has a corner and no derivative. The
graph of $\mathrm{sgn}(w)$ jumps from $-1$ to $+1$ there, and the point
$w = 0$ itself is missing (a punctured point). So at $w = 0$ the penalty term
cannot be used, and only the gradient of $C_0$ updates the weight.

<div align="center">

![|w| and its derivative sgn(w), undefined at w = 0](../figures/abs-derivative.svg)

</div>

The V of $|w|$ has slope $-1$ on the left and $+1$ on the right, and these
slopes are the two branches of $\mathrm{sgn}(w)$. At the corner the
slope jumps, so the open circles mark that $w = 0$ belongs to neither branch.
For $w = 0$ the update is

```math
w = 0: \quad w' = w - \eta \frac{\partial C_0}{\partial w}
```

This is the same as setting $\mathrm{sgn}(0) = 0$, the usual
convention. A weight that is exactly zero gets no push from the penalty. It
is also what `np.sign(0)` returns, so the code needs no special case.

The penalty does not contain the biases, so the derivative with respect to a
bias does not change:

```math
\frac{\partial C}{\partial b} = \frac{\partial C_0}{\partial b}
```

$\partial C_0 / \partial w$ and $\partial C_0 / \partial b$ are computed by
backpropagation exactly as before (BP1–BP4 in
[BACKPROP-CROSS-ENTROPY.md](BACKPROP-CROSS-ENTROPY.md)).

## Gradient descent update rules

The bias update is the same as without regularization:

<div align="center">

| $\displaystyle b \rightarrow b - \eta \frac{\partial C_0}{\partial b}$ |
|:---:|

</div>

The weight update uses $\partial C / \partial w$ with the extra term:

```math
w \rightarrow
w - \eta \left(\frac{\partial C_0}{\partial w} + \frac{\lambda}{n} \mathrm{sgn}(w)\right) =
w - \frac{\eta \lambda}{n} \mathrm{sgn}(w) - \eta \frac{\partial C_0}{\partial w}
```

Thus,

<div align="center">

| $\displaystyle w \rightarrow w' = w - \frac{\eta \lambda}{n} \mathrm{sgn}(w) - \eta \frac{\partial C_0}{\partial w}$ |
|:---:|

</div>

Before the gradient term moves it, each weight is pulled towards zero by the
same fixed amount $\eta\lambda/n$, whatever its size.

## L1 versus L2

Both penalties push the weights towards zero. To see the difference in $w$,
write the L2 update without factoring out $w$, so that the two rules line up
term by term:

```math
\begin{aligned}
\text{L1:}\quad w' &= w - \frac{\eta \lambda}{n} \mathrm{sgn}(w) - \eta \frac{\partial C_0}{\partial w} \\
\text{L2:}\quad w' &= w - \frac{\eta \lambda}{n} \, w - \eta \frac{\partial C_0}{\partial w}
\end{aligned}
```

The only difference is the middle term, the pull towards zero: L1 multiplies
$\eta\lambda/n$ by $\mathrm{sgn}(w)$, which is $\pm 1$, and L2 by $w$
itself. The gradient term is the same.

In other words, L2 corrects a weight in proportion to the weight itself,
while L1 corrects it by a fixed amount $\eta\lambda/n$. That amount is set
by the learning rate $\eta$, the regularization parameter $\lambda$ and the
training set size $n$, not by the weight. The weight only decides the
direction, through $\mathrm{sgn}(w)$. In full:

<div align="center">

| | L1 | L2 |
|:---|:---:|:---:|
| penalty | $\displaystyle \frac{\lambda}{n} \sum_w \lvert w \rvert$ | $\displaystyle \frac{\lambda}{2n} \sum_w w^2$ |
| extra term in $\partial C / \partial w$ | $\displaystyle \frac{\lambda}{n} \mathrm{sgn}(w)$ | $\displaystyle \frac{\lambda}{n} w$ |
| weight update | $\displaystyle w - \frac{\eta \lambda}{n} \mathrm{sgn}(w) - \eta \frac{\partial C_0}{\partial w}$ | $\displaystyle w \left(1 - \frac{\eta \lambda}{n}\right) - \eta \frac{\partial C_0}{\partial w}$ |
| shrink per step | $\displaystyle \frac{\eta \lambda}{n}$, constant | $\displaystyle \frac{\eta \lambda}{n} \lvert w \rvert$, proportional to $\lvert w \rvert$ |

</div>

- **L2 shrinks a weight by a fraction of itself.** A large weight loses a
  lot, a small weight loses almost nothing, so small weights never quite
  reach zero.
- **L1 shrinks every weight by the same amount.** For $|w| > 1$ that is less
  than L2, so large weights survive L1 more easily. For $|w| < 1$ it is
  more than L2, so small weights are driven all the way to zero.
- **The result.** L2 spreads the weights out: many small weights. L1 keeps a
  few important connections large and sets the rest to zero or close to it
  (a sparse network).

One practical detail: if $|w| < \eta\lambda/n$, the L1 step is larger than
the weight and pushes it past zero to the other sign, and on the next step
back again. The plain update rule above allows this. Implementations that
want exact zeros clip the weight at zero instead of letting it cross.
