# Dropout

**Goal.** Show what dropout changes in the forward pass, in backpropagation
and at test time. Unlike L1 and L2
([L1-REGULARIZATION.md](L1-REGULARIZATION.md),
[L2-REGULARIZATION.md](L2-REGULARIZATION.md)), it adds no penalty to the
cost.

## The idea

On every training example each hidden neuron is switched off (outputs 0)
with probability $p$, independently of the others. Output neurons are never
switched off. Inputs can be dropped too (the original paper drops 20% of
them in some experiments). This project drops only hidden neurons.

Each example therefore trains a different thinned network. With $N$ hidden
neurons there are $2^N$ of them, all sharing the same weights and biases.
A neuron cannot rely on specific other neurons being present, so it learns
features that are useful on their own. This reduces overfitting.

## The forward pass

Let $q = 1 - p$. For each hidden layer $l$ and each training example a new
mask $m^l$ is drawn:

```math
m^l_j =
\begin{cases}
1, & \text{with probability } q \\
0, & \text{with probability } p
\end{cases}
```

```math
z^l = w^l a^{l-1} + b^l
```

<div align="center">

| $\displaystyle a^l = \frac{\sigma\left(z^l\right) \odot m^l}{q}$ |
|:---:|

</div>

where $\odot$ is the elementwise product. The division by $q$ keeps the
expected activation equal to the activation without dropout:

```math
\mathbb{E}\left[a^l_j\right] = \frac{\sigma\left(z^l_j\right) \cdot q}{q} = \sigma\left(z^l_j\right)
```

This variant is called inverted dropout.

## Backpropagation

Now $\partial a^l / \partial z^l = \sigma'(z^l) \odot m^l / q$, so BP2
becomes

```math
\delta^l = \left(\left(w^{l+1}\right)^T \delta^{l+1}\right) \odot \sigma'\left(z^l\right) \odot \frac{m^l}{q}
```

BP1 does not change (the output layer is not dropped), BP3 and BP4 do not
change. For a dropped neuron $j$:

- $\delta^l_j = 0$, so its bias and incoming weights get no gradient.
- $a^l_j = 0$, so its outgoing weights get no gradient.

## Test time

No mask, the full network is used as trained:

```math
a^l = \sigma\left(z^l\right)
```

It approximates the average of the $2^N$ thinned networks. The original
paper (Hinton et al., 2012) uses $p = 0.5$ without the division by $q$ and
halves the outgoing weights of every hidden neuron at test time instead. For
one hidden layer with a softmax output this gives exactly the normalized
geometric mean of the $2^N$ thinned networks, for more layers an
approximation.
