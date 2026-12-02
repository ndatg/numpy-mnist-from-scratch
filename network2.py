"""A feedforward network of sigmoid neurons with a choice of cost function.

Same network as network.py, but the cost is a parameter: QuadraticCost or
CrossEntropyCost (Nielsen, ch. 3). Only the output error (BP1) depends on it.
"""
import numpy as np
import random


class QuadraticCost(object):
    """C = 1/2 * ||a - y||^2, the cost of network.py."""

    @staticmethod
    def fn(a, y):
        """Return the cost of one example: a is the output column, y one-hot."""
        return 0.5*np.linalg.norm(a-y)**2

    @staticmethod
    def delta(z, a, y):
        """Return the output error delta^L = (a - y) * sigma'(z) (BP1).

        z and a are the weighted input and activation of the output layer,
        y the one-hot target, all (sizes[-1], 1) columns. sigma'(z) is close
        to zero for a saturated neuron, so it learns slowly even when wrong.
        """
        return (a-y) * sigmoid_derivative(z)


class CrossEntropyCost(object):
    """C = -sum(y * ln(a) + (1 - y) * ln(1 - a)) over the output neurons."""

    @staticmethod
    def fn(a, y):
        """Return the cost of one example: a is the output column, y one-hot.

        nan_to_num turns 0 * log(0) = nan into 0 when a and y are both 0 or 1.
        """
        return np.sum(np.nan_to_num(-y*np.log(a)-(1-y)*np.log(1-a)))

    @staticmethod
    def delta(z, a, y):
        """Return the output error delta^L = a - y (BP1).

        sigma'(z) cancels against dC/da, so z is not used. It is kept so that
        both costs have the same signature and backprop can call either one.
        """
        return (a-y)


class Network:
    """Fully connected network: weights and biases for every non-input layer."""

    def __init__(self, sizes, cost=CrossEntropyCost):
        """Create random weights and biases for layer sizes, e.g. [784, 30, 10].

        weights[i] has shape (n_out, n_in): one row per neuron of the next layer.
        biases[i] has shape (n_out, 1). The input layer has no biases.
        cost is a class, not an instance: CrossEntropyCost or QuadraticCost.
        """
        self.sizes = sizes
        self.num_layers = len(sizes)
        self.large_weight_initializer()
        self.cost = cost


    def large_weight_initializer(self):
        """Fill weights and biases with standard normal values, mean 0, sd 1.

        Starts from empty lists, so calling it again re-creates the weights
        instead of appending to the old ones.
        """
        self.weights = []
        self.biases = []

        for n_in, n_out in zip(self.sizes[:-1], self.sizes[1:]):
            self.weights.append(np.random.randn(n_out, n_in))
            self.biases.append(np.random.randn(n_out, 1))


    def feedforward(self, a):
        """Pass a column a of shape (sizes[0], 1) through all layers.

        Returns the output layer activations, shape (sizes[-1], 1).
        """
        for w, b in zip(self.weights, self.biases):
            a = sigmoid(w @ a + b)
        return a


    def evaluate(self, test_data):
        """Return how many (x, y) pairs the network classifies correctly.

        The answer is the index of the brightest output neuron (argmax).
        y must be an int label, so use test or validation data, not training.
        """
        counter = 0

        for x, y in test_data:
            output = self.feedforward(x)
            output_answer = np.argmax(output)
            if output_answer == y:
                counter += 1

        return counter


    def SGD(self, training_data, epochs, mini_batch_size, eta, test_data=None):
        """Train with mini-batch stochastic gradient descent.

        training_data: list of (x, y) pairs, y one-hot (10, 1). A shallow copy
        is shuffled each epoch, so the caller's list keeps its order.
        Each epoch: shuffle, cut into mini-batches, one update_mini_batch per
        batch (eta = learning rate). If test_data is given, print evaluate()
        after every epoch (slower, but shows whether the net is learning).
        """
        training_data = list(training_data)
        training_data_len = len(training_data)

        for epoch in range(epochs):
            random.shuffle(training_data)
            for i in range(0, training_data_len, mini_batch_size):
                self.update_mini_batch(training_data[i:i + mini_batch_size], eta)
            if test_data is not None:
                print(f"Epoch {epoch}: {self.evaluate(test_data)} / {len(test_data)}")
            else:
                print(f"Epoch {epoch} finished")


    def update_mini_batch(self, batch, eta):
        """One gradient descent step on a mini-batch of (x, y) pairs.

        Sums the backprop gradients of all pairs into nabla_b / nabla_w
        (array + array per layer, never list + list), then moves every
        weight and bias against the average: w -> w - eta/len(batch) * nabla.
        New lists are assigned to self.weights / self.biases.
        """
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        factor = eta / len(batch)

        for x, y in batch:
            delta_b, delta_w = self.backprop(x, y)

            nabla_b = [acc+d for acc, d in zip(nabla_b, delta_b)]
            nabla_w = [acc+d for acc, d in zip(nabla_w, delta_w)]

        self.weights = [w - factor * nw for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - factor * nb for b, nb in zip(self.biases, nabla_b)]


    def backprop(self, x, y):
        """Return (nabla_b, nabla_w): the gradient of C_x for one pair (x, y).

        x is a (sizes[0], 1) input column, y a one-hot (sizes[-1], 1) column;
        update_mini_batch calls this once per pair. The forward pass stores
        every z and activation; the backward pass goes from the last layer to
        the first with BP1-BP4 (Nielsen, ch. 2). BP1 comes from self.cost.delta,
        BP2-BP4 do not depend on the cost. Both lists have the same shapes as
        self.biases / self.weights. Weights are not changed here.
        """
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        activations, zs = [x], []

        # forward pass
        for w, b in zip(self.weights, self.biases):
            z = np.dot(w, activations[-1]) + b
            activations.append(sigmoid(z))
            zs.append(z)

        # backward pass
        delta = (self.cost).delta(zs[-1], activations[-1], y) # BP1
        nabla_b[-1] = delta * 1 # BP3
        nabla_w[-1] = np.dot(delta, activations[-2].T) # BP4

        for l in range(2, self.num_layers):
            delta = np.dot(self.weights[-l+1].T, delta) * sigmoid_derivative(zs[-l]) # BP2
            nabla_b[-l] = delta * 1 # BP3
            nabla_w[-l] = np.dot(delta, activations[-l-1].T) # BP4

        return (nabla_b, nabla_w)


def sigmoid(z):
    """Elementwise 1 / (1 + e^-z); works on numbers and numpy arrays."""
    return 1/(1 + np.exp(-z))

def sigmoid_derivative(z):
    """Elementwise sigma'(z) = sigma(z) * (1 - sigma(z)); used by backprop."""
    return sigmoid(z)*(1 - sigmoid(z))

