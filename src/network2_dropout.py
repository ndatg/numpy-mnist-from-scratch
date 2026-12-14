"""A feedforward network of sigmoid neurons with a choice of cost function
and dropout.

Same network as network2.py (cost is a parameter: QuadraticCost or
CrossEntropyCost, L2 regularization), plus dropout on the hidden layers
(Hinton et al., 2012, arXiv:1207.0580). During training each hidden neuron is
switched off with probability dropout on every training example. This is
inverted dropout: the neurons that stay on are divided by q = 1 - dropout, so
the expected input of the next layer is the same as in the full network, and
feedforward, accuracy and total_cost (the test-time network) do not change.
"""
import json
import random

import numpy as np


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
        self.default_weight_initializer()
        self.cost = cost

    def default_weight_initializer(self):
        """Fill weights and biases with random values, the weights made smaller.

        Each weight is divided by sqrt(n_in), where n_in is the number of
        inputs of its neuron. Then the sum z stays small, the sigmoid is not
        saturated, and the neuron learns fast from the start. Biases are not
        divided. This is the default.
        """
        self.weights = [np.random.randn(n_out, n_in)/np.sqrt(n_in)
                        for n_in, n_out in zip(self.sizes[:-1], self.sizes[1:])]
        self.biases = [np.random.randn(n_out, 1)
                       for n_out in self.sizes[1:]]

    def large_weight_initializer(self):
        """Fill weights and biases with random values, mean 0, sd 1.

        The old initialization. With many inputs the sum z gets large, the
        sigmoid is saturated, and the neuron learns slowly at first.
        """
        self.weights = [np.random.randn(n_out, n_in)
                        for n_in, n_out in zip(self.sizes[:-1], self.sizes[1:])]
        self.biases = [np.random.randn(n_out, 1)
                       for n_out in self.sizes[1:]]

    def feedforward(self, a):
        """Pass a column a of shape (sizes[0], 1) through all layers.

        Returns the output layer activations, shape (sizes[-1], 1).
        """
        for w, b in zip(self.weights, self.biases):
            a = sigmoid(w @ a + b)
        return a

    def SGD(self, training_data, epochs, mini_batch_size, eta,
            lmbda=0.0,
            dropout=0.0,
            evaluation_data=None,
            monitor_training_cost=False,
            monitor_training_accuracy=False,
            monitor_evaluation_cost=False,
            monitor_evaluation_accuracy=False,
            early_stopping_n=0):
        """Train with mini-batch stochastic gradient descent.

        training_data: list of (x, y) pairs, y one-hot (10, 1). A shallow copy
        is shuffled each epoch, so the caller's list keeps its order.
        Each epoch: shuffle, cut into mini-batches, one update_mini_batch per
        batch (eta = learning rate).
        lmbda: L2 regularization parameter, 0.0 means no regularization.
        It is passed to update_mini_batch together with n = len(training_data),
        the size of the whole training set, not of a mini-batch.
        dropout: probability of switching off each hidden neuron on each
        training example, e.g. 0.5. 0.0 means no dropout, and then training
        is exactly the same as in network2.py. Only training uses it. The
        monitor_* numbers are computed with the full network.
        evaluation_data: validation or test pairs, y an int label.
        After every epoch, each monitor_* flag that is on computes one number
        (cost or number of correct answers) on its data set, prints it and
        appends it to its list (slower, but shows overfitting).
        early_stopping_n: stop when the accuracy on evaluation_data has not
        improved for this many epochs in a row, 0 means no early stopping.
        Needs evaluation_data, pass validation data, not test data.
        Returns (evaluation_cost, evaluation_accuracy, training_cost,
        training_accuracy), one value per epoch, empty if not monitored.
        After early stopping the lists are shorter than epochs.
        """
        training_data = list(training_data)
        training_data_len = len(training_data)

        if evaluation_data:
            evaluation_data = list(evaluation_data)
            evaluation_data_len = len(evaluation_data)

        training_cost, training_accuracy = [], []
        evaluation_cost, evaluation_accuracy = [], []

        if early_stopping_n > 0 and not evaluation_data:
            raise ValueError("early_stopping_n > 0 requires evaluation_data")

        best_accuracy = 0
        epochs_without_improvement = 0

        for epoch in range(epochs):
            random.shuffle(training_data)
            for i in range(0, training_data_len, mini_batch_size):
                self.update_mini_batch(training_data[i:i + mini_batch_size], eta,
                                       lmbda, training_data_len, dropout)
            print(f"Epoch {epoch} is complete")
            if monitor_training_cost:
                cost = self.total_cost(training_data, lmbda)
                training_cost.append(cost)
                print(f"Cost on training data: {cost}")
            if monitor_training_accuracy:
                accuracy = self.accuracy(training_data, convert=True)
                training_accuracy.append(accuracy)
                print(f"Accuracy on training data: {accuracy} / {training_data_len}")
            if evaluation_data and monitor_evaluation_cost:
                cost = self.total_cost(evaluation_data, lmbda, convert=True)
                evaluation_cost.append(cost)
                print(f"Cost on evaluation data: {cost}")
            if evaluation_data and (monitor_evaluation_accuracy or early_stopping_n > 0):
                accuracy = self.accuracy(evaluation_data)
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if monitor_evaluation_accuracy:
                    evaluation_accuracy.append(accuracy)
                    print(f"Accuracy on evaluation data: {accuracy} / {evaluation_data_len}")
                if early_stopping_n > 0 and epochs_without_improvement >= early_stopping_n:
                    print(f"Early stopping at epoch {epoch}: no improvement in "
                          f"{early_stopping_n} epochs, best {best_accuracy} / {evaluation_data_len}")
                    break
        return evaluation_cost, evaluation_accuracy, \
               training_cost, training_accuracy

    def update_mini_batch(self, batch, eta, lmbda, n, dropout=0.0):
        """One gradient descent step on a mini-batch of (x, y) pairs.

        Sums the backprop gradients of all pairs into nabla_b / nabla_w
        (array + array per layer, never list + list), then moves every
        weight and bias against the average: b -> b - eta/len(batch) * nabla_b.
        L2 regularization adds (lmbda/n) * w to the weight gradient, so the
        weights first shrink (weight decay), the biases do not:
        w -> (1 - eta*lmbda/n) * w - eta/len(batch) * nabla_w,
        n = size of the whole training set.
        dropout is passed to backprop, which draws a new mask for every pair.
        New lists are assigned to self.weights / self.biases.
        """
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        factor = eta / len(batch)

        for x, y in batch:
            delta_b, delta_w = self.backprop(x, y, dropout)

            nabla_b = [acc+d for acc, d in zip(nabla_b, delta_b)]
            nabla_w = [acc+d for acc, d in zip(nabla_w, delta_w)]

        self.weights = [(1 - eta * lmbda / n) * w - factor * nw for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - factor * nb for b, nb in zip(self.biases, nabla_b)]

    def backprop(self, x, y, dropout=0.0):
        """Return (nabla_b, nabla_w): the gradient of C_x for one pair (x, y).

        x is a (sizes[0], 1) input column, y a one-hot (sizes[-1], 1) column;
        update_mini_batch calls this once per pair. The forward pass stores
        every z and activation; the backward pass goes from the last layer to
        the first with BP1-BP4 (Nielsen, ch. 2). BP1 comes from self.cost.delta,
        BP2-BP4 do not depend on the cost. Both lists have the same shapes as
        self.biases / self.weights. Weights are not changed here.

        Dropout (only if dropout > 0, only on hidden layers): in the forward
        pass each hidden activation is multiplied by a random 0/1 mask m
        (1 with probability q = 1 - dropout) and divided by q, a = sigma(z) * m / q.
        The masks are kept in masks, aligned with zs (None for the output layer
        and when dropout is 0.0). In the backward pass BP2 gets the same factor
        m / q, the derivative of a with respect to z. So a switched-off neuron
        gets a zero error: no gradient for its bias and incoming weights, and,
        because its masked activation is 0, none for its outgoing weights.
        """
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        q = 1 - dropout
        activations, zs, masks = [x], [], []

        # forward pass
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = np.dot(w, activations[-1]) + b
            a = sigmoid(z)
            # apply dropout mask only for hidden layers
            if dropout > 0 and i < len(self.weights) - 1:
                m = np.random.rand(*a.shape) < q
                a = a * m / q
                masks.append(m)
            else:
                masks.append(None)
            activations.append(a)
            zs.append(z)

        # backward pass
        delta = (self.cost).delta(zs[-1], activations[-1], y) # BP1
        nabla_b[-1] = delta * 1 # BP3
        nabla_w[-1] = np.dot(delta, activations[-2].T) # BP4

        for l in range(2, self.num_layers):
            delta = np.dot(self.weights[-l+1].T, delta) * sigmoid_derivative(zs[-l]) # BP2
            # dropout
            if masks[-l] is not None:
                delta = delta * masks[-l] / q
            nabla_b[-l] = delta * 1 # BP3
            nabla_w[-l] = np.dot(delta, activations[-l-1].T) # BP4

        return (nabla_b, nabla_w)

    def total_cost(self, data, lmbda, convert=False):
        """Return the average cost over all (x, y) pairs in data.

        cost.fn needs y one-hot (10, 1), like the output a.
        convert=False: training data, y is already one-hot.
        convert=True: validation or test data, y is an int label, so it is
        turned into a one-hot column first.
        Adds the L2 term lmbda/(2n) * (sum of all squared weights), with
        n = len(data) as in Nielsen, so the cost shown is the one minimized.
        """
        cost = 0.0
        data_len = len(data)
        for x, y in data:
            a = self.feedforward(x)
            if convert:
                y = convert_to_vector(y)
            cost += (self.cost).fn(a, y) / data_len
        cost += 0.5 * (lmbda / data_len) * sum(np.linalg.norm(w)**2 for w in self.weights) # L2
        return cost

    def accuracy(self, data, convert=False):
        """Return how many (x, y) pairs the network classifies correctly.

        The network's answer is the index of the brightest output neuron
        (argmax), compared with the digit in y.
        convert=False: validation or test data, y is already an int label.
        convert=True: training data, y is one-hot, so the digit is argmax(y).
        convert means the opposite in total_cost: the cost needs y one-hot,
        the comparison here needs y as an int, so each method converts only
        the data that is not in its form yet.
        """
        counter = 0
        for x, y in data:
            predicted_y = np.argmax(self.feedforward(x))
            if convert:
                y = np.argmax(y)
            if predicted_y == y:
                counter += 1
        return counter

    def save(self, filename):
        """Save the network to a JSON file: sizes, weights, biases and cost.

        numpy arrays are not JSON, so they are saved as nested lists, and
        the cost class is saved by its name.
        """
        data = {
            "sizes": self.sizes,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "cost": self.cost.__name__,
        }
        with open(filename, "w") as f:
            json.dump(data, f)


COSTS = {"QuadraticCost": QuadraticCost, "CrossEntropyCost": CrossEntropyCost}


def load(filename):
    """Load a network saved by Network.save and return it.

    The cost name is looked up in COSTS, so the file can only name one of
    the two cost classes. Weights and biases become numpy arrays again.
    """
    with open(filename) as f:
        data = json.load(f)
    net = Network(data["sizes"], cost=COSTS[data["cost"]])
    net.weights = [np.array(w) for w in data["weights"]]
    net.biases = [np.array(b) for b in data["biases"]]
    return net


def convert_to_vector(y):
    """Return a one-hot (10, 1) column with 1.0 at index y (digit y)."""
    res = np.zeros((10, 1))
    res[y] = 1.0
    return res


def sigmoid(z):
    """Elementwise 1 / (1 + e^-z); works on numbers and numpy arrays."""
    return 1/(1 + np.exp(-z))


def sigmoid_derivative(z):
    """Elementwise sigma'(z) = sigma(z) * (1 - sigma(z)); used by backprop."""
    return sigmoid(z)*(1 - sigmoid(z))

