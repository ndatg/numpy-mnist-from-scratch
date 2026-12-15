"""A feedforward network with a choice of cost function (Nielsen, ch. 3).

Same network as network.py, but the cost is a parameter: QuadraticCost,
CrossEntropyCost or LogLikelihoodCost. The hidden layers are always sigmoid.
The cost class sets the output layer activation (sigmoid, or softmax for
LogLikelihoodCost) and the output error (BP1). BP2-BP4 do not depend on it.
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

    @staticmethod
    def output_activation(z):
        """Return a = sigma(z) for the output layer column z.

        delta is derived for a sigmoid output layer, so the two are kept
        together in the cost class.
        """
        return sigmoid(z)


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

    @staticmethod
    def output_activation(z):
        """Return a = sigma(z) for the output layer column z.

        delta = a - y holds only for a sigmoid output layer, so the two are
        kept together in the cost class.
        """
        return sigmoid(z)


class LogLikelihoodCost(object):
    """C = -ln(a_y), y the correct digit: only its output neuron counts."""

    @staticmethod
    def fn(a, y):
        """Return the cost of one example: a is the output column, y one-hot.

        argmax(y) is the index of the correct digit, so a_y is its output.
        nan_to_num turns -ln(0) = inf into a large finite number.
        """
        return np.sum(np.nan_to_num(-1*np.log(a[np.argmax(y)])))

    @staticmethod
    def delta(z, a, y):
        """Return the output error delta^L = a - y (BP1).

        Holds only for a softmax output layer. dC/da_y = -1/a_y and
        da_y/dz_j = a_y * ([j == y] - a_j), so a_y cancels and
        delta_j = a_j - y_j for every j, the correct digit and the others.
        z is not used, it is kept so that all costs have the same signature.
        """
        return (a-y)

    @staticmethod
    def output_activation(z):
        """Return a = softmax(z) for the output layer column z.

        The outputs are positive and sum to 1, one probability per digit.
        delta = a - y holds only for this output layer, so the two are kept
        together in the cost class.
        """
        return softmax(z)


class Network:
    """Fully connected network: weights and biases for every non-input layer."""

    def __init__(self, sizes, cost=CrossEntropyCost):
        """Create random weights and biases for layer sizes, e.g. [784, 30, 10].

        weights[i] has shape (n_out, n_in): one row per neuron of the next layer.
        biases[i] has shape (n_out, 1). The input layer has no biases.
        cost is a class, not an instance: QuadraticCost, CrossEntropyCost
        or LogLikelihoodCost. It also sets the output layer activation.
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

        The hidden layers are sigmoid, the output layer uses
        self.cost.output_activation (sigmoid or softmax).
        Returns the output layer activations, shape (sizes[-1], 1).
        """
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            a = sigmoid(w @ a + b)

        a = (self.cost).output_activation(
            self.weights[-1] @ a + self.biases[-1])

        return a

    def SGD(self, training_data, epochs, mini_batch_size, eta,
            lmbda=0.0,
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
                self.update_mini_batch(training_data[i:i + mini_batch_size], eta, lmbda, training_data_len)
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

    def update_mini_batch(self, batch, eta, lmbda, n):
        """One gradient descent step on a mini-batch of (x, y) pairs.

        Sums the backprop gradients of all pairs into nabla_b / nabla_w
        (array + array per layer, never list + list), then moves every
        weight and bias against the average: b -> b - eta/len(batch) * nabla_b.
        L2 regularization adds (lmbda/n) * w to the weight gradient, so the
        weights first shrink (weight decay), the biases do not:
        w -> (1 - eta*lmbda/n) * w - eta/len(batch) * nabla_w,
        n = size of the whole training set.
        New lists are assigned to self.weights / self.biases.
        """
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        factor = eta / len(batch)

        for x, y in batch:
            delta_b, delta_w = self.backprop(x, y)

            nabla_b = [acc+d for acc, d in zip(nabla_b, delta_b)]
            nabla_w = [acc+d for acc, d in zip(nabla_w, delta_w)]

        self.weights = [(1 - eta * lmbda / n) * w - factor * nw for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - factor * nb for b, nb in zip(self.biases, nabla_b)]

    def backprop(self, x, y):
        """Return (nabla_b, nabla_w): the gradient of C_x for one pair (x, y).

        x is a (sizes[0], 1) input column, y a one-hot (sizes[-1], 1) column;
        update_mini_batch calls this once per pair. The forward pass stores
        every z and activation, the same way as feedforward: sigmoid hidden
        layers, self.cost.output_activation for the output layer. So BP1
        gets the output its delta is derived for, and BP2 can use sigma'(z)
        for every hidden layer. The backward pass goes from the last layer
        to the first with BP1-BP4 (Nielsen, ch. 2). BP1 comes from
        self.cost.delta, BP2-BP4 do not depend on the cost. Both lists have
        the same shapes as self.biases / self.weights. Weights are not
        changed here.
        """
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]

        activations, zs = [x], []

        # forward pass
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = np.dot(w, activations[-1]) + b
            activations.append(sigmoid(z))
            zs.append(z)

        z = np.dot(self.weights[-1], activations[-1]) + self.biases[-1]
        activations.append((self.cost).output_activation(z))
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


COSTS = {
    "QuadraticCost": QuadraticCost,
    "CrossEntropyCost": CrossEntropyCost,
    "LogLikelihoodCost": LogLikelihoodCost
}


def load(filename):
    """Load a network saved by Network.save and return it.

    The cost name is looked up in COSTS, so the file can only name one of
    the three cost classes. Weights and biases become numpy arrays again.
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


def softmax(z):
    """Return e^z / sum(e^z) for a column z: positive, the sum is 1.

    max(z) is subtracted first. The factor e^-max cancels in the fraction,
    so the result is the same, but the largest exponent is e^0 = 1:
    exp cannot overflow to inf, and the sum is at least 1, never 0.
    """
    e_z = np.exp(z - np.max(z))
    return e_z/np.sum(e_z)
