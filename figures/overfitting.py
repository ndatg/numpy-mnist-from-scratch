"""
overfitting
~~~~~~~~~~~

Plot graphs to illustrate the problem of overfitting.

Adapted from Michael Nielsen's fig/overfitting.py for this repository:
https://github.com/mnielsen/neural-networks-and-deep-learning/blob/72db53d750f571bef8804de4a52224e44dcab3a1/fig/overfitting.py

Changes from the original:
- Python 3, command-line arguments instead of raw_input;
- data from our MNISTLoader, paths built from this file's location,
  so the script runs from any directory;
- plots are saved as PNG files next to the results file instead of
  plt.show(), so no display is needed;
- lmbda is a stub: network2.SGD has no L2 regularization yet, so only
  lmbda = 0.0 is accepted;
- the overlay plot picks its y range from the data (the original fixed
  it to 90-100%, which hides an unregularized run at ~82%).

Usage, from any directory, with .venv active:

    python figures/overfitting.py results.json 400
    python figures/overfitting.py results.json 400 --plot-only
"""

# Standard library
import argparse
import json
import os
import random
import sys

# Paths: this file is in figures/, the code in src/, the data in data/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "data", "mnist.pkl.gz")

# My library
from mnist_loader import MNISTLoader
import network2

# Third-party libraries
import matplotlib
matplotlib.use("Agg")    # draw into files, no window
import matplotlib.pyplot as plt
import numpy as np


def main(filename, num_epochs,
         training_cost_xmin=200,
         test_accuracy_xmin=200,
         test_cost_xmin=0,
         training_accuracy_xmin=0,
         training_set_size=1000,
         lmbda=0.0):
    """``filename`` is the name of the file where the results will be
    stored.  ``num_epochs`` is the number of epochs to train for.
    ``training_set_size`` is the number of images to train on.
    ``lmbda`` is the regularization parameter (a stub for now, must be
    0.0).  The other parameters set the epochs at which to start
    plotting on the x axis.
    """
    run_network(filename, num_epochs, training_set_size, lmbda)
    make_plots(filename, num_epochs,
               training_cost_xmin,
               test_accuracy_xmin,
               test_cost_xmin,
               training_accuracy_xmin,
               training_set_size)


def run_network(filename, num_epochs, training_set_size=1000, lmbda=0.0):
    """Train the network for ``num_epochs`` on ``training_set_size``
    images, and store the results in ``filename``.  Those results can
    later be used by ``make_plots``.  Note that the results are stored
    to disk in large part because it's convenient not to have to
    ``run_network`` each time we want to make a plot (it's slow).
    """
    if lmbda != 0.0:
        raise NotImplementedError(
            "network2.SGD has no L2 regularization yet, use lmbda=0.0")
    # Make results more easily reproducible
    random.seed(12345678)
    np.random.seed(12345678)
    training_data, validation_data, test_data = \
        MNISTLoader(path=DATA).prepare_data()
    net = network2.Network([784, 30, 10], cost=network2.CrossEntropyCost)
    net.large_weight_initializer()
    test_cost, test_accuracy, training_cost, training_accuracy \
        = net.SGD(training_data[:training_set_size], num_epochs, 10, 0.5,
                  evaluation_data=test_data,
                  monitor_evaluation_cost=True,
                  monitor_evaluation_accuracy=True,
                  monitor_training_cost=True,
                  monitor_training_accuracy=True)
    with open(filename, "w") as f:
        json.dump([test_cost, test_accuracy, training_cost, training_accuracy], f)


def make_plots(filename, num_epochs,
               training_cost_xmin=200,
               test_accuracy_xmin=200,
               test_cost_xmin=0,
               training_accuracy_xmin=0,
               training_set_size=1000):
    """Load the results from ``filename``, and generate the corresponding
    plots, saved as PNG files next to ``filename``."""
    with open(filename, "r") as f:
        test_cost, test_accuracy, training_cost, training_accuracy \
            = json.load(f)
    prefix = os.path.splitext(filename)[0]
    plot_training_cost(training_cost, num_epochs, training_cost_xmin, prefix)
    plot_test_accuracy(test_accuracy, num_epochs, test_accuracy_xmin, prefix)
    plot_test_cost(test_cost, num_epochs, test_cost_xmin, prefix)
    plot_training_accuracy(training_accuracy, num_epochs,
                           training_accuracy_xmin, training_set_size, prefix)
    plot_overlay(test_accuracy, training_accuracy, num_epochs,
                 min(test_accuracy_xmin, training_accuracy_xmin),
                 training_set_size, prefix)


def save(fig, prefix, name):
    """Save the figure as <prefix>-<name>.png and close it."""
    path = f"{prefix}-{name}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_training_cost(training_cost, num_epochs, training_cost_xmin, prefix):
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(np.arange(training_cost_xmin, num_epochs),
            training_cost[training_cost_xmin:num_epochs],
            color='#2A6EA6')
    ax.set_xlim([training_cost_xmin, num_epochs])
    ax.grid(True)
    ax.set_xlabel('Epoch')
    ax.set_title('Cost on the training data')
    save(fig, prefix, "training-cost")


def plot_test_accuracy(test_accuracy, num_epochs, test_accuracy_xmin, prefix):
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(np.arange(test_accuracy_xmin, num_epochs),
            [accuracy/100.0
             for accuracy in test_accuracy[test_accuracy_xmin:num_epochs]],
            color='#2A6EA6')
    ax.set_xlim([test_accuracy_xmin, num_epochs])
    ax.grid(True)
    ax.set_xlabel('Epoch')
    ax.set_title('Accuracy (%) on the test data')
    save(fig, prefix, "test-accuracy")


def plot_test_cost(test_cost, num_epochs, test_cost_xmin, prefix):
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(np.arange(test_cost_xmin, num_epochs),
            test_cost[test_cost_xmin:num_epochs],
            color='#2A6EA6')
    ax.set_xlim([test_cost_xmin, num_epochs])
    ax.grid(True)
    ax.set_xlabel('Epoch')
    ax.set_title('Cost on the test data')
    save(fig, prefix, "test-cost")


def plot_training_accuracy(training_accuracy, num_epochs,
                           training_accuracy_xmin, training_set_size, prefix):
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(np.arange(training_accuracy_xmin, num_epochs),
            [accuracy*100.0/training_set_size
             for accuracy in training_accuracy[training_accuracy_xmin:num_epochs]],
            color='#2A6EA6')
    ax.set_xlim([training_accuracy_xmin, num_epochs])
    ax.grid(True)
    ax.set_xlabel('Epoch')
    ax.set_title('Accuracy (%) on the training data')
    save(fig, prefix, "training-accuracy")


def plot_overlay(test_accuracy, training_accuracy, num_epochs, xmin,
                 training_set_size, prefix):
    test = [accuracy/100.0 for accuracy in test_accuracy[xmin:num_epochs]]
    training = [accuracy*100.0/training_set_size
                for accuracy in training_accuracy[xmin:num_epochs]]
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(np.arange(xmin, num_epochs), test,
            color='#2A6EA6',
            label="Accuracy on the test data")
    ax.plot(np.arange(xmin, num_epochs), training,
            color='#FFA933',
            label="Accuracy on the training data")
    ax.grid(True)
    ax.set_xlim([xmin, num_epochs])
    ax.set_xlabel('Epoch')
    ax.set_ylim([max(0, min(test + training) - 2), 100.5])
    plt.legend(loc="lower right")
    save(fig, prefix, "overlay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train on a small training set and plot overfitting.")
    parser.add_argument("filename", help="JSON file for the results")
    parser.add_argument("num_epochs", type=int,
                        help="number of epochs to run for (suggest 400)")
    parser.add_argument("--training-cost-xmin", type=int, default=200)
    parser.add_argument("--test-accuracy-xmin", type=int, default=200)
    parser.add_argument("--test-cost-xmin", type=int, default=0)
    parser.add_argument("--training-accuracy-xmin", type=int, default=0)
    parser.add_argument("--training-set-size", type=int, default=1000)
    parser.add_argument("--lmbda", type=float, default=0.0,
                        help="regularization parameter (stub, must be 0.0)")
    parser.add_argument("--plot-only", action="store_true",
                        help="skip training, plot an existing results file")
    args = parser.parse_args()
    if not args.plot_only:
        run_network(args.filename, args.num_epochs,
                    args.training_set_size, args.lmbda)
    make_plots(args.filename, args.num_epochs,
               args.training_cost_xmin,
               args.test_accuracy_xmin,
               args.test_cost_xmin,
               args.training_accuracy_xmin,
               args.training_set_size)
