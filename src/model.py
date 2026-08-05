import numpy as np
from sigmoid import Sigmoid


class binary_logistic_regression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.losses = []  # To store loss values for plotting
        self.weights_history = []  # To store weights for plotting
        self.bias_history = []  # To store bias for plotting

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iterations):
            self.weights_history.append(self.weights.copy())
            self.bias_history.append(self.bias)
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = Sigmoid.sigmoid(linear_model)
            loss = -np.mean(y * np.log(y_predicted) + (1 - y) * np.log(1 - y_predicted))
            self.losses.append(loss)

            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = Sigmoid.sigmoid(linear_model)
        return np.where(y_predicted >= 0.5, 1, 0)