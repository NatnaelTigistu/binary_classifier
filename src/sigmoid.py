import numpy as np

class Sigmoid:
    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def sigmoid_derivative(z):
        s = Sigmoid.sigmoid(z)
        return s * (1 - s)