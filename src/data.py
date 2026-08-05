from sklearn.datasets import load_breast_cancer
import numpy as np

class Data:
    def __init__(self):
        self.data = load_breast_cancer()
        self.X = self.data.data
        self.y = self.data.target

    def reshape_data(self):
        # Reshape the data to use a multiple feature for visualization purposes
        self.X = self.X[:, :2]  # Use the first two features for visualization


    def load_data(self):
        self.reshape_data()
        return self.X, self.y
