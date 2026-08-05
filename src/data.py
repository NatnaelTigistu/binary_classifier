from sklearn.datasets import load_breast_cancer
import numpy as np

class Data:
    def __init__(self):
        self.data = load_breast_cancer()
        self.X = self.data.data
        self.y = self.data.target

    def reshape_data(self):
        # Reshape the data to use a single feature vector per sample which is mean radius.
        self.X = np.reshape(self.X[:, 0], (-1, 1))  # Reshape to (n_samples, 1) using the first feature (mean radius)

    def standardize_data(self):
        # Standardize the data to have mean 0 and variance 1
        _std = np.std(self.X, axis=0)
        if _std == 0: 
            raise ValueError("Standard deviation is zero for one or more features, cannot standardize.")
        self.X = (self.X - np.mean(self.X, axis=0)) / _std

    def load_data(self):
        self.reshape_data()
        self.standardize_data()
        return self.X, self.y
