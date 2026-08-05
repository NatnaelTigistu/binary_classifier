from sklearn.datasets import load_breast_cancer
import numpy as np

class Data:
    def __init__(self):
        self.data = load_breast_cancer()
        self.X = self.data.data
        self.y = self.data.target


    def split_data(self, test_size=0.2, random_state=42):
        np.random.seed(random_state)
        indices = np.arange(self.X.shape[0])
        np.random.shuffle(indices)

        test_size = int(test_size * self.X.shape[0])
        test_indices = indices[:test_size]
        train_indices = indices[test_size:]

        X_train, X_test = self.X[train_indices], self.X[test_indices]
        y_train, y_test = self.y[train_indices], self.y[test_indices]

        return X_train, X_test, y_train, y_test
    
    def reshape_data(self):
        # Reshape to make it suitable for binary classification
        self.X = self.X.reshape(self.X.shape[0], -1)

    def standardize_data(self):
        # Standardize the data to have mean 0 and variance 1
        _std = np.std(self.X, axis=0)
        if _std.any() == 0: 
            raise ValueError("Standard deviation is zero for one or more features, cannot standardize.")
        self.X = (self.X - np.mean(self.X, axis=0)) / _std

    def load_data(self):
        self.reshape_data()
        self.standardize_data()
        X_train, X_test, y_train, y_test = self.split_data()
        return X_train, y_train, X_test, y_test
'''
def main():
    data = Data()
    X, y = data.load_data()
    print("Data loaded successfully.")
    print(f"Shape of X: {X.shape}")
    print(f"Shape of y: {y.shape}")

if __name__ == "__main__":
    main()
'''