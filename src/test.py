from data import Data
from model import binary_logistic_regression
from plotting import Plotting
import os
import numpy as np

class Test:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.data = Data()
        self.model = binary_logistic_regression(learning_rate, n_iterations)
        self.plotting = Plotting()
        self.X_train, self.y_train, self.X_test, self.y_test = self.data.load_data()
        self.y_pred = None  # Initialize y_pred to None

    def load_model(self, filename='checkpoint/model_weights.npz'):
        if not os.path.exists(filename):
            raise FileNotFoundError(
                f"Saved model not found at {filename}. Run src/train.py first."
            )

        saved_model = np.load(filename)
        self.model.weights = saved_model['weights']
        self.model.bias = float(saved_model['bias'])

    def test_model(self):
        self.load_model()
        self.y_pred = self.model.predict(self.X_test)
        accuracy = np.mean(self.y_pred == self.y_test)
        print(f"Test Accuracy: {accuracy * 100:.2f}%")
        return accuracy

def main():
    tester = Test(learning_rate=0.05, n_iterations=1000)
    accuracy = tester.test_model()
    tester.plotting.plot_predictions(tester.y_pred, tester.y_test)

if __name__ == "__main__":
    main()