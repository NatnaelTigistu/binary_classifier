from data import Data
from model import binary_logistic_regression
from plotting import Plotting
import os
import numpy as np

class Train:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.data = Data()
        self.model = binary_logistic_regression(learning_rate, n_iterations)
        self.plotting = Plotting()

    def train_model(self):
        X, y, X_test, y_test = self.data.load_data()
        
        self.model.fit(X, y)
        return X, y

    def save_model(self, filename='checkpoint/model_weights.npz'):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        np.savez(filename, weights=self.model.weights, bias=self.model.bias)
        print(f"Model saved to {filename}")

    def plot_results(self,):
        self.plotting.plot_loss(self.model.losses)  # Assuming you have a way to track losses in your model

def main():
    trainer = Train(learning_rate=0.05, n_iterations=1000)
    X, y = trainer.train_model()
    trainer.save_model()
    trainer.plot_results()

if __name__ == "__main__":
    main()