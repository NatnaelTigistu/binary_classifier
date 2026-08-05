from data import Data
from model import binary_logistic_regression
from plotting import Plotting

class Train:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.data = Data()
        self.model = binary_logistic_regression(learning_rate, n_iterations)
        self.plotting = Plotting()

    def train_model(self):
        X, y = self.data.load_data()
        
        self.model.fit(X, y)
        return X, y

    def plot_results(self, X, y):
        self.plotting.plot_data()
        self.plotting.plot_model_change_over_time(self.model.weights_history, self.model.bias_history, X, y, every_n=10)
        self.plotting.plot_loss(self.model.losses)  # Assuming you have a way to track losses in your model

def main():
    trainer = Train(learning_rate=0.05, n_iterations=1000)
    X, y = trainer.train_model()
    trainer.plot_results(X, y)

if __name__ == "__main__":
    main()