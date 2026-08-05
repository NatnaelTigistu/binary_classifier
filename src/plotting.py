import matplotlib.pyplot as plt
from data import Data
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize

import model

class Plotting:
    def __init__(self):
        self.fig, self.ax = plt.subplots()
        self.data = Data()

    def plot_data(self):
        X, y = self.data.load_data()
        self.ax.scatter(X, y, c=y, cmap='viridis', edgecolor='k', s=50) #this line
        self.ax.set_title('Breast Cancer Data Visualization')
        self.ax.set_xlabel('Mean Radius (Standardized)')
        self.ax.set_ylabel('Target (0 = Malignant, 1 = Benign)')    
        plt.savefig('samples/data_visualization.png')  # Save the plot as a PNG file

    def plot_loss(self, losses):
        plt.figure()
        plt.plot(losses)
        plt.title('Loss over Iterations')
        plt.xlabel('Iterations')
        plt.ylabel('Loss')
        plt.savefig('samples/loss_plot.png')  # Save the plot as a PNG file

    def plot_model_change_over_time(self, weights_history, bias_history, X, y, every_n=10):
        if len(weights_history) == 0:
            raise ValueError('weights_history is empty; train the model before plotting.')

        checkpoints = list(range(0, len(weights_history), every_n))
        if checkpoints[-1] != len(weights_history) - 1:
            checkpoints.append(len(weights_history) - 1)

        fig, ax = plt.subplots(figsize=(10, 6))
        x_values = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)
        norm = Normalize(vmin=checkpoints[0], vmax=checkpoints[-1])
        colormap = cm.viridis

        ax.scatter(X, y, c=y, cmap='viridis', edgecolor='k', s=30, alpha=0.6, label='Data')

        for iteration in checkpoints:
            weights = weights_history[iteration]
            bias = bias_history[iteration]
            linear_model = np.dot(x_values, weights) + bias
            probabilities = 1 / (1 + np.exp(-linear_model))
            color = colormap(norm(iteration))

            ax.plot(
                x_values,
                probabilities,
                color=color,
                linewidth=2,
                alpha=0.35,
            )

        sm = cm.ScalarMappable(norm=norm, cmap=colormap)
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label='Iteration')

        ax.set_title(f'Model Evolution on One Graph Every {every_n} Iterations')
        ax.set_xlabel('Mean Radius (Standardized)')
        ax.set_ylabel('Target / Probability')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc='lower right')
        fig.tight_layout()
        fig.savefig('samples/model_evolution.png')

if __name__ == "__main__":
    plotting = Plotting()
    plotting.plot_data()