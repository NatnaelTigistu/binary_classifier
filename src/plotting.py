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

    def plot_loss(self, losses):
        plt.figure()
        plt.plot(losses)
        plt.title('Loss over Iterations')
        plt.xlabel('Iterations')
        plt.ylabel('Loss')
        plt.savefig('samples/loss_plot.png')  # Save the plot as a PNG file

    def plot_predictions(self, y_pred, y_test):
        # Flatten arrays to ensure they are 1D
        y_test = np.ravel(y_test)
        y_pred = np.ravel(y_pred)
        
        # Get the original indices of the samples
        indices = np.arange(len(y_test))
        
        # Separate indices based on the TRUE label
        idx_0 = np.where(y_test == 0)[0]
        idx_1 = np.where(y_test == 1)[0]
        
        # Create two subplots stacked vertically
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        
        # --- TOP GRAPH: True Label = 0 ---
        # True labels as large open blue circles
        ax1.scatter(idx_0, y_test[idx_0], facecolors='none', edgecolors='blue', 
                    label='True Class 0', marker='o', s=100, linewidth=1.5)
        
        # Predictions as cyan 'X' markers
        ax1.scatter(idx_0, y_pred[idx_0], color='cyan', 
                    label='Predicted', marker='x', s=60, linewidth=2)
        
        ax1.set_title('Predictions for Samples with True Label = 0')
        ax1.set_ylabel('Class')
        ax1.set_yticks([0, 1])
        ax1.legend(loc='center right')
        
        # --- BOTTOM GRAPH: True Label = 1 ---
        # True labels as large open red circles
        ax2.scatter(idx_1, y_test[idx_1], facecolors='none', edgecolors='red', 
                    label='True Class 1', marker='o', s=100, linewidth=1.5)
        
        # Predictions as magenta 'X' markers
        ax2.scatter(idx_1, y_pred[idx_1], color='magenta', 
                    label='Predicted', marker='x', s=60, linewidth=2)
        
        ax2.set_title('Predictions for Samples with True Label = 1')
        ax2.set_xlabel('Sample Index')
        ax2.set_ylabel('Class')
        ax2.set_yticks([0, 1])
        ax2.legend(loc='center right')
        
        # Adjust layout so titles and labels don't overlap
        plt.tight_layout()
        plt.savefig('samples/predictions_plot.png')

if __name__ == "__main__":
    plotting = Plotting()
    plotting.plot_loss([0.5, 0.4, 0.3, 0.2, 0.1])