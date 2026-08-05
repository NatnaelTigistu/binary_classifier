import matplotlib.pyplot as plt
from data import Data
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize


class Plotting:
    def __init__(self):
        self.data = Data()

    def plot_data(self):
        X, y = self.data.load_data()

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(
            X[:, 0],
            X[:, 1],
            y,
            c=y.ravel(),
            cmap='viridis',
            edgecolor='k',
            s=30,
            alpha=0.75,
        )

        ax.set_title('Breast Cancer Dataset in 3D')
        ax.set_xlabel('Mean Radius (Standardized)')
        ax.set_ylabel('Mean Texture (Standardized)')
        ax.set_zlabel('Target')
        plt.savefig('samples/data_plot.png')

    def plot_loss(self, losses):
        plt.figure()
        plt.plot(losses)
        plt.title('Loss over Iterations')
        plt.xlabel('Iterations')
        plt.ylabel('Loss')
        plt.savefig('samples/loss_plot.png')

    def plot_model_change_over_time(self, weights_history, bias_history, X, y, every_n=10000):
        if X.shape[1] < 2:
            raise ValueError('X must have at least 2 features for 3D plotting.')        
        if len(weights_history) == 0:
            raise ValueError('weights_history is empty; train the model before plotting.')

        checkpoints = list(range(0, len(weights_history), every_n))
        if checkpoints[-1] != len(weights_history) - 1:
            checkpoints.append(len(weights_history) - 1)

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Scatter the actual data in 3D
        ax.scatter(
            X[:, 0], 
            X[:, 1], 
            y.ravel(), 
            c=y.ravel(), 
            cmap='viridis', 
            edgecolor='k', 
            s=30, 
            alpha=0.8
        )

        # Create a meshgrid spanning the feature space
        x0_min, x0_max = X[:, 0].min(), X[:, 0].max()
        x1_min, x1_max = X[:, 1].min(), X[:, 1].max()
        xx, yy = np.meshgrid(
            np.linspace(x0_min - 0.5, x0_max + 0.5, 30),
            np.linspace(x1_min - 0.5, x1_max + 0.5, 30)
        )

        # Setup colormap for the iteration surfaces
        norm = Normalize(vmin=checkpoints[0], vmax=checkpoints[-1])
        colormap = cm.plasma

        for iteration in checkpoints:
            weights = np.ravel(weights_history[iteration])
            bias = bias_history[iteration]
            w0, w1 = weights[0], weights[1]
            
            # Calculate the 3D logistic sigmoid probability surface
            linear_model = w0 * xx + w1 * yy + bias
            zz = 1 / (1 + np.exp(-linear_model))
            
            color = colormap(norm(iteration))

            # Use plot_wireframe instead of plot_surface so we can see through the layers
            ax.plot_wireframe(
                xx, yy, zz, 
                color=color, 
                alpha=0.25,      # Low opacity to see overlap
                rstride=4,       # Row step size for the grid
                cstride=4        # Column step size for the grid
            )

        # Add a colorbar to represent the iterations
        sm = cm.ScalarMappable(norm=norm, cmap=colormap)
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label='Iteration', shrink=0.5, pad=0.1)

        ax.set_title(f'3D Probability Surface Evolution Every {every_n} Iterations')
        ax.set_xlabel('Mean Radius (Standardized)')
        ax.set_ylabel('Mean Texture (Standardized)')
        ax.set_zlabel('Target Probability')
        
        # Adjust viewing angle for better visibility of the S-curve
        plt.show()  
        return fig  # Return the figure object for further manipulation or saving if needed


if __name__ == "__main__":
    plotting = Plotting()
    plotting.plot_data()