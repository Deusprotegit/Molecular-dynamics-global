"""Rendering for a trajectory with passive group labels."""
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np


def save_mixing(run, path):
    figure, ax = plt.subplots(figsize=(4.5, 4.5), layout="constrained")
    box = run["box"]
    ax.set(xlim=(0, box[0]), ylim=(0, box[1]), aspect="equal", xlabel="x", ylabel="y")
    particles = ax.scatter(*run["positions"][0].T, c=run["labels"], cmap="coolwarm")
    frames = np.unique(np.linspace(0, len(run["time"])-1, 80, dtype=int))

    def update(index):
        particles.set_offsets(run["positions"][index])
        ax.set_title(f"t = {run['time'][index]:.2f}   M = {run['mixing_index'][index]:.2f}")

    animation = FuncAnimation(figure, update, frames=frames)
    animation.save(path, writer=PillowWriter(fps=12), dpi=90)
    plt.close(figure)
