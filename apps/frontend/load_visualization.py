"""Visualize topology optimization loading conditions."""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


def plot_loading_conditions(
    load_x: int,
    load_y: int,
    force_angle_deg: float,
) -> Figure:
    """Plot the design domain and applied force."""

    fig, ax = plt.subplots(figsize=(5, 4))

    # Design domain
    domain = Rectangle(
        (0, 0),
        60,
        60,
        facecolor="lightgray",
        edgecolor="black",
        linewidth=2,
        alpha=0.4,
    )
    ax.add_patch(domain)

    # Fixed support on the left boundary
    support_y = np.linspace(0, 60, 13)

    ax.plot(
        [0, 0],
        [0, 60],
        color="blue",
        linewidth=3,
    )

    for y in support_y:
        ax.plot(
            -2,
            y,
            marker="<",
            color="blue",
            markersize=6,
        )

    # Force direction
    angle_rad = math.radians(force_angle_deg)

    fx = math.cos(angle_rad)
    fy = math.sin(angle_rad)

    arrow_length = 12

    ax.arrow(
        load_x,
        load_y,
        arrow_length * fx,
        arrow_length * fy,
        head_width=2.5,
        head_length=3,
        fc="red",
        ec="red",
        linewidth=2,
        length_includes_head=True,
    )

    # Load location
    ax.plot(load_x, load_y, "ro", markersize=6)

    ax.set_xlim(-20, 80)
    ax.set_ylim(-20, 80)
    ax.set_aspect("equal")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Loading Conditions")

    ax.grid(alpha=0.2)

    legend_elements = [
        Line2D(
            [0],
            [0],
            color="blue",
            linewidth=3,
            label="Fixed Support",
        ),
        Line2D(
            [0],
            [0],
            color="red",
            linewidth=2,
            label="Applied Force",
        ),
    ]

    ax.legend(handles=legend_elements, loc="upper right")

    return fig
