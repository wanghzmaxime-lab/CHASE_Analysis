#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Plot the measured six-degree-of-freedom relative state (Figure 5)."""

from __future__ import annotations

from pathlib import Path

from chase_inputs import DATA_DIR, RESULTS_DIR, parse_paths, source_path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.pyplot as plt

from matplotlib.colors import (
    LinearSegmentedColormap,
    Normalize,
)
from matplotlib.cm import ScalarMappable

from scipy.spatial import (
    cKDTree,
    ConvexHull,
)


TRANSLATION_LIMIT_MM = 5.0
ROTATION_LIMIT_DEG = 0.3

# Plot slightly beyond the operational boundary.
TRANSLATION_AXIS_LIMIT_MM = 5.5
ROTATION_AXIS_LIMIT_DEG = 0.33


DENSITY_NEIGHBORS = 40


# Muted red for the operational boundary.
BOUNDARY_COLOR = "#B04A4A"

# Neutral gray for convex hulls.
HULL_COLOR = "#6A6A6A"

# Projection points should remain secondary.
PROJECTION_ALPHA = 0.13

# Main 3-D trajectory should be clearly visible.
MAIN_POINT_ALPHA = 0.90

# Sequential blue palette:
# pale blue -> medium blue -> royal blue -> navy.
DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "chase_density_academic",
    [
        "#CFE2F3",
        "#8DB8D9",
        "#4F8AB8",
        "#1F5F96",
        "#083A67",
    ],
    N=256,
)


def find_column(
    df: pd.DataFrame,
    key: str,
) -> np.ndarray:
    """
    Return the unique numeric dataframe column whose name contains `key`.
    """

    matches = [
        col for col in df.columns
        if key in str(col)
    ]

    if len(matches) == 0:
        raise KeyError(
            f'No column contains "{key}".'
        )

    if len(matches) > 1:
        raise KeyError(
            f'Multiple columns contain "{key}": {matches}'
        )

    values = pd.to_numeric(
        df[matches[0]],
        errors="coerce",
    ).to_numpy(dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError(
            f'Column "{matches[0]}" contains non-finite values.'
        )

    return values


def relative_telemetry(data_file: Path) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """Return S3 UTC timestamps and the unmodified relative-state channels."""
    df = pd.read_excel(data_file)
    time_column = "Timestamp UTC" if "Timestamp UTC" in df else "Time"
    utc = pd.to_datetime(
        df[time_column].astype("string").str.replace(
            r"^(\d{4})\.(\d{2})\.(\d{2})", r"\1-\2-\3", regex=True
        ),
        format="mixed", utc=True
    )
    if len(utc) < 2 or utc.isna().any() or not utc.diff().iloc[1:].eq(pd.Timedelta(seconds=0.125)).all():
        raise ValueError(f"{data_file.name}: expected complete timestamps on a consecutive 8 Hz grid")

    # Relative attitude of SM with respect to PM [deg]


    rotation = np.column_stack(
        [
            find_column(df, "TMF0913"),
            find_column(df, "TMF0914"),
            find_column(df, "TMF0915"),
        ]
    )

    # Relative translation of SM with respect to PM [mm]


    translation = np.column_stack(
        [
            find_column(df, "TMF0916"),
            find_column(df, "TMF0917"),
            find_column(df, "TMF0918"),
        ]
    )

    return utc, translation, rotation


def load_relative_state(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    data_file = source_path("S3", data_dir)
    utc, translation, rotation = relative_telemetry(data_file)
    return translation, rotation


def confinement_metrics(
    state: np.ndarray,
    limit: float,
) -> tuple[np.ndarray, float, float]:
    """
    Compute component-wise peak excursion, peak boundary utilization,
    and minimum remaining margin.

    IMPORTANT:
        The raw measured state is used directly.
        No mean-centering or baseline removal is performed.
    """

    state = np.asarray(
        state,
        dtype=float,
    )

    max_component = np.max(
        np.abs(state),
        axis=0,
    )

    utilization = (
        100.0
        * np.max(
            max_component / limit
        )
    )

    margin = np.min(
        limit - max_component
    )

    return (
        max_component,
        utilization,
        margin,
    )


def local_density(
    points: np.ndarray,
    k: int = DENSITY_NEIGHBORS,
) -> np.ndarray:
    """Use 1/r_k³ in standardized state space to estimate local density.

    Scale log density between its 5th and 95th percentiles for display.
    """

    points = np.asarray(
        points,
        dtype=float,
    )

    n = points.shape[0]

    if n < 3:
        return np.zeros(
            n,
            dtype=float,
        )

    # Standardize the three coordinates only for density estimation.
    # This prevents one coordinate with a larger numerical spread from
    # dominating the Euclidean nearest-neighbor distance.


    scale = np.std(
        points,
        axis=0,
        ddof=1,
    )

    scale[
        scale == 0
    ] = 1.0

    normalized_points = (
        points / scale
    )

    # k-nearest-neighbor search


    tree = cKDTree(
        normalized_points
    )

    k_eff = min(
        k + 1,
        n,
    )

    distances, _ = tree.query(
        normalized_points,
        k=k_eff,
    )

    # Column 0 corresponds to the point itself.
    kth_distance = distances[:, -1]

    eps = np.finfo(float).eps

    # Local density:
    #
    #     rho ~ 1 / r_k^3
    #
    # because the state space is three-dimensional.


    raw_density = (
        1.0
        / np.maximum(
            kth_distance,
            eps,
        ) ** 3
    )

    # Log compression
    #
    # kNN density can span several orders of magnitude. Working in
    # log-density space makes the visual color scale much more useful.


    log_density = np.log10(
        raw_density
    )

    # Robust visualization range
    #
    # The extreme tails are clipped so that a very small number of
    # unusually dense/sparse samples do not determine the entire
    # colormap.


    lower = np.percentile(
        log_density,
        5.0,
    )

    upper = np.percentile(
        log_density,
        95.0,
    )

    if upper <= lower:
        return np.zeros(
            n,
            dtype=float,
        )

    density = (
        log_density - lower
    ) / (
        upper - lower
    )

    density = np.clip(
        density,
        0.0,
        1.0,
    )

    return density


def cube_edges(
    limit: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Return the 12 edges of a cube spanning [-limit, +limit]^3.
    """

    vertices = np.array(
        [
            [-limit, -limit, -limit],
            [-limit, -limit, +limit],
            [-limit, +limit, -limit],
            [-limit, +limit, +limit],
            [+limit, -limit, -limit],
            [+limit, -limit, +limit],
            [+limit, +limit, -limit],
            [+limit, +limit, +limit],
        ],
        dtype=float,
    )

    edge_indices = [
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 6),
        (5, 7),
        (6, 7),
    ]

    return [
        (
            vertices[i],
            vertices[j],
        )
        for i, j in edge_indices
    ]


def draw_boundary_cube(
    ax,
    limit: float,
) -> None:
    """Draw the prescribed component-wise operational boundary."""

    for p1, p2 in cube_edges(
        limit
    ):

        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            [p1[2], p2[2]],
            "--",
            color=BOUNDARY_COLOR,
            linewidth=1.20,
            alpha=0.90,
            zorder=2,
        )


def convex_hull_2d(
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray | None:
    """
    Return an ordered closed convex-hull polygon in a 2-D projection.
    """

    xy = np.column_stack(
        [x, y]
    )

    if len(xy) < 3:
        return None

    try:
        hull = ConvexHull(
            xy
        )
    except Exception:
        return None

    polygon = xy[
        hull.vertices
    ]

    polygon = np.vstack(
        [
            polygon,
            polygon[0],
        ]
    )

    return polygon


def draw_projections(
    ax,
    points: np.ndarray,
    density: np.ndarray,
    boundary_limit: float,
) -> None:
    """Project the samples and their convex hulls onto three boundary planes."""

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    # XY projection: z = -limit


    ax.scatter(
        x,
        y,
        np.full_like(
            x,
            -boundary_limit,
        ),
        c=density,
        cmap=DENSITY_CMAP,
        vmin=0,
        vmax=1,
        s=2.5,
        alpha=PROJECTION_ALPHA,
        linewidths=0,
        depthshade=False,
        zorder=1,
    )

    hull_xy = convex_hull_2d(
        x,
        y,
    )

    if hull_xy is not None:
        ax.plot(
            hull_xy[:, 0],
            hull_xy[:, 1],
            np.full(
                len(hull_xy),
                -boundary_limit,
            ),
            "--",
            color=HULL_COLOR,
            linewidth=1.10,
            alpha=0.90,
            zorder=3,
        )

    # XZ projection: y = +limit


    ax.scatter(
        x,
        np.full_like(
            x,
            +boundary_limit,
        ),
        z,
        c=density,
        cmap=DENSITY_CMAP,
        vmin=0,
        vmax=1,
        s=3.2,
        alpha=PROJECTION_ALPHA,
        linewidths=0,
        depthshade=False,
        zorder=1,
    )

    hull_xz = convex_hull_2d(
        x,
        z,
    )

    if hull_xz is not None:
        ax.plot(
            hull_xz[:, 0],
            np.full(
                len(hull_xz),
                +boundary_limit,
            ),
            hull_xz[:, 1],
            "--",
            color=HULL_COLOR,
            linewidth=1.10,
            alpha=0.90,
            zorder=3,
        )

    # YZ projection: x = -limit


    ax.scatter(
        np.full_like(
            y,
            -boundary_limit,
        ),
        y,
        z,
        c=density,
        cmap=DENSITY_CMAP,
        vmin=0,
        vmax=1,
        s=3.2,
        alpha=PROJECTION_ALPHA,
        linewidths=0,
        depthshade=False,
        zorder=1,
    )

    hull_yz = convex_hull_2d(
        y,
        z,
    )

    if hull_yz is not None:
        ax.plot(
            np.full(
                len(hull_yz),
                -boundary_limit,
            ),
            hull_yz[:, 0],
            hull_yz[:, 1],
            "--",
            color=HULL_COLOR,
            linewidth=1.10,
            alpha=0.90,
            zorder=3,
        )


def draw_state_panel(
    ax,
    points: np.ndarray,
    density: np.ndarray,
    boundary_limit: float,
    axis_limit: float,
    title: str,
    labels: tuple[str, str, str],
    annotation: str,
) -> None:

    # Plane projections


    draw_projections(
        ax=ax,
        points=points,
        density=density,
        boundary_limit=boundary_limit,
    )

    # Operational boundary


    draw_boundary_cube(
        ax=ax,
        limit=boundary_limit,
    )

    # Main 3-D measured trajectory
    #
    # Draw low-density points first and high-density points last so the
    # dense core remains visible.


    order = np.argsort(
        density
    )

    p = points[
        order
    ]

    d = density[
        order
    ]

    ax.scatter(
        p[:, 0],
        p[:, 1],
        p[:, 2],
        c=d,
        cmap=DENSITY_CMAP,
        vmin=0,
        vmax=1,
        s=6.0,
        alpha=MAIN_POINT_ALPHA,
        linewidths=0,
        depthshade=False,
        zorder=5,
    )

    # Axis formatting


    ax.set_xlim(
        -axis_limit,
        axis_limit,
    )

    ax.set_ylim(
        -axis_limit,
        axis_limit,
    )

    ax.set_zlim(
        -axis_limit,
        axis_limit,
    )

    ax.set_xlabel(
        labels[0],
        labelpad=6,
        fontsize=10.5,
    )

    ax.set_ylabel(
        labels[1],
        labelpad=6,
        fontsize=10.5,
    )

    ax.set_zlabel(
        labels[2],
        labelpad=6,
        fontsize=10.5,
    )

    ax.set_title(
        title,
        fontsize=11.5,
        pad=10,
    )

    ax.view_init(
        elev=22,
        azim=-58,
    )

    ax.set_box_aspect(
        (1, 1, 1)
    )

    ax.tick_params(
        labelsize=8.5,
        pad=1,
        direction="in",
    )

    ax.grid(True)
    # 3D坐标轴网格：设置浅灰，降低透明度
    light_gray = (0.72, 0.72, 0.72, 0.14)  # RGBA，A越小越淡
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis._axinfo["grid"]["color"] = light_gray
        axis._axinfo["grid"]["linewidth"] = 0.6

    # White / transparent panes.
    for axis in [
        ax.xaxis,
        ax.yaxis,
        ax.zaxis,
    ]:

        axis.pane.set_facecolor(
            (1, 1, 1, 0)
        )

        axis.pane.set_edgecolor(
            (0.70, 0.70, 0.70, 0.65)
        )

    # Confinement annotation


    ax.text2D(
        0.50,
        0.965,
        annotation,
        transform=ax.transAxes,
        fontsize=9.4,
        ha="left",
        va="top",
    )


def make_figure(
    translation: np.ndarray,
    rotation: np.ndarray,
    translation_density: np.ndarray,
    rotation_density: np.ndarray,
    translation_utilization: float,
    translation_margin: float,
    rotation_utilization: float,
    rotation_margin: float,
) -> plt.Figure:

    fig = plt.figure(
        figsize=(12.2, 5.8),
        facecolor="white",
    )

    ax_translation = fig.add_subplot(
        1,
        2,
        1,
        projection="3d",
    )

    ax_rotation = fig.add_subplot(
        1,
        2,
        2,
        projection="3d",
    )

    # Panel (a): translation


    draw_state_panel(
        ax=ax_translation,
        points=translation,
        density=translation_density,
        boundary_limit=TRANSLATION_LIMIT_MM,
        axis_limit=TRANSLATION_AXIS_LIMIT_MM,
        title="Relative translational state",
        labels=(
            r"$\Delta x$ (mm)",
            r"$\Delta y$ (mm)",
            r"$\Delta z$ (mm)",
        ),
        annotation=(
            f"Peak boundary utilization: "
            f"{translation_utilization:.1f}%\n"
            f"Remaining margin: "
            f"{translation_margin:.2f} mm"
        ),
    )

    # Panel (b): rotation


    draw_state_panel(
        ax=ax_rotation,
        points=rotation,
        density=rotation_density,
        boundary_limit=ROTATION_LIMIT_DEG,
        axis_limit=ROTATION_AXIS_LIMIT_DEG,
        title="Relative rotational state",
        labels=(
            r"$\Delta\theta_x$ (deg)",
            r"$\Delta\theta_y$ (deg)",
            r"$\Delta\theta_z$ (deg)",
        ),
        annotation=(
            f"Peak boundary utilization: "
            f"{rotation_utilization:.1f}%\n"
            f"Remaining margin: "
            f"{rotation_margin:.3f}°"
        ),
    )

    # Panel labels


    fig.text(
        0.035,
        0.945,
        "a",
        fontsize=17,
        fontweight="bold",
        va="top",
    )

    fig.text(
        0.505,
        0.945,
        "b",
        fontsize=17,
        fontweight="bold",
        va="top",
    )

    # Shared colorbar


    sm = ScalarMappable(
        norm=Normalize(
            0,
            1,
        ),
        cmap=DENSITY_CMAP,
    )

    sm.set_array([])

    cax = fig.add_axes(
        [
            0.925,
            0.205,
            0.014,
            0.60,
        ]
    )

    cb = fig.colorbar(
        sm,
        cax=cax,
    )

    cb.set_label(
        "Normalized local density",
        fontsize=10,
    )

    cb.set_ticks(
        [0, 1],
        labels=[
            "Low",
            "High",
        ],
    )

    cb.ax.tick_params(
        labelsize=8.5,
        length=0,
    )

    # Layout


    fig.subplots_adjust(
        left=0.035,
        right=0.900,
        bottom=0.045,
        top=0.915,
        wspace=0.01,
    )

    return fig


def main(data_dir: Path = DATA_DIR, output_dir: Path = RESULTS_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Compare measured relative states directly with the component limits.
    translation, rotation = load_relative_state(data_dir)
    _, translation_utilization, translation_margin = confinement_metrics(
        translation, TRANSLATION_LIMIT_MM
    )
    _, rotation_utilization, rotation_margin = confinement_metrics(rotation, ROTATION_LIMIT_DEG)
    fig = make_figure(
        translation=translation,
        rotation=rotation,
        translation_density=local_density(translation),
        rotation_density=local_density(rotation),
        translation_utilization=translation_utilization,
        translation_margin=translation_margin,
        rotation_utilization=rotation_utilization,
        rotation_margin=rotation_margin,
    )
    pdf_file = output_dir / "Figure5.pdf"
    fig.savefig(pdf_file, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {pdf_file}")


if __name__ == "__main__":
    args = parse_paths(__doc__)
    main(args.data_dir, args.output_dir)
