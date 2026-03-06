#!/usr/bin/env python3
"""Create an all-sky 3x3 degree binned GMRT observation-count map."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORBAR_MIN_COUNT = 5
COLORBAR_MAX_COUNT = 500
FIELD_DEFINITIONS = (
    {"name": "XMMLSS", "ra_deg": 35.575, "dec_deg": -4.5, "width_deg": 8.0, "height_deg": 8.0, "color": "cyan"},
    {"name": "ELAIS N1", "ra_deg": 242.75, "dec_deg": 54.5, "width_deg": 8.0, "height_deg": 8.0, "color": "magenta"},
    {"name": "COSMOS", "ra_deg": 150.12, "dec_deg": 2.21, "width_deg": 8.0, "height_deg": 8.0, "color": "lime"},
    {
        "name": "Lockman Hole",
        "ra_deg": 161.25,
        "dec_deg": 57.5,
        "width_deg": 8.0,
        "height_deg": 8.0,
        "color": "orange",
    },
)
CALIBRATOR_SOURCES = (
    {"name": "3C48", "ra_deg": 24.4220808, "dec_deg": 33.1597594},
    {"name": "3C147", "ra_deg": 85.6505746, "dec_deg": 49.8520094},
    {"name": "3C286", "ra_deg": 202.7845333, "dec_deg": 30.5091550},
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("scan_positions"), help="Input CSV file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("gmrt_3deg_binned_mollweide.png"),
        help="Output image path",
    )
    parser.add_argument("--bin-size-deg", type=float, default=3.0, help="Square bin size in degrees")
    parser.add_argument("--dpi", type=int, default=200, help="Output image DPI")
    return parser.parse_args()


def to_mollweide_longitude(ra_radians: np.ndarray) -> np.ndarray:
    """Convert RA to Mollweide longitude with RA=180 deg at map center."""
    # Shift RA so the wrapped longitude has 180 deg at center, then flip for sky maps.
    lon = np.mod(ra_radians, 2 * np.pi) - np.pi
    return -lon


def galactic_to_equatorial_radians(
    l_radians: np.ndarray, b_radians: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert galactic (l,b) in radians to J2000 equatorial RA/Dec radians."""
    eq_to_gal = np.array(
        [
            [-0.0548755604, -0.8734370902, -0.4838350155],
            [0.4941094279, -0.4448296300, 0.7469822445],
            [-0.8676661490, -0.1980763734, 0.4559837762],
        ],
        dtype=float,
    )
    gal_to_eq = eq_to_gal.T
    cos_b = np.cos(b_radians)
    gal_xyz = np.vstack((cos_b * np.cos(l_radians), cos_b * np.sin(l_radians), np.sin(b_radians)))
    eq_xyz = gal_to_eq @ gal_xyz
    ra = np.mod(np.arctan2(eq_xyz[1], eq_xyz[0]), 2.0 * np.pi)
    dec = np.arcsin(np.clip(eq_xyz[2], -1.0, 1.0))
    return ra, dec


def galactic_plane_equatorial_radians(num_points: int = 1441) -> tuple[np.ndarray, np.ndarray]:
    """Compute J2000 RA/Dec (radians) of the galactic plane (b=0)."""
    l = np.linspace(0.0, 2.0 * np.pi, num_points)
    b = np.zeros_like(l)
    return galactic_to_equatorial_radians(l, b)


def plot_wrapped_line(ax: plt.Axes, lon: np.ndarray, lat: np.ndarray, **kwargs) -> plt.Line2D:
    """Plot line in Mollweide axes while handling wrap at +/-pi."""
    split_idx = np.where(np.abs(np.diff(lon)) > np.pi)[0]
    start = 0
    first_line = None
    for idx in split_idx:
        if idx + 1 > start:
            line, = ax.plot(lon[start : idx + 1], lat[start : idx + 1], **kwargs)
            if first_line is None:
                first_line = line
        start = idx + 1
    if start < len(lon):
        line, = ax.plot(lon[start:], lat[start:], **kwargs)
        if first_line is None:
            first_line = line
    return first_line


def plot_field_rectangle(
    ax: plt.Axes,
    center_ra_deg: float,
    center_dec_deg: float,
    width_deg: float,
    height_deg: float,
    color: str,
    label: str,
) -> plt.Line2D:
    """Draw an unfilled deep-field rectangle and return handle for legend."""
    ra_min = np.deg2rad(center_ra_deg - width_deg / 2.0)
    ra_max = np.deg2rad(center_ra_deg + width_deg / 2.0)
    dec_min = np.deg2rad(center_dec_deg - height_deg / 2.0)
    dec_max = np.deg2rad(center_dec_deg + height_deg / 2.0)
    edge_points = 120
    top_ra = np.linspace(ra_min, ra_max, edge_points)
    right_dec = np.linspace(dec_max, dec_min, edge_points)
    bottom_ra = np.linspace(ra_max, ra_min, edge_points)
    left_dec = np.linspace(dec_min, dec_max, edge_points)
    ra_path = np.concatenate(
        (
            top_ra,
            np.full(edge_points, ra_max),
            bottom_ra,
            np.full(edge_points, ra_min),
            np.array([ra_min]),
        )
    )
    dec_path = np.concatenate(
        (
            np.full(edge_points, dec_max),
            right_dec,
            np.full(edge_points, dec_min),
            left_dec,
            np.array([dec_max]),
        )
    )
    lon_path = to_mollweide_longitude(ra_path)
    return plot_wrapped_line(ax, lon_path, dec_path, color=color, linewidth=1.8, label=label, zorder=4)


def load_coordinates(input_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load RA/Dec and return degrees with robust unit detection."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    df = pd.read_csv(input_path, usecols=["ra_2000", "dec_2000"])
    df["ra_2000"] = pd.to_numeric(df["ra_2000"], errors="coerce")
    df["dec_2000"] = pd.to_numeric(df["dec_2000"], errors="coerce")
    df = df.dropna(subset=["ra_2000", "dec_2000"])
    if df.empty:
        raise ValueError("No valid RA/Dec values found")

    ra = df["ra_2000"].to_numpy(dtype=float)
    dec = df["dec_2000"].to_numpy(dtype=float)
    ra_min, ra_max = float(np.min(ra)), float(np.max(ra))
    dec_min, dec_max = float(np.min(dec)), float(np.max(dec))
    in_radian_range = (
        0.0 <= ra_min <= 2.0 * np.pi + 1e-6
        and 0.0 <= ra_max <= 2.0 * np.pi + 1e-6
        and -np.pi / 2.0 - 1e-6 <= dec_min <= np.pi / 2.0 + 1e-6
        and -np.pi / 2.0 - 1e-6 <= dec_max <= np.pi / 2.0 + 1e-6
    )
    in_degree_range = (
        0.0 <= ra_min <= 360.0 + 1e-6
        and 0.0 <= ra_max <= 360.0 + 1e-6
        and -90.0 - 1e-6 <= dec_min <= 90.0 + 1e-6
        and -90.0 - 1e-6 <= dec_max <= 90.0 + 1e-6
    )
    if in_radian_range:
        print("Interpreting ra_2000/dec_2000 as radians")
        ra_deg = np.rad2deg(ra)
        dec_deg = np.rad2deg(dec)
    elif in_degree_range:
        print("Interpreting ra_2000/dec_2000 as degrees")
        ra_deg = ra
        dec_deg = dec
    else:
        raise ValueError("Could not infer RA/Dec units from data ranges")

    ra_deg = np.mod(ra_deg, 360.0)
    dec_deg = np.clip(dec_deg, -90.0, 90.0)
    return ra_deg, dec_deg


def main() -> None:
    args = parse_args()
    ra_deg, dec_deg = load_coordinates(args.input)

    bin_size = float(args.bin_size_deg)
    if bin_size <= 0:
        raise ValueError("--bin-size-deg must be > 0")
    if (360.0 % bin_size) > 1e-9 or (180.0 % bin_size) > 1e-9:
        raise ValueError("bin size must exactly divide both 360 and 180 degrees")

    ra_edges = np.arange(0.0, 360.0 + bin_size, bin_size)
    dec_edges = np.arange(-90.0, 90.0 + bin_size, bin_size)
    counts, _, _ = np.histogram2d(ra_deg, dec_deg, bins=[ra_edges, dec_edges])

    ra_centers = 0.5 * (ra_edges[:-1] + ra_edges[1:])
    dec_centers = 0.5 * (dec_edges[:-1] + dec_edges[1:])
    ra_grid, dec_grid = np.meshgrid(ra_centers, dec_centers, indexing="ij")
    nonzero = counts > 0

    lon = to_mollweide_longitude(np.deg2rad(ra_grid[nonzero]))
    lat = np.deg2rad(dec_grid[nonzero])
    values = counts[nonzero]

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111, projection="mollweide")
    # Square markers at bin centers represent the 3x3-degree binned scan counts.
    bins_plot = ax.scatter(
        lon,
        lat,
        c=values,
        cmap="rainbow",
        norm=mcolors.LogNorm(vmin=COLORBAR_MIN_COUNT, vmax=COLORBAR_MAX_COUNT, clip=True),
        marker="s",
        s=18,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )

    ax.grid(True, alpha=0.35)
    xtick_degrees = np.arange(-150, 180, 30, dtype=float)
    xtick_labels = [f"{int((180.0 - d) % 360.0)}°" for d in xtick_degrees]
    ax.set_xticks(np.deg2rad(xtick_degrees))
    # Draw custom RA labels on the celestial equator above the data layer.
    ax.set_xticklabels([])
    for tick_deg, tick_label in zip(xtick_degrees, xtick_labels):
        ax.text(
            np.deg2rad(tick_deg),
            0.0,
            tick_label,
            ha="center",
            va="center",
            fontsize=9,
            color="black",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 0.2},
            zorder=20,
        )
    ax.set_title(
        f"GMRT scan density in {bin_size:g}x{bin_size:g} deg bins  "
        f"(N scans={len(ra_deg):,}, non-empty bins={int(nonzero.sum()):,})"
    )

    gal_ra, gal_dec = galactic_plane_equatorial_radians()
    gal_lon = to_mollweide_longitude(gal_ra)
    plot_wrapped_line(ax, gal_lon, gal_dec, color="black", linewidth=2.8, linestyle="-", alpha=0.95, zorder=5)
    l_marker_deg = np.arange(0.0, 360.0, 15.0)
    l_marker_rad = np.deg2rad(l_marker_deg)
    b_marker_rad = np.zeros_like(l_marker_rad)
    marker_ra, marker_dec = galactic_to_equatorial_radians(l_marker_rad, b_marker_rad)
    marker_lon = to_mollweide_longitude(marker_ra)
    ax.scatter(
        marker_lon,
        marker_dec,
        marker="o",
        s=16,
        facecolors="white",
        edgecolors="black",
        linewidths=0.8,
        zorder=6,
    )
    for l_deg, lon, lat in zip(l_marker_deg, marker_lon, marker_dec):
        ax.text(
            lon,
            lat + np.deg2rad(1.4),
            f"{int(l_deg)}°",
            fontsize=6,
            color="black",
            ha="center",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.1},
            zorder=7,
        )

    field_handles = []
    for field in FIELD_DEFINITIONS:
        field_handles.append(
            plot_field_rectangle(
                ax=ax,
                center_ra_deg=field["ra_deg"],
                center_dec_deg=field["dec_deg"],
                width_deg=field["width_deg"],
                height_deg=field["height_deg"],
                color=field["color"],
                label=field["name"],
            )
        )
    ax.legend(
        handles=field_handles,
        loc="lower left",
        frameon=True,
        framealpha=0.85,
        fontsize=8,
        title="Deep fields",
        title_fontsize=9,
    )

    for source in CALIBRATOR_SOURCES:
        src_lon = float(to_mollweide_longitude(np.array([np.deg2rad(source["ra_deg"])]))[0])
        src_lat = float(np.deg2rad(source["dec_deg"]))
        ax.text(
            src_lon + np.deg2rad(2.0),
            src_lat + np.deg2rad(1.0),
            source["name"],
            fontsize=8,
            color="black",
            fontweight="bold",
            ha="left",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
            zorder=8,
        )

    cbar = fig.colorbar(bins_plot, ax=ax, orientation="vertical", pad=0.08, fraction=0.045)
    cbar.set_label(f"Number of scans per {bin_size:g}x{bin_size:g} deg bin")
    cbar.set_ticks([5, 10, 20, 50, 100, 200, 300, 400, 500])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved image: {args.output}")


if __name__ == "__main__":
    main()
