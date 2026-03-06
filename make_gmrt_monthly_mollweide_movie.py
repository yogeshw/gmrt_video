#!/usr/bin/env python3
"""Create a monthly GMRT sky-coverage movie in Mollweide projection.

Input file requirements:
- CSV with columns: ra_2000, dec_2000, date_obs, sky_freq1
- ra_2000 and dec_2000 can be in degrees or radians (auto-detected)
- sky_freq1 is expected in Hz (converted to MHz for plotting)

Each frame contains all observations from one month, and frames are encoded
into an MP4 movie.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"ra_2000", "dec_2000", "date_obs", "sky_freq1"}
COLORBAR_MIN_MHZ = 100.0
COLORBAR_MAX_MHZ = 1500.0
CUMULATIVE_MARKER_SIZE = 2.8
CUMULATIVE_ALPHA = 0.18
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
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("scan_positions"),
        help="Path to input CSV file (default: scan_positions)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("gmrt_monthly_mollweide.mp4"),
        help="Output MP4 filename (default: gmrt_monthly_mollweide.mp4)",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("gmrt_frames"),
        help="Directory for temporary PNG frames (default: gmrt_frames)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
        help="Movie frame rate; 3 fps = 1/3 second per frame (default: 3)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=170,
        help="DPI for saved frame images (default: 170)",
    )
    parser.add_argument(
        "--marker-size",
        type=float,
        default=8.0,
        help="Scatter marker size (default: 8)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="Scatter transparency in [0,1] (default: 0.45)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on number of monthly frames (useful for testing)",
    )
    parser.add_argument(
        "--cumulative",
        action="store_true",
        help="Plot cumulative data up to each month instead of per-month-only data",
    )
    parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="Keep generated frame PNGs after MP4 creation",
    )
    return parser.parse_args()


def load_data(input_path: Path) -> pd.DataFrame:
    """Load and validate GMRT scan data from CSV."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Parse observation timestamps at read time for robust monthly grouping.
    df = pd.read_csv(input_path, parse_dates=["date_obs"])

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Coerce numerics and drop bad rows to avoid plotting/encoding failures.
    df["ra_2000"] = pd.to_numeric(df["ra_2000"], errors="coerce")
    df["dec_2000"] = pd.to_numeric(df["dec_2000"], errors="coerce")
    df["sky_freq1"] = pd.to_numeric(df["sky_freq1"], errors="coerce")
    df = df.dropna(subset=["ra_2000", "dec_2000", "date_obs", "sky_freq1"]).copy()

    # Filter obvious corrupt/non-physical frequencies so color scaling stays meaningful.
    valid_freq_mask = df["sky_freq1"].between(1e6, 2e10)
    dropped_freq_rows = int((~valid_freq_mask).sum())
    if dropped_freq_rows:
        print(
            f"Dropping {dropped_freq_rows} rows with out-of-range sky_freq1 values "
            f"(expected 1e6..2e10 Hz)"
        )
    df = df.loc[valid_freq_mask].copy()

    if df.empty:
        raise ValueError("No valid rows available after cleaning input data")

    # Auto-detect whether coordinate columns are in degrees or radians.
    ra_min = float(df["ra_2000"].min())
    ra_max = float(df["ra_2000"].max())
    dec_min = float(df["dec_2000"].min())
    dec_max = float(df["dec_2000"].max())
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
    if in_degree_range and not in_radian_range:
        df["ra_2000"] = np.deg2rad(df["ra_2000"].to_numpy(dtype=float))
        df["dec_2000"] = np.deg2rad(df["dec_2000"].to_numpy(dtype=float))
        print("Interpreting ra_2000/dec_2000 as degrees and converting to radians")
    elif in_radian_range:
        print("Interpreting ra_2000/dec_2000 as radians")
    else:
        raise ValueError(
            "Could not infer coordinate units for ra_2000/dec_2000; expected ranges "
            "are [0, 360]/[-90, 90] degrees or [0, 2pi]/[-pi/2, pi/2] radians"
        )

    # Convert frequency from Hz to MHz (e.g. 996550016 -> 996.550016).
    df["sky_freq_mhz"] = df["sky_freq1"] / 1_000_000.0

    # Month key for one-frame-per-month grouping.
    df["month"] = df["date_obs"].dt.to_period("M")
    return df


def to_mollweide_longitude(ra_radians: np.ndarray) -> np.ndarray:
    """Convert RA to Mollweide longitude with RA=180 deg at map center."""
    # Shift RA from [0, 2pi] so wrapped longitudes are centered at 180 deg.
    lon = np.mod(ra_radians, 2 * np.pi) - np.pi
    # Flip so RA increases to the left, which is common for sky maps.
    return -lon


def galactic_plane_equatorial_radians(num_points: int = 1441) -> tuple[np.ndarray, np.ndarray]:
    """Compute RA/Dec (radians) for the galactic plane (b=0) in J2000."""
    # IAU-defined J2000 rotation matrix from equatorial -> galactic.
    eq_to_gal = np.array(
        [
            [-0.0548755604, -0.8734370902, -0.4838350155],
            [0.4941094279, -0.4448296300, 0.7469822445],
            [-0.8676661490, -0.1980763734, 0.4559837762],
        ],
        dtype=float,
    )
    gal_to_eq = eq_to_gal.T

    l = np.linspace(0.0, 2.0 * np.pi, num_points)
    x_gal = np.cos(l)
    y_gal = np.sin(l)
    z_gal = np.zeros_like(l)
    gal_xyz = np.vstack((x_gal, y_gal, z_gal))
    eq_xyz = gal_to_eq @ gal_xyz

    ra = np.mod(np.arctan2(eq_xyz[1], eq_xyz[0]), 2.0 * np.pi)
    dec = np.arcsin(np.clip(eq_xyz[2], -1.0, 1.0))
    return ra, dec


def plot_wrapped_line(ax: plt.Axes, lon: np.ndarray, lat: np.ndarray, **kwargs) -> plt.Line2D:
    """Plot line segments while avoiding wrap artifacts at +/-pi boundary."""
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
    """Draw an unfilled RA/Dec rectangle for a field and return its legend handle."""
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
    return plot_wrapped_line(ax, lon_path, dec_path, color=color, linewidth=1.9, label=label, zorder=4)


def plot_calibrator_sources(ax: plt.Axes) -> None:
    """Mark and label standard calibrator source positions."""
    for source in CALIBRATOR_SOURCES:
        lon = float(to_mollweide_longitude(np.array([np.deg2rad(source["ra_deg"])]))[0])
        lat = float(np.deg2rad(source["dec_deg"]))
        ax.scatter(
            [lon],
            [lat],
            marker="x",
            s=80,
            c="black",
            linewidths=2.0,
            zorder=7,
        )
        ax.text(
            lon + np.deg2rad(2.0),
            lat + np.deg2rad(1.0),
            source["name"],
            fontsize=8,
            color="black",
            fontweight="bold",
            ha="left",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
            zorder=8,
        )


def render_frames(
    df: pd.DataFrame,
    frames_dir: Path,
    dpi: int,
    marker_size: float,
    alpha: float,
    max_frames: int | None,
    cumulative: bool,
) -> int:
    """Render one PNG frame per month and return frame count."""
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Remove old frames from previous runs so ffmpeg sees a clean sequence.
    for old in frames_dir.glob("frame_*.png"):
        old.unlink()

    months = sorted(df["month"].unique())
    if max_frames is not None:
        months = months[:max_frames]

    if not months:
        raise ValueError("No monthly bins found to render")

    # Use fixed requested range so color meaning is stable across the movie.
    norm = mcolors.Normalize(vmin=COLORBAR_MIN_MHZ, vmax=COLORBAR_MAX_MHZ, clip=True)
    gal_ra, gal_dec = galactic_plane_equatorial_radians()
    gal_lon = to_mollweide_longitude(gal_ra)
    if cumulative:
        marker_size = min(marker_size, CUMULATIVE_MARKER_SIZE)
        alpha = min(alpha, CUMULATIVE_ALPHA)

    for i, month in enumerate(months):
        month_df = df[df["month"] <= month] if cumulative else df[df["month"] == month]

        fig = plt.figure(figsize=(12, 6))
        ax = fig.add_subplot(111, projection="mollweide")

        lon = to_mollweide_longitude(month_df["ra_2000"].to_numpy(dtype=float))
        lat = month_df["dec_2000"].to_numpy(dtype=float)
        freq = month_df["sky_freq_mhz"].to_numpy(dtype=float)

        # Moderate marker size and transparency reduce overplotting clutter.
        scatter = ax.scatter(
            lon,
            lat,
            c=freq,
            cmap="rainbow",
            norm=norm,
            s=marker_size,
            alpha=alpha,
            linewidths=0,
            rasterized=True,
        )

        ax.grid(True, alpha=0.35)
        # Show RA tick labels in 0..360 deg to match standard sky-coordinate notation.
        xtick_degrees = np.arange(-150, 180, 30, dtype=float)
        xtick_labels = [f"{int((180.0 - d) % 360.0)}°" for d in xtick_degrees]
        ax.set_xticks(np.deg2rad(xtick_degrees))
        ax.set_xticklabels(xtick_labels)
        month_label = month.to_timestamp().strftime("%b %Y")
        mode_label = "Cumulative" if cumulative else "Monthly"
        ax.set_title(f"GMRT Observations ({mode_label}) - {month_label}  (N={len(month_df):,})")

        plot_wrapped_line(
            ax,
            gal_lon,
            gal_dec,
            color="black",
            linewidth=2.8,
            linestyle="-",
            alpha=0.95,
            zorder=6,
        )

        field_handles = []
        for field in FIELD_DEFINITIONS:
            handle = plot_field_rectangle(
                ax=ax,
                center_ra_deg=field["ra_deg"],
                center_dec_deg=field["dec_deg"],
                width_deg=field["width_deg"],
                height_deg=field["height_deg"],
                color=field["color"],
                label=field["name"],
            )
            field_handles.append(handle)
        plot_calibrator_sources(ax)
        ax.legend(
            handles=field_handles,
            loc="lower left",
            frameon=True,
            framealpha=0.85,
            fontsize=8,
            title="Survey fields",
            title_fontsize=9,
        )

        cbar = fig.colorbar(scatter, ax=ax, orientation="vertical", pad=0.08, fraction=0.045)
        cbar.set_label("sky_freq1 (MHz)")
        cbar.set_ticks(np.linspace(COLORBAR_MIN_MHZ, COLORBAR_MAX_MHZ, 8))

        # Keep a stable zero-padded frame index for ffmpeg input pattern.
        frame_path = frames_dir / f"frame_{i:05d}.png"
        fig.savefig(frame_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    return len(months)


def encode_movie(frames_dir: Path, output_path: Path, fps: float) -> None:
    """Encode PNG frame sequence into MP4 using ffmpeg."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg is not available in PATH")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_pattern = frames_dir / "frame_%05d.png"

    cmd = [
        ffmpeg_path,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(input_pattern),
        "-c:v",
        "libx264",
        # Ensure even dimensions required by yuv420p/libx264.
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    df = load_data(args.input)

    frame_count = render_frames(
        df=df,
        frames_dir=args.frames_dir,
        dpi=args.dpi,
        marker_size=args.marker_size,
        alpha=args.alpha,
        max_frames=args.max_frames,
        cumulative=args.cumulative,
    )

    encode_movie(args.frames_dir, args.output, args.fps)

    # Clean temporary frame PNGs by default to keep workspace tidy.
    if not args.keep_frames:
        shutil.rmtree(args.frames_dir, ignore_errors=True)

    print(f"Rendered {frame_count} monthly frames")
    print(f"Movie written to: {args.output}")


if __name__ == "__main__":
    main()
