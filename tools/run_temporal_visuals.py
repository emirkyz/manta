#!/usr/bin/env python3
"""
Run all temporal visualizations from a pre-aggregated temporal CSV.

Generates:
  1. Static stacked-area PNG
  2. Static line PNG
  3. Interactive HTML line graph
  4. Interactive HTML violin plot

Usage:
    Set the CSV variable below, then run:
    python tools/run_temporal_visuals.py
"""

import sys
from pathlib import Path

# Ensure the project root is on the path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manta.utils.visualization.topic_temporal_dist import gen_temporal_plots_from_csv
from manta.utils.visualization.create_interactive_temporal import generate_temporal_line_graph
from manta.utils.visualization.create_interactive_violin import generate_interactive_violin_plot


def run_all(csv_path: str):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"ERROR: CSV not found: {csv_path}")
        sys.exit(1)

    table_output_dir = csv_path.parent
    stem = csv_path.stem  # e.g. "dataset_temporal_topic_dist_quarter"
    marker = "_temporal_topic_dist_"
    if marker in stem:
        table_name = stem[: stem.index(marker)]
        time_grouping = stem[stem.index(marker) + len(marker):]
    else:
        table_name = stem
        time_grouping = "period"

    print(f"CSV          : {csv_path}")
    print(f"Table name   : {table_name}")
    print(f"Time grouping: {time_grouping}")
    print(f"Output dir   : {table_output_dir}\n")

    # 1 & 2 — Static PNG plots
    print("=== Static plots ===")
    static_paths = gen_temporal_plots_from_csv(csv_path, plot_types=["stacked_area", "line"])
    for p in static_paths:
        print(f"  ✓ {p.name}")

    # 3 — Interactive HTML line graph
    print("\n=== Interactive line graph ===")
    html_path = table_output_dir / f"{stem}_interactive.html"
    generate_temporal_line_graph(CSV_PATH=str(csv_path), OUTPUT_HTML=str(html_path))
    print(f"  ✓ {html_path.name}")

    # 4 — Interactive HTML violin plot (quarterly CSV only)
    if time_grouping == "quarter":
        print("\n=== Interactive violin plot ===")
        violin_path = generate_interactive_violin_plot(
            W=None, S_matrix=None, datetime_series=None,
            table_output_dir=table_output_dir,
            table_name=table_name,
        )
        print(f"  ✓ {violin_path.name}")
    else:
        print(f"\n[Skipping violin plot — requires 'quarter' grouping, got '{time_grouping}']")

    print("\nDone.")


if __name__ == "__main__":
    CSV = "/Users/emirkarayagiz/Downloads/nutrition_heart_failure_pnmf_bpe_15/nutrition_heart_failure_pnmf_bpe_15_temporal_topic_dist_quarter.csv"

    run_all(CSV)
