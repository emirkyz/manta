"""
Topic metadata distribution visualization.

Produces per-topic top-N distributions for any categorical metadata series
(e.g. journal, affiliation). Supports both count (dominant-topic) and
weighted (normalized W-weight sum) modes.
"""

from pathlib import Path
from typing import Dict, List, Union
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

try:
    from ...utils.analysis import get_dominant_topics
except ImportError:
    from manta.utils.analysis import get_dominant_topics


def gen_metadata_topic_dist(
    W: np.ndarray,
    series: pd.Series,
    label: str,
    output_dir: Union[str, Path],
    table_name: str,
    top_n: int = 10,
    min_score: float = 0.0,
) -> Dict[int, List[dict]]:
    """Generate per-topic top-N distribution for a categorical metadata series.

    Produces a PNG visualization and returns a per-topic dict for the result dict.
    Supports both count mode (dominant-topic assignment) and weighted mode
    (normalized W weights), and combines them into a single ranked list sorted
    by count descending.

    Args:
        W: Document-topic matrix (n_docs x n_topics).
        series: Categorical metadata Series aligned row-for-row with W
                (e.g. journal name or institution per document).
        label: Short name for this metadata type -- used in filenames and titles
               (e.g. "journal" -> "{table_name}_topic_journal_dist.png").
        output_dir: Directory to save the PNG.
        table_name: Dataset/run name prefix for the output filename.
        top_n: Number of top entries to return per topic (default 10).
        min_score: Minimum dominant-topic score; docs below this get label -1
                   and are excluded from count mode (same semantics as temporal).

    Returns:
        Dict mapping topic index (0-based int) to a list of up to top_n dicts:
            [{"value": str, "count": int, "weight": float}, ...]
        Sorted by count descending.

    Raises:
        ValueError: If len(W) != len(series) or W is empty.
    """
    if len(W) != len(series):
        raise ValueError(
            f"W matrix rows ({len(W)}) must match series length ({len(series)}) "
            f"for {label} distribution"
        )
    if W.shape[0] == 0:
        raise ValueError("W matrix is empty")

    n_topics = W.shape[1]

    # Reset index so positional alignment is safe
    series = series.reset_index(drop=True)

    # Drop rows where metadata value is NaN / empty string
    valid_mask = series.notna() & (series.astype(str).str.strip() != "")
    if not valid_mask.all():
        n_dropped = (~valid_mask).sum()
        print(f"[{label}] Skipping {n_dropped} documents with missing {label} values")
        series = series[valid_mask]
        W = W[valid_mask.values]

    if len(W) == 0:
        print(f"[{label}] No documents with valid {label} values -- skipping distribution")
        return {}

    # ---- Count mode (dominant-topic assignment) ----
    dominant_topics = get_dominant_topics(W, min_score=min_score, s_matrix=None)
    count_df = pd.DataFrame({
        "topic": dominant_topics,
        "_meta_value": series.values,
    })
    # Exclude docs with no dominant topic (-1)
    count_df = count_df[count_df["topic"] != -1]

    # ---- Weighted mode (normalized W sum per value per topic) ----
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid divide-by-zero
    W_norm = W / row_sums  # shape: (n_valid_docs, n_topics)

    # ---- Build per-topic result ----
    result: Dict[int, List[dict]] = {}

    for topic_idx in range(n_topics):
        # Count mode: docs whose dominant topic is this topic
        topic_docs_mask = count_df["topic"] == topic_idx
        counts = count_df.loc[topic_docs_mask, "_meta_value"].value_counts()

        # Weighted mode: sum of normalized W[:, topic_idx] per label value
        weight_series = pd.Series(W_norm[:, topic_idx], index=series.values)
        weights = weight_series.groupby(level=0).sum()

        # Merge: use count as primary sort key
        all_values = counts.index.union(weights.index)
        entries = []
        for val in all_values:
            entries.append({
                "value": str(val),
                "count": int(counts.get(val, 0)),
                "weight": float(weights.get(val, 0.0)),
            })

        # Sort by count descending, weight as tiebreaker
        entries.sort(key=lambda x: (x["count"], x["weight"]), reverse=True)
        result[topic_idx] = entries[:top_n]

    # ---- Generate PNG and JSON ----
    _save_metadata_dist_png(result, label, output_dir, table_name, n_topics, top_n)
    _save_metadata_dist_json(result, label, output_dir, table_name)

    return result


def _save_metadata_dist_json(
    result: Dict[int, List[dict]],
    label: str,
    output_dir: Union[str, Path],
    table_name: str,
) -> Path:
    """Save per-topic distribution as JSON alongside the PNG."""
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # Convert int keys to strings for valid JSON
    json_data = {str(topic_idx): entries for topic_idx, entries in result.items()}

    json_path = output_dir_path / f"{table_name}_topic_{label}_dist.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    print(f"[{label}] Distribution JSON saved to: {json_path}")
    return json_path


def _save_metadata_dist_png(
    result: Dict[int, List[dict]],
    label: str,
    output_dir: Union[str, Path],
    table_name: str,
    n_topics: int,
    top_n: int,
) -> Path:
    """Save a grid of horizontal bar charts -- one subplot per topic."""
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # Layout: up to 3 columns
    n_cols = min(3, n_topics)
    n_rows = (n_topics + n_cols - 1) // n_cols
    fig_width = max(6 * n_cols, 12)
    fig_height = max(3 * n_rows, 6)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
    axes = np.array(axes).flatten()  # ensure 1-D even for single topic

    # Color palette -- one color per topic
    palette = list(mcolors.TABLEAU_COLORS.values())

    for topic_idx in range(n_topics):
        ax = axes[topic_idx]
        entries = result.get(topic_idx, [])

        if not entries:
            ax.set_visible(False)
            continue

        values = [e["value"] for e in entries]
        counts = [e["count"] for e in entries]
        color = palette[topic_idx % len(palette)]

        # Horizontal bar chart: longest bar at top
        y_pos = range(len(values) - 1, -1, -1)
        ax.barh(list(y_pos), counts, color=color, alpha=0.8, edgecolor="white")
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(values, fontsize=8)
        ax.set_xlabel("Document count", fontsize=8)
        ax.set_title(f"Topic {topic_idx + 1}", fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.3, linestyle="--")

    # Hide unused subplots
    for idx in range(n_topics, len(axes)):
        axes[idx].set_visible(False)

    label_title = label.capitalize()
    fig.suptitle(
        f"Top {top_n} {label_title}s per Topic",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()

    png_path = output_dir_path / f"{table_name}_topic_{label}_dist.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[{label}] Distribution plot saved to: {png_path}")
    return png_path
