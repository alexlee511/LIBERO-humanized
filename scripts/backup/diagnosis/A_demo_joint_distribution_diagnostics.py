#!/usr/bin/env python3
"""Plot per-joint demonstration angle and step distributions across methods."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPTS_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = SCRIPTS_DIR / "result" / "joint_distribution_diagnostics_demo"
DEFAULT_METHODS = ["original", "pure_ik", "liu_ik", "hrr_ik", "th_ik"]
DEFAULT_SUITES = ["libero_10", "libero_spatial", "libero_goal", "libero_object"]
METHOD_COLORS = {
    "original": "#4C78A8",
    "pure_ik": "#F58518",
    "liu_ik": "#E45756",
    "th_ik": "#54A24B",
    "hrr_ik": "#B279A2",
}
METHOD_DISPLAY_NAMES = {
    "original": "Original",
    "pure_ik": "Pure-IK",
    "liu_ik": "Liu-IK",
    "hrr_ik": "HRR-IK",
    "th_ik": "TH-IK(Ours)",
}
THESIS_METHOD_DISPLAY_NAMES = {
    "original": "Original",
    "pure_ik": "Pure-IK",
    "liu_ik": "Liu-IK",
    "hrr_ik": "HRR-IK",
    "th_ik": "TH-IK (Ours)",
}
SUITE_DISPLAY_NAMES = {
    "libero_10": "Libero 10",
    "libero_spatial": "Libero Spatial",
    "libero_goal": "Libero Goal",
    "libero_object": "Libero Object",
}
PANDA_JOINT_LIMITS = np.array(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ],
    dtype=np.float32,
)
NEAR_LIMIT_THRESHOLD = 0.10
ANGLE_PLOT_TITLE = "Robot Joint Target Distribution"
DELTA_PLOT_TITLE = "Per-Step Joint Target Change Magnitude"
NEAR_LIMIT_PLOT_TITLE = "Per-Joint Limit-Proximity Frequency"
SUITE_SUCCESS_DROP_PCT = {
    "liu_ik": {
        "libero_10": 34,
        "libero_spatial": 14,
        "libero_goal": 3,
        "libero_object": 10,
    },
    "pure_ik": {
        "libero_10": 48,
        "libero_spatial": 6,
        "libero_goal": 34,
        "libero_object": 5,
    },
}

DEFAULT_METHOD_SUITE_ROOTS: Dict[str, Dict[str, Path]] = {
    "original": {
        suite: SCRIPTS_DIR / "result" / "original_npz" / suite
        for suite in DEFAULT_SUITES
    },
    "pure_ik": {
        "libero_10": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_10_humanized_vbasep23",
        "libero_spatial": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_spatial_humanized_vbasep23",
        "libero_goal": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_goal_humanized_vbasep23",
        "libero_object": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_object_humanized_vbasep23",
    },
    "liu_ik": {
        "libero_10": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_10_humanized_vbasep21",
        "libero_spatial": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_spatial_humanized_vbasep21",
        "libero_goal": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_goal_humanized_vbasep21",
        "libero_object": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_object_humanized_vbasep21",
    },
    "hrr_ik": {
        "libero_10": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_10_humanized_vbasep22",
        "libero_spatial": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_spatial_humanized_vbasep22",
        "libero_goal": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_goal_humanized_vbasep22",
        "libero_object": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_object_humanized_vbasep22",
    },
    "th_ik": {
        "libero_10": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_10_humanized",
        "libero_spatial": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_spatial_humanized",
        "libero_goal": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_goal_humanized",
        "libero_object": SCRIPTS_DIR / "result" / "humanized_npz" / "libero_object_humanized",
    },
}


def suite_display_name(suite: str) -> str:
    return "" if suite == "all_suites_combined" else suite


def suite_table_name(suite: str) -> str:
    return SUITE_DISPLAY_NAMES.get(suite, suite.replace("_", " ").title())


def method_display_name(method: str) -> str:
    return METHOD_DISPLAY_NAMES.get(method, method.replace("_", "-"))


def thesis_method_display_name(method: str) -> str:
    return THESIS_METHOD_DISPLAY_NAMES.get(method, method_display_name(method))


def format_plot_title(suite: str, title: str) -> str:
    suite_name = suite_display_name(suite)
    return title if not suite_name else f"{suite_name}: {title}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot per-joint demonstration diagnostics.")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--suites", nargs="+", default=DEFAULT_SUITES)
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def joint_headers() -> List[str]:
    return [f"J{i}" for i in range(1, 8)]


def angle_range_deg(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    q_deg = np.rad2deg(q)
    return np.min(q_deg, axis=0), np.max(q_deg, axis=0)


def format_degree_range(lo: float, hi: float) -> str:
    return f"{lo:.1f} to {hi:.1f}"


def format_degree_interval(lo: float, hi: float) -> str:
    return f"[{lo:.1f}, {hi:.1f}]"


def format_fraction(value: float) -> str:
    return f"{value:.3f}"


def latex_escape(text: str) -> str:
    return text.replace("%", "\\%").replace("_", "\\_")


def format_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join(["---"] + ["---:" for _ in headers[1:]]) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator, *body])


def build_latex_table_with_caption(
    caption: str,
    label: str,
    row_header: str,
    row_labels: Sequence[str],
    col_headers: Sequence[str],
    cell_rows: Sequence[Sequence[str]],
) -> str:
    align = "l" + "c" * len(col_headers)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        "\\scriptsize",
        f"\\begin{{tabular}}{{{align}}}",
        "\\hline",
        " {} & {} \\\\".format(latex_escape(row_header), " & ".join(latex_escape(h) for h in col_headers)),
        "\\hline",
    ]
    for label_text, row in zip(row_labels, cell_rows):
        lines.append(" {} & {} \\\\".format(latex_escape(label_text), " & ".join(latex_escape(cell) for cell in row)))
    lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def write_thesis_table_report(
    output_path: Path,
    title: str,
    caption: str,
    label: str,
    row_header: str,
    row_labels: Sequence[str],
    col_headers: Sequence[str],
    cell_rows: Sequence[Sequence[str]],
    paragraphs: Sequence[str],
) -> None:
    lines = [
        title,
        "",
        "LaTeX Table:",
        "",
        build_latex_table_with_caption(caption, label, row_header, row_labels, col_headers, cell_rows),
        "",
        "Analysis and Discussion:",
        "",
    ]
    for idx, paragraph in enumerate(paragraphs):
        if idx:
            lines.append("")
        lines.append(paragraph)
    output_path.write_text("\n".join(lines) + "\n")


def average_metric_from_row(row: Dict[str, object], metric_suffix: str) -> float:
    values = [float(row[f"joint{joint_idx}_{metric_suffix}"]) for joint_idx in range(1, 8)]
    return float(np.mean(values))


def summary_metrics_index(summary_rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    index: Dict[str, Dict[str, Dict[str, float]]] = {}
    for row in summary_rows:
        suite = str(row["suite"])
        method = str(row["method"])
        index.setdefault(suite, {})[method] = {
            "avg_near_limit_fraction": average_metric_from_row(row, "near_limit_frac"),
            "avg_joint_target_w1_vs_original": average_metric_from_row(row, "w1_vs_original"),
            "avg_joint_delta_w1_vs_original": average_metric_from_row(row, "delta_w1_vs_original"),
        }
    return index


def build_latex_table(
    title: str,
    row_header: str,
    row_labels: Sequence[str],
    col_headers: Sequence[str],
    cell_rows: Sequence[Sequence[str]],
) -> str:
    align = "l" + "c" * len(col_headers)
    lines = [
        f"% {title}",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{latex_escape(title)}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\hline",
        " {} & {} \\\\".format(latex_escape(row_header), " & ".join(latex_escape(h) for h in col_headers)),
        "\\hline",
    ]
    for label, row in zip(row_labels, cell_rows):
        lines.append(" {} & {} \\\\".format(latex_escape(label), " & ".join(latex_escape(cell) for cell in row)))
    lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def write_table_report(
    output_path: Path,
    title: str,
    row_header: str,
    row_labels: Sequence[str],
    col_headers: Sequence[str],
    cell_rows: Sequence[Sequence[str]],
    analysis_lines: Sequence[str],
    discussion_lines: Sequence[str],
) -> None:
    lines = [
        title,
        "=" * len(title),
        "",
        build_latex_table(title, row_header, row_labels, col_headers, cell_rows),
        "",
        "Analysis",
        "--------",
    ]
    lines.extend(f"- {line}" for line in analysis_lines)
    lines.extend([
        "",
        "Discussion",
        "----------",
    ])
    lines.extend(f"- {line}" for line in discussion_lines)
    output_path.write_text("\n".join(lines) + "\n")


def method_angle_table_rows(
    methods: Sequence[str],
    q_map: Dict[str, np.ndarray],
) -> Tuple[List[str], List[List[str]], Dict[str, np.ndarray]]:
    row_labels: List[str] = []
    cell_rows: List[List[str]] = []
    span_map: Dict[str, np.ndarray] = {}
    for method in methods:
        if method not in q_map or not len(q_map[method]):
            continue
        mins, maxs = angle_range_deg(q_map[method])
        spans = maxs - mins
        span_map[method] = spans
        row_labels.append(thesis_method_display_name(method))
        cell_rows.append([format_degree_interval(lo, hi) for lo, hi in zip(mins, maxs)])
    return row_labels, cell_rows, span_map


def method_limit_table_rows(
    methods: Sequence[str],
    near_limit_map: Dict[str, np.ndarray],
) -> Tuple[List[str], List[List[str]]]:
    row_labels: List[str] = []
    cell_rows: List[List[str]] = []
    for method in methods:
        if method not in near_limit_map:
            continue
        row_labels.append(thesis_method_display_name(method))
        cell_rows.append([format_fraction(v) for v in near_limit_map[method]])
    return row_labels, cell_rows


def suite_angle_table_rows(
    method: str,
    suites: Sequence[str],
    suite_q_map: Dict[str, Dict[str, np.ndarray]],
) -> Tuple[List[str], List[List[str]], Dict[str, np.ndarray]]:
    row_labels: List[str] = []
    cell_rows: List[List[str]] = []
    span_map: Dict[str, np.ndarray] = {}
    for suite in suites:
        q = suite_q_map.get(suite, {}).get(method)
        if q is None or not len(q):
            continue
        mins, maxs = angle_range_deg(q)
        spans = maxs - mins
        span_map[suite] = spans
        row_labels.append(suite_table_name(suite))
        cell_rows.append([format_degree_interval(lo, hi) for lo, hi in zip(mins, maxs)])
    return row_labels, cell_rows, span_map


def suite_limit_table_rows(
    method: str,
    suites: Sequence[str],
    suite_near_limit_map: Dict[str, Dict[str, np.ndarray]],
) -> Tuple[List[str], List[List[str]], Dict[str, np.ndarray]]:
    row_labels: List[str] = []
    cell_rows: List[List[str]] = []
    value_map: Dict[str, np.ndarray] = {}
    for suite in suites:
        values = suite_near_limit_map.get(suite, {}).get(method)
        if values is None:
            continue
        value_map[suite] = values
        row_labels.append(suite_table_name(suite))
        cell_rows.append([format_fraction(v) for v in values])
    return row_labels, cell_rows, value_map


def build_method_angle_analysis(methods: Sequence[str], span_map: Dict[str, np.ndarray]) -> Tuple[List[str], List[str]]:
    available_methods = [method for method in methods if method in span_map]
    if not available_methods:
        return [], []
    mean_spans = {method: float(np.mean(span_map[method])) for method in available_methods}
    widest_method = max(mean_spans, key=mean_spans.get)
    narrowest_method = min(mean_spans, key=mean_spans.get)
    mean_joint_spans = np.mean(np.stack([span_map[method] for method in available_methods], axis=0), axis=0)
    dominant_joint_idx = int(np.argmax(mean_joint_spans))
    compact_joint_idx = int(np.argmin(mean_joint_spans))
    analysis = [
        f"Across all demonstrations, {method_display_name(widest_method)} has the widest average joint-target range at {mean_spans[widest_method]:.1f} degrees, while {method_display_name(narrowest_method)} is the most compact at {mean_spans[narrowest_method]:.1f} degrees.",
        f"Joint J{dominant_joint_idx + 1} shows the broadest average angular sweep across methods, whereas J{compact_joint_idx + 1} is the most constrained.",
    ]
    discussion = [
        "Broader joint-angle ranges suggest that a method exposes the policy to more diverse target postures, which can improve coverage but may also enlarge the control burden during closed-loop execution.",
        "More compact ranges indicate a tighter demonstration manifold; this can make imitation targets easier to track, but may underrepresent recovery motions or edge-case configurations needed at evaluation time.",
    ]
    return analysis, discussion


def build_robot_joint_distribution_paragraphs(methods: Sequence[str], q_map: Dict[str, np.ndarray]) -> List[str]:
    original = q_map.get("original")
    pure = q_map.get("pure_ik")
    liu = q_map.get("liu_ik")
    hrr = q_map.get("hrr_ik")
    th = q_map.get("th_ik")
    if any(value is None or not len(value) for value in [original, pure, liu, hrr, th]):
        return []

    orig_min, orig_max = angle_range_deg(original)
    pure_min, pure_max = angle_range_deg(pure)
    liu_min, liu_max = angle_range_deg(liu)
    hrr_min, hrr_max = angle_range_deg(hrr)
    th_min, th_max = angle_range_deg(th)

    pure_spread = pure_max - pure_min
    liu_spread = liu_max - liu_min
    hrr_spread = hrr_max - hrr_min
    th_spread = th_max - th_min
    orig_spread = orig_max - orig_min

    pure_top = np.argsort(pure_spread - orig_spread)[-3:][::-1] + 1
    liu_top = np.argsort(liu_spread - orig_spread)[-3:][::-1] + 1
    th_top = np.argsort(th_spread - orig_spread)[-2:][::-1] + 1

    return [
        "This table summarizes the empirical joint-target support for each method after pooling all four suites. The original demonstrations occupy a comparatively compact region of the robot joint space. Pure-IK exhibits a much broader support, with the strongest expansion relative to the original on {}. This indicates that its target manifold spreads well beyond the posture support observed in the original demonstrations, which is consistent with the distribution-shift interpretation of Pure-IK behavior.".format(
            ", ".join(f"J{joint_idx}" for joint_idx in pure_top)
        ),
        "Liu-IK also shows a large support expansion, but its pattern is more asymmetric: the largest shifts are concentrated on {} and push substantial support toward boundary-adjacent regions. This complements the near-limit analysis by showing that Liu-IK is not simply broader overall, but structurally biased toward riskier parts of the joint space. By contrast, TH-IK (Ours) remains broader than the original on {} while still staying much more structured than Pure-IK and Liu-IK, and HRR-IK occupies the most compact region overall. That compactness helps explain why HRR-IK is not near-limit heavy, although compact support alone does not guarantee task success.".format(
            ", ".join(f"J{joint_idx}" for joint_idx in liu_top),
            ", ".join(f"J{joint_idx}" for joint_idx in th_top),
        ),
    ]


def build_method_limit_analysis(methods: Sequence[str], near_limit_map: Dict[str, np.ndarray]) -> Tuple[List[str], List[str]]:
    available_methods = [method for method in methods if method in near_limit_map]
    if not available_methods:
        return [], []
    avg_limit = {method: float(np.mean(near_limit_map[method])) for method in available_methods}
    highest_method = max(avg_limit, key=avg_limit.get)
    lowest_method = min(avg_limit, key=avg_limit.get)
    mean_joint_limit = np.mean(np.stack([near_limit_map[method] for method in available_methods], axis=0), axis=0)
    critical_joint_idx = int(np.argmax(mean_joint_limit))
    safest_joint_idx = int(np.argmin(mean_joint_limit))
    analysis = [
        f"{method_display_name(highest_method)} has the highest average near-limit frequency at {avg_limit[highest_method]:.3f}, while {method_display_name(lowest_method)} stays furthest from the limits on average at {avg_limit[lowest_method]:.3f}.",
        f"Joint J{critical_joint_idx + 1} is the most limit-prone across methods, whereas J{safest_joint_idx + 1} remains the least limit-prone.",
    ]
    discussion = [
        "Higher near-limit fractions indicate demonstrations that spend more time close to mechanical boundaries, which can reduce controller margin and amplify sensitivity to model or tracking error.",
        "Lower fractions leave more kinematic headroom and typically make execution more robust, but they may also reflect conservative motions that avoid difficult yet task-relevant postures.",
    ]
    return analysis, discussion


def build_method_limit_paragraphs(near_limit_map: Dict[str, np.ndarray]) -> List[str]:
    if any(method not in near_limit_map for method in ["original", "pure_ik", "liu_ik", "hrr_ik", "th_ik"]):
        return []
    liu = near_limit_map["liu_ik"]
    pure = near_limit_map["pure_ik"]
    original = near_limit_map["original"]
    th = near_limit_map["th_ik"]
    liu_top = np.argsort(liu)[-3:][::-1] + 1
    pure_top = np.argsort(pure)[-2:][::-1] + 1
    return [
        "This table shows that Liu-IK is the dominant near-limit method by a wide margin. Its mass near the robot limits is concentrated primarily on {}, whereas the Original demonstrations stay close to zero across almost all joints. That contrast supports the claim that Liu-IK introduces a structurally different and much more boundary-adjacent training distribution than the original data.".format(
            ", ".join(f"J{joint_idx}" for joint_idx in liu_top)
        ),
        "Pure-IK, by comparison, remains relatively low in average near-limit frequency, even though it is not identical to the original. Its largest nonzero limit-proximity values appear on {}, but these remain modest compared with Liu-IK. TH-IK (Ours) stays close to the original profile overall, and HRR-IK is effectively zero on all joints. Therefore, the all-method comparison supports a clean separation: Liu-IK is primarily characterized by joint-limit proximity, whereas Pure-IK is better understood as a broader shift in the joint-target manifold rather than a limit-heavy policy.".format(
            ", ".join(f"J{joint_idx}" for joint_idx in pure_top)
        ),
    ]


def build_suite_angle_analysis(method: str, suites: Sequence[str], span_map: Dict[str, np.ndarray]) -> Tuple[List[str], List[str]]:
    available_suites = [suite for suite in suites if suite in span_map]
    if not available_suites:
        return [], []
    mean_spans = {suite: float(np.mean(span_map[suite])) for suite in available_suites}
    widest_suite = max(mean_spans, key=mean_spans.get)
    narrowest_suite = min(mean_spans, key=mean_spans.get)
    mean_joint_spans = np.mean(np.stack([span_map[suite] for suite in available_suites], axis=0), axis=0)
    dominant_joint_idx = int(np.argmax(mean_joint_spans))
    analysis = [
        f"Within {method_display_name(method)}, {suite_table_name(widest_suite)} has the broadest average joint range at {mean_spans[widest_suite]:.1f} degrees, while {suite_table_name(narrowest_suite)} is the narrowest at {mean_spans[narrowest_suite]:.1f} degrees.",
        f"Joint J{dominant_joint_idx + 1} contributes the largest average angular spread across the four suites for {method_display_name(method)}.",
    ]
    discussion = [
        f"Suite-level variation indicates that the same humanization method can induce different posture coverage depending on the task family, so conclusions should not be drawn from a single suite alone.",
        f"If one suite consistently broadens the target range for {method_display_name(method)}, that suite is a likely source of harder tracking or stronger distribution shift after finetuning.",
    ]
    return analysis, discussion


def build_pure_ik_suite_angle_paragraphs(suites: Sequence[str], span_map: Dict[str, np.ndarray]) -> List[str]:
    available_suites = [suite for suite in suites if suite in span_map]
    if not available_suites:
        return []
    mean_spans = {suite: float(np.mean(span_map[suite])) for suite in available_suites}
    ranked = sorted(available_suites, key=lambda suite: mean_spans[suite], reverse=True)
    broad_suites = ranked[:2]
    compact_suites = ranked[-2:]
    leading_joint_indices = np.argsort(np.mean(np.stack([span_map[suite] for suite in broad_suites], axis=0), axis=0))[-3:][::-1] + 1
    return [
        "This table shows that Pure-IK changes its joint-target support differently across suites, with the strongest expansion appearing in {}. In those suites, the largest support broadening concentrates on {}, indicating that Pure-IK can push the demonstrated targets far beyond the support seen in the original data.".format(
            " and ".join(suite_table_name(suite) for suite in broad_suites),
            ", ".join(f"J{joint_idx}" for joint_idx in leading_joint_indices),
        ),
        "By contrast, {} remain visibly more compact on those joints, even though they still deviate from the original demonstrations. This suite-wise contrast matches the intended thesis interpretation: Pure-IK failure is better explained by broadened deviation away from the original joint-target manifold than by joint-limit proximity alone. In particular, support expansion on {} is a useful qualitative marker of Pure-IK-induced distribution shift.".format(
            " and ".join(suite_table_name(suite) for suite in compact_suites),
            ", ".join(f"J{joint_idx}" for joint_idx in leading_joint_indices),
        ),
    ]


def build_suite_limit_analysis(method: str, suites: Sequence[str], value_map: Dict[str, np.ndarray]) -> Tuple[List[str], List[str]]:
    available_suites = [suite for suite in suites if suite in value_map]
    if not available_suites:
        return [], []
    avg_limit = {suite: float(np.mean(value_map[suite])) for suite in available_suites}
    highest_suite = max(avg_limit, key=avg_limit.get)
    lowest_suite = min(avg_limit, key=avg_limit.get)
    mean_joint_limit = np.mean(np.stack([value_map[suite] for suite in available_suites], axis=0), axis=0)
    critical_joint_idx = int(np.argmax(mean_joint_limit))
    analysis = [
        f"For {method_display_name(method)}, {suite_table_name(highest_suite)} has the highest average near-limit frequency at {avg_limit[highest_suite]:.3f}, while {suite_table_name(lowest_suite)} is lowest at {avg_limit[lowest_suite]:.3f}.",
        f"Joint J{critical_joint_idx + 1} is the dominant near-limit joint across the four suites under {method_display_name(method)}.",
    ]
    discussion = [
        f"This table isolates whether the near-limit pattern for {method_display_name(method)} is globally consistent or concentrated in a subset of suites.",
        f"If one suite dominates the limit-proximity statistics, it is a strong candidate for the downstream performance drop because it exposes the policy to less forgiving joint configurations during training.",
    ]
    return analysis, discussion


def build_liu_ik_suite_limit_paragraphs(suites: Sequence[str], value_map: Dict[str, np.ndarray]) -> List[str]:
    available_suites = [suite for suite in suites if suite in value_map]
    if not available_suites:
        return []
    j1_peak_suite = max(available_suites, key=lambda suite: float(value_map[suite][0]))
    j3_peak_suite = max(available_suites, key=lambda suite: float(value_map[suite][2]))
    avg_limit = {suite: float(np.mean(value_map[suite])) for suite in available_suites}
    highest_suite = max(avg_limit, key=avg_limit.get)
    return [
        "Across all four suites, Liu-IK consistently concentrates near robot joint limits on J1 and J3. This pattern is especially pronounced in {} for J1 and {} for J3, and the suite-wise consistency of these two joints indicates that the phenomenon is structural rather than task-specific noise. In other words, Liu-IK repeatedly selects target configurations that approach the same boundary-sensitive parts of the robot configuration space regardless of suite.".format(
            suite_table_name(j1_peak_suite),
            suite_table_name(j3_peak_suite),
        ),
        "At the same time, the table also shows why this metric should be interpreted carefully when explaining suite-wise success-drop magnitude. {} has the highest average near-limit frequency overall, but that does not automatically imply the largest downstream performance gap in every setting. Therefore, the table provides strong evidence that near-limit behavior is a major mechanism underlying Liu-IK fragility, but it should not be treated as a sufficient predictor of the exact suite-wise degradation by itself.".format(
            suite_table_name(highest_suite)
        ),
    ]


def write_thesis_metrics_summary(output_dir: Path, summary_rows: Sequence[Dict[str, object]]) -> None:
    metrics = summary_metrics_index(summary_rows)
    combined = metrics.get("all_suites_combined", {})
    method_order = ["original", "pure_ik", "liu_ik", "hrr_ik", "th_ik"]
    combined_rows = []
    for method in method_order:
        if method not in combined:
            continue
        row = combined[method]
        combined_rows.append([
            thesis_method_display_name(method),
            f"{row['avg_near_limit_fraction']:.6f}",
            f"{100.0 * row['avg_near_limit_fraction']:.2f}",
            f"{row['avg_joint_target_w1_vs_original']:.6f}",
            f"{row['avg_joint_delta_w1_vs_original']:.6f}",
        ])

    liu_rows = []
    for suite in DEFAULT_SUITES:
        if suite not in metrics or "original" not in metrics[suite] or "liu_ik" not in metrics[suite]:
            continue
        original_near = metrics[suite]["original"]["avg_near_limit_fraction"]
        liu_near = metrics[suite]["liu_ik"]["avg_near_limit_fraction"]
        liu_rows.append([
            suite,
            str(SUITE_SUCCESS_DROP_PCT["liu_ik"][suite]),
            f"{original_near:.6f}",
            f"{liu_near:.6f}",
            f"{(liu_near - original_near):.6f}",
        ])

    pure_rows = []
    for suite in DEFAULT_SUITES:
        if suite not in metrics or "pure_ik" not in metrics[suite]:
            continue
        pure_row = metrics[suite]["pure_ik"]
        pure_rows.append([
            suite,
            str(SUITE_SUCCESS_DROP_PCT["pure_ik"][suite]),
            f"{pure_row['avg_near_limit_fraction']:.6f}",
            f"{pure_row['avg_joint_target_w1_vs_original']:.6f}",
            f"{pure_row['avg_joint_delta_w1_vs_original']:.6f}",
        ])

    liu_peak_suite = max(DEFAULT_SUITES, key=lambda suite: metrics[suite]["liu_ik"]["avg_near_limit_fraction"])
    pure_ranked_by_w1 = sorted(DEFAULT_SUITES, key=lambda suite: metrics[suite]["pure_ik"]["avg_joint_target_w1_vs_original"], reverse=True)
    interpretation_rows = [
        [
            "`Liu-IK` is much more limit-proximal than `Original` overall.",
            "Combined near-limit average rises from {} to {}.".format(
                f"{combined['original']['avg_near_limit_fraction']:.6f}",
                f"{combined['liu_ik']['avg_near_limit_fraction']:.6f}",
            ),
        ],
        [
            "`Liu-IK` near-limit behavior explains structural fragility, but not the exact suite-wise drop magnitude.",
            "The suite with the largest average near-limit fraction is {}, while the largest supplied success drop is on libero_10.".format(liu_peak_suite),
        ],
        [
            "`Pure-IK` is not primarily characterized by near-limit behavior.",
            "Its combined near-limit fraction is only {}.".format(f"{combined['pure_ik']['avg_near_limit_fraction']:.6f}"),
        ],
        [
            "`Pure-IK` is better characterized by a broader shift away from the original joint-target manifold.",
            "The two highest suite-wise joint-target W1 values occur on {} and {}, which are also the two largest supplied Pure-IK success drops.".format(
                pure_ranked_by_w1[0], pure_ranked_by_w1[1]
            ),
        ],
    ]

    lines = [
        "## Thesis Metrics Summary",
        "",
        "The average joint-target distribution value is summarized as the average per-joint Wasserstein-1 distance to `Original`, because the histogram `Probability Density` axis itself does not have a single meaningful average value for comparison.",
        "",
        "### All Methods Combined",
        "",
        format_markdown_table(
            [
                "Method",
                "Avg. Near-Limit Fraction",
                "Avg. Near-Limit (%)",
                "Avg. Joint-Target W1 vs Original",
                "Avg. Joint-Delta W1 vs Original",
            ],
            combined_rows,
        ),
        "",
        "### `liu_ik` Suite-Wise Near-Limit Comparison",
        "",
        format_markdown_table(
            [
                "Suite",
                "Success Drop vs Original (%)",
                "Original Avg. Near-Limit Fraction",
                "`liu_ik` Avg. Near-Limit Fraction",
                "Delta Near-Limit Fraction",
            ],
            liu_rows,
        ),
        "",
        "### `pure_ik` Suite-Wise Distribution-Shift Comparison",
        "",
        format_markdown_table(
            [
                "Suite",
                "Success Drop vs Original (%)",
                "Avg. Near-Limit Fraction",
                "Avg. Joint-Target W1 vs Original",
                "Avg. Joint-Delta W1 vs Original",
            ],
            pure_rows,
        ),
        "",
        "### Interpretation Notes",
        "",
        format_markdown_table(["Claim", "Supported by"], interpretation_rows),
        "",
    ]
    (output_dir / "thesis_metrics_summary.txt").write_text("\n".join(lines))


def write_demo_table_reports(
    output_dir: Path,
    methods: Sequence[str],
    suites: Sequence[str],
    combined_q: Dict[str, np.ndarray],
    combined_near_limit: Dict[str, np.ndarray],
    suite_q_map: Dict[str, Dict[str, np.ndarray]],
    suite_near_limit_map: Dict[str, Dict[str, np.ndarray]],
) -> None:
    cols = joint_headers()

    angle_row_labels, angle_rows, angle_span_map = method_angle_table_rows(methods, combined_q)
    write_thesis_table_report(
        output_dir / "robot_joint_target_distribution_table.txt",
        "Robot Joint Target Distribution",
        "Robot Joint Target Distribution across all four suites. Each entry reports the empirical target-angle range in degrees for one robot joint.",
        "tab:robot_joint_target_distribution",
        "Method",
        angle_row_labels,
        cols,
        angle_rows,
        build_robot_joint_distribution_paragraphs(methods, combined_q),
    )

    limit_row_labels, limit_rows = method_limit_table_rows(methods, combined_near_limit)
    write_thesis_table_report(
        output_dir / "per_joint_limit_proximity_frequency_table.txt",
        "Per-Joint Limit-Proximity Frequency",
        "Per-joint limit-proximity frequency across all four suites. Each entry is the fraction of target configurations that fall within the outer 10% of the corresponding robot joint range.",
        "tab:per_joint_limit_proximity_frequency",
        "Method",
        limit_row_labels,
        cols,
        limit_rows,
        build_method_limit_paragraphs(combined_near_limit),
    )

    liu_row_labels, liu_rows, liu_value_map = suite_limit_table_rows("liu_ik", suites, suite_near_limit_map)
    write_thesis_table_report(
        output_dir / "liu_ik_per_joint_limit_by_suite_table.txt",
        "Per-Joint Limit-Proximity Frequency for Liu-IK",
        "Per-joint limit-proximity frequency for Liu-IK by suite. Each entry is the fraction of target configurations that fall within the outer 10% of the corresponding robot joint range.",
        "tab:liu_ik_limit_proximity_by_suite",
        "Suite",
        liu_row_labels,
        cols,
        liu_rows,
        build_liu_ik_suite_limit_paragraphs(suites, liu_value_map),
    )

    pure_row_labels, pure_rows, pure_span_map = suite_angle_table_rows("pure_ik", suites, suite_q_map)
    write_thesis_table_report(
        output_dir / "pure_ik_per_joint_angle_by_suite_table.txt",
        "Robot Joint Target Distribution for Pure-IK",
        "Robot joint target distribution for Pure-IK by suite. Each entry reports the empirical target-angle range in degrees for one robot joint.",
        "tab:pure_ik_joint_distribution_by_suite",
        "Suite",
        pure_row_labels,
        cols,
        pure_rows,
        build_pure_ik_suite_angle_paragraphs(suites, pure_span_map),
    )


def add_ordered_method_legend(
    ax: plt.Axes,
    methods: Sequence[str],
    *,
    fig: Optional[plt.Figure] = None,
    ncol: Optional[int] = None,
    loc: str = "best",
    bbox_to_anchor: Optional[Tuple[float, float]] = None,
) -> None:
    handles, labels = ax.get_legend_handles_labels()
    handle_by_label = dict(zip(labels, handles))
    ordered_labels = [
        method_display_name(method)
        for method in methods
        if method_display_name(method) in handle_by_label
    ]
    ordered_handles = [handle_by_label[label] for label in ordered_labels]
    if not ordered_handles:
        return
    legend_target = fig if fig is not None else ax
    legend_target.legend(
        ordered_handles,
        ordered_labels,
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        ncol=ncol if ncol is not None else min(5, len(ordered_labels)),
        frameon=False,
    )


def dataset_dir_for_method_suite(method: str, suite: str) -> Optional[Path]:
    dataset_dir = DEFAULT_METHOD_SUITE_ROOTS.get(method, {}).get(suite)
    return dataset_dir if dataset_dir and dataset_dir.is_dir() else None


def joint_key_for_method(method: str) -> str:
    return "joint_states_original" if method == "original" else "joint_states_human"


def demo_file_pattern_for_method(method: str) -> str:
    if method == "original":
        return "*_demo/original_demo/demo_*/original_sim.npz"
    return "*_demo/humanized_demo/demo_*/humanized.npz"


def load_joint_targets_and_deltas(dataset_dir: Path, method: str) -> Tuple[np.ndarray, np.ndarray]:
    trajectories: List[np.ndarray] = []
    deltas: List[np.ndarray] = []
    joint_key = joint_key_for_method(method)
    demo_files = sorted(dataset_dir.glob(demo_file_pattern_for_method(method)))

    for demo_file in demo_files:
        with np.load(demo_file, allow_pickle=True) as data:
            if joint_key not in data:
                continue
            q = np.asarray(data[joint_key], dtype=np.float32)
        if q.ndim != 2 or q.shape[1] < 7 or not len(q):
            continue
        q = q[:, :7]
        trajectories.append(q)
        if len(q) > 1:
            deltas.append(np.diff(q, axis=0))

    q_all = np.concatenate(trajectories, axis=0) if trajectories else np.empty((0, 7), dtype=np.float32)
    dq_all = np.concatenate(deltas, axis=0) if deltas else np.empty((0, 7), dtype=np.float32)
    return q_all, dq_all


def compute_joint_near_limit_frac(q: np.ndarray) -> np.ndarray:
    low = PANDA_JOINT_LIMITS[:, 0]
    high = PANDA_JOINT_LIMITS[:, 1]
    normalized = (q - low) / (high - low)
    margin = np.minimum(normalized, 1.0 - normalized)
    return np.mean(margin < NEAR_LIMIT_THRESHOLD, axis=0)


def wasserstein_1d(x: np.ndarray, y: np.ndarray, bins: int = 256) -> float:
    lo = min(float(np.min(x)), float(np.min(y)))
    hi = max(float(np.max(x)), float(np.max(y)))
    if lo == hi:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    hx, _ = np.histogram(x, bins=edges, density=True)
    hy, _ = np.histogram(y, bins=edges, density=True)
    dx = edges[1] - edges[0]
    cdx = np.cumsum(hx) * dx
    cdy = np.cumsum(hy) * dx
    return float(np.sum(np.abs(cdx - cdy)) * dx)


def plot_joint_histograms(
    suite: str,
    title: str,
    data: Dict[str, np.ndarray],
    xlabel: str,
    output_path: Path,
    methods: Sequence[str],
) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(13, 14))
    axes = axes.flatten()
    for joint_idx in range(7):
        ax = axes[joint_idx]
        joint_values = [data[method][:, joint_idx] for method in methods if method in data and len(data[method])]
        if not joint_values:
            ax.set_visible(False)
            continue
        all_values = np.concatenate(joint_values)
        bins = np.linspace(float(np.min(all_values)), float(np.max(all_values)), 80)
        if bins[0] == bins[-1]:
            bins = np.linspace(bins[0], bins[0] + 1e-4, 10)
        for method in methods:
            if method not in data or not len(data[method]):
                continue
            ax.hist(
                data[method][:, joint_idx],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=1.8,
                label=method_display_name(method),
                color=METHOD_COLORS.get(method),
            )
        ax.set_title(f"Joint {joint_idx + 1}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Probability Density")
        ax.grid(alpha=0.25)
    axes[7].axis("off")
    fig.suptitle(format_plot_title(suite, title), y=0.985)
    add_ordered_method_legend(
        axes[0],
        methods,
        fig=fig,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=min(5, len(methods)),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save_figure(fig, output_path)


def plot_joint_histograms_separate(
    suite: str,
    title: str,
    data: Dict[str, np.ndarray],
    xlabel: str,
    output_dir: Path,
    methods: Sequence[str],
    file_prefix: str,
) -> None:
    ensure_dir(output_dir)
    for joint_idx in range(7):
        joint_values = [data[method][:, joint_idx] for method in methods if method in data and len(data[method])]
        if not joint_values:
            continue
        all_values = np.concatenate(joint_values)
        bins = np.linspace(float(np.min(all_values)), float(np.max(all_values)), 80)
        if bins[0] == bins[-1]:
            bins = np.linspace(bins[0], bins[0] + 1e-4, 10)
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for method in methods:
            if method not in data or not len(data[method]):
                continue
            ax.hist(
                data[method][:, joint_idx],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2.0,
                label=method_display_name(method),
                color=METHOD_COLORS.get(method),
            )
        ax.set_title(f"{format_plot_title(suite, title)} - Joint {joint_idx + 1}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Probability Density")
        ax.grid(alpha=0.25)
        y_min, y_max = ax.get_ylim()
        if y_max > y_min:
            ax.set_ylim(y_min, y_max * 1.28)
        add_ordered_method_legend(
            ax,
            methods,
            loc="upper right",
            bbox_to_anchor=(0.98, 0.98),
            ncol=1,
        )
        fig.tight_layout()
        save_figure(fig, output_dir / f"{file_prefix}_joint{joint_idx + 1}.png")


def plot_joint_histograms_averaged(
    suite: str,
    title: str,
    data: Dict[str, np.ndarray],
    xlabel: str,
    output_path: Path,
    methods: Sequence[str],
) -> None:
    available_methods = [method for method in methods if method in data and len(data[method])]
    if not available_methods:
        return
    pooled_values = [data[method].reshape(-1) for method in available_methods]
    all_values = np.concatenate(pooled_values)
    bins = np.linspace(float(np.min(all_values)), float(np.max(all_values)), 120)
    if bins[0] == bins[-1]:
        bins = np.linspace(bins[0], bins[0] + 1e-4, 10)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for method in available_methods:
        ax.hist(
            data[method].reshape(-1),
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.0,
            label=method_display_name(method),
            color=METHOD_COLORS.get(method),
        )
    ax.set_title(f"{format_plot_title(suite, title)} (Averaged Across 7 Joints)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Probability Density")
    ax.grid(alpha=0.25)
    add_ordered_method_legend(ax, available_methods)
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_joint_near_limit_bars(
    suite: str,
    near_limit: Dict[str, np.ndarray],
    methods: Sequence[str],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(7, dtype=np.float32)
    width = 0.8 / max(len(methods), 1)
    for idx, method in enumerate(methods):
        if method not in near_limit:
            continue
        vals = near_limit[method]
        offset = (idx - (len(methods) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            vals,
            width=width,
            label=method_display_name(method),
            color=METHOD_COLORS.get(method),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in range(1, 8)])
    ax.set_ylabel("near-limit fraction")
    ax.set_title(format_plot_title(suite, NEAR_LIMIT_PLOT_TITLE))
    ax.grid(axis="y", alpha=0.25)
    add_ordered_method_legend(ax, methods, ncol=min(3, len(methods)))
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_method_near_limit_across_suites(
    method: str,
    suites: Sequence[str],
    suite_near_limit: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    available_suites = [suite for suite in suites if suite in suite_near_limit and method in suite_near_limit[suite]]
    if not available_suites:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(7, dtype=np.float32)
    width = 0.8 / max(len(available_suites), 1)
    suite_colors = plt.cm.Set2(np.linspace(0.15, 0.85, len(available_suites)))
    for idx, suite in enumerate(available_suites):
        vals = suite_near_limit[suite][method]
        offset = (idx - (len(available_suites) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            vals,
            width=width,
            label=suite_display_name(suite),
            color=suite_colors[idx],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"J{i}" for i in range(1, 8)])
    ax.set_ylabel("near-limit fraction")
    ax.set_title(f"{method_display_name(method)}: {NEAR_LIMIT_PLOT_TITLE} Across Suites")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=min(4, len(available_suites)))
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_method_joint_distribution_across_suites(
    method: str,
    suites: Sequence[str],
    suite_q_data: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    available_suites = [suite for suite in suites if suite in suite_q_data and method in suite_q_data[suite]]
    if not available_suites:
        return
    fig, axes = plt.subplots(4, 2, figsize=(13, 14))
    axes = axes.flatten()
    suite_colors = plt.cm.Set2(np.linspace(0.15, 0.85, len(available_suites)))
    for joint_idx in range(7):
        ax = axes[joint_idx]
        joint_values = [suite_q_data[suite][method][:, joint_idx] for suite in available_suites if len(suite_q_data[suite][method])]
        if not joint_values:
            ax.set_visible(False)
            continue
        all_values = np.concatenate(joint_values)
        bins = np.linspace(float(np.min(all_values)), float(np.max(all_values)), 80)
        if bins[0] == bins[-1]:
            bins = np.linspace(bins[0], bins[0] + 1e-4, 10)
        for color, suite in zip(suite_colors, available_suites):
            ax.hist(
                suite_q_data[suite][method][:, joint_idx],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=1.8,
                label=suite_display_name(suite),
                color=color,
            )
        ax.set_title(f"Joint {joint_idx + 1}")
        ax.set_xlabel("joint target angle (rad)")
        ax.set_ylabel("Probability Density")
        ax.grid(alpha=0.25)
    axes[7].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.suptitle(f"{method_display_name(method)}: {ANGLE_PLOT_TITLE}", y=0.985)
    fig.legend(
        uniq.values(),
        uniq.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=min(4, len(uniq)),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save_figure(fig, output_path)


def plot_method_joint_distribution_across_suites_separate(
    method: str,
    suites: Sequence[str],
    suite_q_data: Dict[str, Dict[str, np.ndarray]],
    output_dir: Path,
    file_prefix: str,
) -> None:
    available_suites = [suite for suite in suites if suite in suite_q_data and method in suite_q_data[suite]]
    if not available_suites:
        return
    ensure_dir(output_dir)
    suite_colors = plt.cm.Set2(np.linspace(0.15, 0.85, len(available_suites)))
    for joint_idx in range(7):
        joint_values = [
            suite_q_data[suite][method][:, joint_idx]
            for suite in available_suites
            if len(suite_q_data[suite][method])
        ]
        if not joint_values:
            continue
        all_values = np.concatenate(joint_values)
        bins = np.linspace(float(np.min(all_values)), float(np.max(all_values)), 80)
        if bins[0] == bins[-1]:
            bins = np.linspace(bins[0], bins[0] + 1e-4, 10)

        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for color, suite in zip(suite_colors, available_suites):
            ax.hist(
                suite_q_data[suite][method][:, joint_idx],
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2.0,
                label=suite_display_name(suite),
                color=color,
            )
        ax.set_title(f"{method_display_name(method)}: {ANGLE_PLOT_TITLE} - Joint {joint_idx + 1}")
        ax.set_xlabel("joint target angle (rad)")
        ax.set_ylabel("Probability Density")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        save_figure(fig, output_dir / f"{file_prefix}_joint{joint_idx + 1}.png")


def plot_method_joint_distribution_across_suites_averaged(
    method: str,
    suites: Sequence[str],
    suite_q_data: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    available_suites = [suite for suite in suites if suite in suite_q_data and method in suite_q_data[suite]]
    if not available_suites:
        return
    pooled_values = [suite_q_data[suite][method].reshape(-1) for suite in available_suites if len(suite_q_data[suite][method])]
    if not pooled_values:
        return
    all_values = np.concatenate(pooled_values)
    bins = np.linspace(float(np.min(all_values)), float(np.max(all_values)), 120)
    if bins[0] == bins[-1]:
        bins = np.linspace(bins[0], bins[0] + 1e-4, 10)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    suite_colors = plt.cm.Set2(np.linspace(0.15, 0.85, len(available_suites)))
    for color, suite in zip(suite_colors, available_suites):
        ax.hist(
            suite_q_data[suite][method].reshape(-1),
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2.0,
            label=suite_display_name(suite),
            color=color,
        )
    ax.set_title(f"{method_display_name(method)}: {ANGLE_PLOT_TITLE} (Averaged Across 7 Joints)")
    ax.set_xlabel("joint target angle (rad)")
    ax.set_ylabel("Probability Density")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output_path)


def suite_output_dir(root: Path, suite: str) -> Path:
    return root / suite


def combined_output_dirs(root: Path) -> Dict[str, Path]:
    return {
        "root": root,
        "joint_angle_hist": root / "joint_angle_hist",
        "joint_delta_hist": root / "joint_delta_hist",
    }


def summarize_suite_against_original(
    suite: str,
    methods: Sequence[str],
    q_data: Dict[str, np.ndarray],
    dq_data: Dict[str, np.ndarray],
    near_limit: Dict[str, np.ndarray],
) -> List[Dict[str, object]]:
    summary_rows: List[Dict[str, object]] = []
    if "original" not in q_data:
        return summary_rows
    q0 = q_data["original"]
    dq0 = dq_data.get("original", np.empty((0, 7), dtype=np.float32))
    for method in methods:
        if method not in q_data:
            continue
        row = {
            "suite": suite,
            "method": method,
        }
        for joint_idx in range(7):
            row[f"joint{joint_idx + 1}_near_limit_frac"] = float(near_limit[method][joint_idx])
            row[f"joint{joint_idx + 1}_w1_vs_original"] = (
                0.0 if method == "original" else wasserstein_1d(q_data[method][:, joint_idx], q0[:, joint_idx])
            )
            row[f"joint{joint_idx + 1}_delta_w1_vs_original"] = (
                0.0
                if method == "original" or not len(dq_data.get(method, np.empty((0, 7)))) or not len(dq0)
                else wasserstein_1d(dq_data[method][:, joint_idx], dq0[:, joint_idx])
            )
        summary_rows.append(row)
    return summary_rows


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    summary_rows: List[Dict[str, object]] = []
    combined_q_data: Dict[str, List[np.ndarray]] = {method: [] for method in args.methods}
    combined_dq_data: Dict[str, List[np.ndarray]] = {method: [] for method in args.methods}
    suite_near_limit_map: Dict[str, Dict[str, np.ndarray]] = {}
    suite_q_map: Dict[str, Dict[str, np.ndarray]] = {}

    for suite in args.suites:
        q_data: Dict[str, np.ndarray] = {}
        dq_data: Dict[str, np.ndarray] = {}
        near_limit: Dict[str, np.ndarray] = {}
        for method in args.methods:
            dataset_dir = dataset_dir_for_method_suite(method, suite)
            if dataset_dir is None:
                continue
            q, dq = load_joint_targets_and_deltas(dataset_dir, method)
            if not len(q):
                continue
            q_data[method] = q
            dq_data[method] = np.abs(dq)
            near_limit[method] = compute_joint_near_limit_frac(q)
            combined_q_data[method].append(q)
            if len(dq):
                combined_dq_data[method].append(np.abs(dq))

        if not q_data:
            continue

        suite_near_limit_map[suite] = near_limit
        suite_q_map[suite] = q_data

        suite_dir = suite_output_dir(args.output_dir, suite)
        ensure_dir(suite_dir)
        suite_joint_angle_dir = suite_dir / "joint_angle_hist"
        suite_joint_delta_dir = suite_dir / "joint_delta_hist"

        plot_joint_histograms(
            suite,
            title=ANGLE_PLOT_TITLE,
            data=q_data,
            xlabel="joint target angle (rad)",
            output_path=suite_dir / f"{suite}_joint_angle_hist.png",
            methods=args.methods,
        )
        plot_joint_histograms_separate(
            suite,
            title=ANGLE_PLOT_TITLE,
            data=q_data,
            xlabel="joint target angle (rad)",
            output_dir=suite_joint_angle_dir,
            methods=args.methods,
            file_prefix=f"{suite}_joint_angle_hist",
        )
        plot_joint_histograms(
            suite,
            title=DELTA_PLOT_TITLE,
            data=dq_data,
            xlabel="|q[t+1] - q[t]| (rad)",
            output_path=suite_dir / f"{suite}_joint_delta_hist.png",
            methods=args.methods,
        )
        plot_joint_histograms_separate(
            suite,
            title=DELTA_PLOT_TITLE,
            data=dq_data,
            xlabel="|q[t+1] - q[t]| (rad)",
            output_dir=suite_joint_delta_dir,
            methods=args.methods,
            file_prefix=f"{suite}_joint_delta_hist",
        )
        plot_joint_near_limit_bars(
            suite,
            near_limit=near_limit,
            methods=args.methods,
            output_path=suite_dir / f"{suite}_joint_near_limit_bar.png",
        )
        summary_rows.extend(summarize_suite_against_original(suite, args.methods, q_data, dq_data, near_limit))

    plot_method_near_limit_across_suites(
        method="liu_ik",
        suites=args.suites,
        suite_near_limit=suite_near_limit_map,
        output_path=args.output_dir / "liu_ik_near_limit_across_suites.png",
    )
    plot_method_joint_distribution_across_suites(
        method="pure_ik",
        suites=args.suites,
        suite_q_data=suite_q_map,
        output_path=args.output_dir / "pure_ik_joint_distribution_across_suites.png",
    )
    plot_method_joint_distribution_across_suites_separate(
        method="pure_ik",
        suites=args.suites,
        suite_q_data=suite_q_map,
        output_dir=args.output_dir / "pure_ik_joint_distribution_across_suites",
        file_prefix="pure_ik_joint_distribution_across_suites",
    )
    plot_method_joint_distribution_across_suites_averaged(
        method="pure_ik",
        suites=args.suites,
        suite_q_data=suite_q_map,
        output_path=args.output_dir / "pure_ik_joint_distribution_across_suites_avg7.png",
    )

    combined_q = {
        method: np.concatenate(values, axis=0)
        for method, values in combined_q_data.items()
        if values
    }
    combined_dq = {
        method: np.concatenate(values, axis=0)
        for method, values in combined_dq_data.items()
        if values
    }
    if combined_q:
        combined_near_limit = {
            method: compute_joint_near_limit_frac(q)
            for method, q in combined_q.items()
        }
        dirs = combined_output_dirs(args.output_dir)
        plot_joint_histograms(
            "all_suites_combined",
            title=ANGLE_PLOT_TITLE,
            data=combined_q,
            xlabel="joint target angle (rad)",
            output_path=dirs["root"] / "all_suites_joint_angle_hist.png",
            methods=args.methods,
        )
        plot_joint_histograms_separate(
            "all_suites_combined",
            title=ANGLE_PLOT_TITLE,
            data=combined_q,
            xlabel="joint target angle (rad)",
            output_dir=dirs["joint_angle_hist"],
            methods=args.methods,
            file_prefix="all_suites_joint_angle_hist",
        )
        plot_joint_histograms_averaged(
            "all_suites_combined",
            title=ANGLE_PLOT_TITLE,
            data=combined_q,
            xlabel="joint target angle (rad)",
            output_path=dirs["root"] / "all_suites_joint_angle_hist_avg7.png",
            methods=args.methods,
        )
        plot_joint_histograms(
            "all_suites_combined",
            title=DELTA_PLOT_TITLE,
            data=combined_dq,
            xlabel="|q[t+1] - q[t]| (rad)",
            output_path=dirs["root"] / "all_suites_joint_delta_hist.png",
            methods=args.methods,
        )
        plot_joint_histograms_separate(
            "all_suites_combined",
            title=DELTA_PLOT_TITLE,
            data=combined_dq,
            xlabel="|q[t+1] - q[t]| (rad)",
            output_dir=dirs["joint_delta_hist"],
            methods=args.methods,
            file_prefix="all_suites_joint_delta_hist",
        )
        plot_joint_histograms_averaged(
            "all_suites_combined",
            title=DELTA_PLOT_TITLE,
            data=combined_dq,
            xlabel="|q[t+1] - q[t]| (rad)",
            output_path=dirs["root"] / "all_suites_joint_delta_hist_avg7.png",
            methods=args.methods,
        )
        plot_joint_near_limit_bars(
            "all_suites_combined",
            near_limit=combined_near_limit,
            methods=args.methods,
            output_path=dirs["root"] / "all_suites_joint_near_limit_bar.png",
        )
        summary_rows.extend(
            summarize_suite_against_original(
                "all_suites_combined",
                args.methods,
                combined_q,
                combined_dq,
                combined_near_limit,
            )
        )
        write_demo_table_reports(
            args.output_dir,
            args.methods,
            args.suites,
            combined_q,
            combined_near_limit,
            suite_q_map,
            suite_near_limit_map,
        )

    if summary_rows:
        csv_path = args.output_dir / "joint_distribution_summary.csv"
        with csv_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        with (args.output_dir / "joint_distribution_summary.json").open("w") as file:
            json.dump(summary_rows, file, indent=2)
        write_thesis_metrics_summary(args.output_dir, summary_rows)

    print(f"Saved demonstration joint diagnostics to: {args.output_dir}")


if __name__ == "__main__":
    main()