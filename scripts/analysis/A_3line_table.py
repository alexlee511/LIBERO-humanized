#!/usr/bin/env python3
"""
A_3line_table.py
================
Generate a LaTeX three-line (booktabs) table from human-likeness comparison results.

Reads comparison_per_task.csv and comparison_report.txt from an hl_compare result
directory (produced by A_compare_human_likeness.py).

Table layout:
  \\toprule
  Method  &  Success Rate  &  \\multicolumn{7}{c}{Human Likeness}  &  Combined  \\\\
                            \\cmidrule(lr){3-9}
          &                &  HJL & MJE & SOAq & SOAx & EEA & UNIFIED & noMJE  &  \\\\
  \\midrule
  Original  &  88.0  &  0.83  & ...  \\\\
  Ours (TH-IK)  &  91.6  &  0.88  & ...  \\\\
  \\bottomrule

Usage:
  # From an hl_compare directory (auto-reads labels from CSV header)
  python A_3line_table.py \\
      --input_dir result/hl_compare_2

  # Override method labels
  python A_3line_table.py \\
      --input_dir result/hl_compare_2 \\
      --labels "Original" "Ours (TH-IK)"

  # With success-rate data from cycle test dirs
  python A_3line_table.py \\
      --input_dir result/hl_compare_2 \\
      --cycle_dirs result/cycle_test_orig result/cycle_test_humanized \\
      --threshold 3

  # With manual success rates
  python A_3line_table.py \\
      --input_dir result/hl_compare_2 \\
      --success_rates 88.0 91.6

  # Auto-read SR from cycle_compare directory (pick retry threshold)
  python A_3line_table.py \\
      --input_dir result/hl_compare_all \\
      --cycle_compare_dir result/cycle_compare/orig_vs_all \\
      --retry 10

  # Specify output path
  python A_3line_table.py \\
      --input_dir result/hl_compare_2 \\
      --output result/table.tex

  # Choose decimal places
  python A_3line_table.py \\
      --input_dir result/hl_compare_2 \\
      --decimals 4
"""

import argparse
import csv
import json
import os
import re
import sys


METRIC_COLS = ["HJL", "MJE", "SOAq", "SOAx", "EEA", "noMJE", "UNIFIED"]
SUITE_COL_WIDTH = "2.6cm"
SUITE_HEADER_RAISE_FULL = "-0.80ex"
SUITE_HEADER_RAISE_COMPACT = "0.60ex"
SUITE_RAISE_FULL = "-0.10ex"
SUITE_RAISE_COMPACT = "-0.35ex"
METHOD_COL_WIDTH = "2.4cm"
SUCCESS_COL_WIDTH = "2.45cm"
COMBINED_COL_WIDTH = "1.9cm"
HEADER_COL_HEIGHT = "1.1cm"
HL_VALUE_COL_WIDTH = "1.60cm"
HL_INTERCOL_SPACE = "0.06cm"
SUITE_LABELS = {
    "libero_10": "LIBERO-10",
    "libero_spatial": "LIBERO-Spatial",
    "libero_goal": "LIBERO-Goal",
    "libero_object": "LIBERO-Object",
}


def _latex_escape(text):
    """Escape LaTeX special characters in plain-text labels."""
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def load_overall_from_csv(csv_path):
    """Load the OVERALL row from comparison_per_task.csv.

    Returns:
        labels: list of method labels (parsed from header)
        data: dict  label → {metric: value}
        combined_from_csv: dict label → OVERALL value when present
    """
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)

        # Parse labels from header:  task, Label1_HJL, Label1_MJE, ..., Label2_HJL, ...
        # Extract unique label prefixes
        labels = []
        for col in header[1:]:
            parts = col.rsplit("_", 1)
            if len(parts) == 2 and parts[1] in METRIC_COLS:
                lbl = parts[0]
                if lbl not in labels:
                    labels.append(lbl)

        # Find OVERALL row
        overall_row = None
        for row in reader:
            if row[0].strip().upper() == "OVERALL":
                overall_row = row
                break

    if overall_row is None:
        print(f"[ERROR] No OVERALL row in {csv_path}")
        sys.exit(1)

    # Build column index map
    col_idx = {col: i for i, col in enumerate(header)}

    data = {}
    combined_from_csv = {}
    for lbl in labels:
        d = {}
        for mk in METRIC_COLS:
            key = f"{lbl}_{mk}"
            if key in col_idx:
                d[mk] = float(overall_row[col_idx[key]])
            else:
                d[mk] = None
        data[lbl] = d
        overall_key = f"{lbl}_OVERALL"
        if overall_key in col_idx and overall_row[col_idx[overall_key]] != "":
            combined_from_csv[lbl] = float(overall_row[col_idx[overall_key]])

    return labels, data, combined_from_csv


def load_success_from_cycle(cycle_dir, threshold=3):
    """Load success rate from a cycle_test_results.json at given threshold.

    Returns overall mean_sr as a percentage, or None.
    """
    path = os.path.join(cycle_dir, "cycle_test_results.json")
    if not os.path.isfile(path):
        return None
    with open(path, "r") as f:
        results = json.load(f)
    reports = results.get("reports", {})
    report = reports.get(str(threshold))
    if report is None:
        return None
    return report["overall"]["mean_sr"] * 100.0


def load_success_from_csv(csv_path):
    """Compute per-method success rate from comparison_per_task.csv if 'success'
    columns exist.  Returns dict label → percentage, or empty dict."""
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)

        # Check for success columns: Label_success (unlikely) or dedicated column
        # The all_scores.csv has 'success' per demo; comparison_per_task.csv may not.
        # This is a best-effort helper.
        return {}


def load_success_from_report_json(report_json_path, labels, success_rate_key="auto"):
    """Load success rates from comparison_report.json.

    success_rate_key:
      auto -> prefer success_rate_average when available, else success_rate
      success_rate -> use computed success rate from the report
      success_rate_average -> use manually provided average from the report
    """
    if not os.path.isfile(report_json_path):
        return {}

    with open(report_json_path, "r") as f:
        data = json.load(f)

    methods = data.get("methods", {})
    success_rates = {}

    for lbl in labels:
        method = methods.get(lbl)
        if method is None:
            continue

        if success_rate_key == "success_rate":
            value = method.get("success_rate")
        elif success_rate_key == "success_rate_average":
            value = method.get("success_rate_average")
        else:
            avg_value = method.get("success_rate_average")
            value = avg_value if avg_value is not None else method.get("success_rate")

        if value is None:
            continue
        success_rates[lbl] = float(value)

    return success_rates


def parse_cycle_compare_report(report_path, retry):
    """Parse a cycle_compare compare_report.txt for a given retry threshold.

    Returns dict  label → {"sr": float(%), "hl_uni": float, "combined": float}
    Values are None for methods marked N/A at that threshold.
    Returns None if the threshold section is not found.
    """
    with open(report_path, "r") as f:
        text = f.read()

    # Split by threshold sections: --- ≤K retries ---
    sections = re.split(r"--- ≤(\d+) retries ---", text)
    # sections: [preamble, "1", content1, "3", content3, ...]

    target_content = None
    for i in range(1, len(sections), 2):
        if int(sections[i]) == retry:
            target_content = sections[i + 1]
            break

    if target_content is None:
        return None

    # Parse overall table lines only (stop at "Per-task" section)
    result = {}
    for line in target_content.split("\n"):
        line = line.strip()
        if not line or line.startswith("-") or line.startswith("Test"):
            continue
        if line.startswith("Per-task"):
            break
        # Match: label  SR%  std%  min% max%  hl_uni  combined
        m = re.match(
            r'^(.+?)\s{2,}(\d+\.\d+)%\s+\d+\.\d+%\s+\d+\.\d+%\s+\d+\.\d+%'
            r'\s+(\d+\.\d+)\s+(\d+\.\d+)',
            line,
        )
        if m:
            label = m.group(1).strip()
            sr = float(m.group(2))
            hl_uni = float(m.group(3))
            combined = float(m.group(4))
            result[label] = {"sr": sr, "hl_uni": hl_uni, "combined": combined}
            continue
        # N/A line
        m2 = re.match(r'^(.+?)\s{2,}N/A', line)
        if m2:
            label = m2.group(1).strip()
            result[label] = None

    return result


def list_available_retries(report_path):
    """Return sorted list of retry thresholds available in compare_report.txt."""
    with open(report_path, "r") as f:
        text = f.read()
    return sorted(int(x) for x in re.findall(r"--- ≤(\d+) retries ---", text))


def _compute_combined(lbl, hl_data, success_rates, combined_scores):
    """Get or compute COMBINED = SR/100 * UNIFIED for a label."""
    combined_v = combined_scores.get(lbl)
    if combined_v is None:
        sr = success_rates.get(lbl)
        if sr is not None:
            uni = hl_data.get(lbl, {}).get("UNIFIED")
            if uni is not None:
                combined_v = (sr / 100.0) * uni
    return combined_v


def _is_ours_label(label):
    return "(Ours)" in label


def _latex_bold(text):
    return r"\textbf{" + text + "}"


def _centered_header_cell(text, width="*", raise_offset="-0.80ex"):
    return (
        r"\multirow{2}{" + width + r"}{\centering\arraybackslash "
        + r"\rule{0pt}{2.8ex}"
        + r"\raisebox{" + raise_offset + r"}[0pt][0pt]{"
        + text
        + r"}"
        + "}"
    )


def _metric_header_cell(text):
    return r"\rule[-1.35ex]{0pt}{2.7ex}" + text


def _compact_header_cell(text, raise_offset="0.00ex"):
    return r"\rule{0pt}{3.2ex}\raisebox{" + raise_offset + r"}[0pt][0pt]{" + text + r"}"


def _parse_cm(value):
    if not value.endswith("cm"):
        raise ValueError(f"Expected cm unit, got: {value}")
    return float(value[:-2])


def _format_cm(value):
    return f"{value:.2f}cm"


def _hl_group_rule_width_cm():
    total = len(METRIC_COLS) * _parse_cm(HL_VALUE_COL_WIDTH)
    total += (len(METRIC_COLS) - 1) * _parse_cm(HL_INTERCOL_SPACE)
    return _format_cm(max(total - 0.24, 0.1))


def _suite_multirow(text, n_rows, raise_offset):
    return (
        rf"\multirow{{{n_rows}}}{{{SUITE_COL_WIDTH}}}{{\centering\arraybackslash "
        + r"\raisebox{" + raise_offset + r"}[0pt][0pt]{"
        + _latex_escape(text)
        + r"}"
        + "}"
    )


def _suite_display(suite):
    if suite is None:
        return None
    return SUITE_LABELS[suite]


def _normalize_suite_args(suites, n_inputs):
    if suites is None:
        return [None] * n_inputs
    if len(suites) == 1 and n_inputs > 1:
        return suites * n_inputs
    if len(suites) != n_inputs:
        raise ValueError("--suite count must match --input_dir count, or provide a single suite")
    return suites


def _remap_block_labels(csv_labels, hl_data, combined_from_csv, override_labels):
    if override_labels is None:
        return csv_labels, hl_data, combined_from_csv
    if len(override_labels) != len(csv_labels):
        raise ValueError(f"--labels count ({len(override_labels)}) != methods in CSV ({len(csv_labels)})")

    new_data = {}
    new_combined = {}
    for old, new in zip(csv_labels, override_labels):
        new_data[new] = hl_data[old]
        if old in combined_from_csv:
            new_combined[new] = combined_from_csv[old]
    return override_labels, new_data, new_combined


def load_input_block(input_dir, suite, override_labels):
    csv_path = os.path.join(input_dir, "comparison_per_task.csv")
    if not os.path.isfile(csv_path):
        print(f"[ERROR] Not found: {csv_path}")
        sys.exit(1)

    csv_labels, hl_data, combined_from_csv = load_overall_from_csv(csv_path)
    labels, hl_data, combined_from_csv = _remap_block_labels(
        csv_labels,
        hl_data,
        combined_from_csv,
        override_labels,
    )
    return {
        "input_dir": input_dir,
        "suite": suite,
        "labels": labels,
        "hl_data": hl_data,
        "combined_from_csv": combined_from_csv,
    }


def resolve_global_success_source(args, labels):
    success_rates = {}
    combined_scores = {}

    if args.cycle_compare_dir is not None:
        report_path = os.path.join(args.cycle_compare_dir, "compare_report.txt")
        if not os.path.isfile(report_path):
            raise ValueError(f"Not found: {report_path}")

        available = list_available_retries(report_path)
        default_retry = args.retry
        if default_retry is None and args.retry_custom is None:
            print(f"[3line_table] Available retry thresholds: {available}")
            print("  Use --retry <N> to select one (default for all methods).")
            print("  Use --retry_custom 'Label:N' ... for per-method overrides.")
            sys.exit(0)

        retry_map = {}
        if args.retry_custom:
            for item in args.retry_custom:
                lbl_part, n_part = item.rsplit(":", 1)
                retry_map[lbl_part.strip()] = int(n_part)

        needed_thresholds = set()
        if default_retry is not None:
            needed_thresholds.add(default_retry)
        needed_thresholds.update(retry_map.values())
        for threshold in needed_thresholds:
            if threshold not in available:
                raise ValueError(f"Threshold {threshold} not in available: {available}")

        cc_cache = {threshold: parse_cycle_compare_report(report_path, threshold)
                    for threshold in needed_thresholds}

        print(f"[3line_table] Using cycle_compare:")
        for lbl in labels:
            lbl_retry = retry_map.get(lbl, default_retry)
            if lbl_retry is None:
                for key, value in retry_map.items():
                    if key.replace(" ", "") == lbl.replace(" ", ""):
                        lbl_retry = value
                        break
            if lbl_retry is None:
                print(f"  {lbl}: no --retry default and no --retry_custom entry, skipped")
                continue

            cc_data = cc_cache.get(lbl_retry, {})
            if cc_data is None:
                print(f"  {lbl}: could not parse threshold {lbl_retry}")
                continue

            matched = False
            for cc_lbl, vals in cc_data.items():
                if cc_lbl == lbl or cc_lbl.replace(" ", "") == lbl.replace(" ", ""):
                    if vals is not None:
                        success_rates[lbl] = vals["sr"]
                        combined_scores[lbl] = vals["combined"]
                        print(f"  {lbl}: SR={vals['sr']:.1f}%, COMBINED={vals['combined']:.4f} (≤{lbl_retry} retries)")
                    else:
                        print(f"  {lbl}: N/A at ≤{lbl_retry} retries")
                    matched = True
                    break
            if not matched:
                print(f"  [WARN] No match for '{lbl}' in cycle_compare labels: {list(cc_data.keys())}")
        return success_rates, combined_scores, False

    if args.success_rates is not None:
        if len(args.success_rates) != len(labels):
            raise ValueError(f"--success_rates count ({len(args.success_rates)}) != methods ({len(labels)})")
        for lbl, sr in zip(labels, args.success_rates):
            success_rates[lbl] = sr
        return success_rates, {}, False

    if args.cycle_dirs is not None:
        threshold = args.retry or args.threshold
        if len(args.cycle_dirs) != len(labels):
            raise ValueError(f"--cycle_dirs count ({len(args.cycle_dirs)}) != methods ({len(labels)})")
        for lbl, cycle_dir in zip(labels, args.cycle_dirs):
            sr = load_success_from_cycle(cycle_dir, threshold)
            if sr is not None:
                success_rates[lbl] = sr
                print(f"  {lbl}: SR = {sr:.1f}% (threshold={threshold})")
            else:
                print(f"  [WARN] No cycle test results for {lbl} at threshold {threshold}")
        return success_rates, {}, False

    return {}, {}, True


def _render_rows(lines, labels, hl_data, success_rates, combined_scores, decimals,
                 suite=None, compact=False):
    fmt = f"{{:.{decimals}f}}"
    sr_fmt = "{:.1f}"
    suite_label = _suite_display(suite)
    has_suite = suite is not None

    for idx, lbl in enumerate(labels):
        d = hl_data.get(lbl, {})
        is_ours = _is_ours_label(lbl)
        sr = success_rates.get(lbl)
        sr_str = sr_fmt.format(sr) if sr is not None else "--"
        if is_ours:
            sr_str = _latex_bold(sr_str)

        method_label = _latex_escape(lbl)
        if is_ours:
            method_label = _latex_bold(method_label)

        if has_suite:
            suite_raise = SUITE_RAISE_COMPACT if compact else SUITE_RAISE_FULL
            row_prefix = (_suite_multirow(suite_label, len(labels), suite_raise) + " & "
                          if idx == 0 else "& ")
        else:
            row_prefix = ""

        if compact:
            uni = d.get("UNIFIED")
            uni_str = fmt.format(uni) if uni is not None else "--"
            if is_ours:
                uni_str = _latex_bold(uni_str)

            combined_v = _compute_combined(lbl, hl_data, success_rates, combined_scores)
            combined_str = fmt.format(combined_v) if combined_v is not None else "--"
            if is_ours:
                combined_str = _latex_bold(combined_str)

            row = row_prefix + f"{method_label} & {sr_str} & {uni_str} & {combined_str} " + r"\\"
        else:
            metric_vals = []
            for mk in METRIC_COLS:
                v = d.get(mk)
                value_str = fmt.format(v) if v is not None else "--"
                if is_ours:
                    value_str = _latex_bold(value_str)
                metric_vals.append(value_str)

            combined_v = _compute_combined(lbl, hl_data, success_rates, combined_scores)
            combined_str = fmt.format(combined_v) if combined_v is not None else "--"
            if is_ours:
                combined_str = _latex_bold(combined_str)

            row = row_prefix + f"{method_label} & {sr_str} & " + " & ".join(metric_vals) + f" & {combined_str} " + r"\\"

        lines.append(row)


def generate_latex(blocks, decimals):
    """Generate the full LaTeX table (all 7 HL metrics + Combined)."""
    n_hl = len(METRIC_COLS)
    method_col = r">{\raggedright\arraybackslash}m{" + METHOD_COL_WIDTH + "}"
    suite_col = r">{\centering\arraybackslash}m{" + SUITE_COL_WIDTH + "}"
    success_col = r">{\centering\arraybackslash}m{" + SUCCESS_COL_WIDTH + "}"
    combined_col = r">{\centering\arraybackslash}m{" + COMBINED_COL_WIDTH + "}"
    hl_value_col = r">{\centering\arraybackslash}m{" + HL_VALUE_COL_WIDTH + "}"
    hl_sep = r"@{\hspace{" + HL_INTERCOL_SPACE + "}}"
    hl_cols = (
        hl_value_col + hl_sep
        + hl_value_col + hl_sep
        + hl_value_col + hl_sep
        + hl_value_col + hl_sep
        + hl_value_col + hl_sep
        + hl_value_col + hl_sep
        + hl_value_col + hl_sep
    )
    has_suite = any(block["suite"] is not None for block in blocks)
    if has_suite:
        col_spec = (
            suite_col + "|"
            + method_col + "|"
            + success_col + "|"
            + hl_cols
            + "|"
            + combined_col
        )
    else:
        col_spec = (
            method_col + "|"
            + success_col + "|"
            + hl_cols
            + "|"
            + combined_col
        )

    lines = []
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    prefix = _centered_header_cell("Suite", SUITE_COL_WIDTH, SUITE_HEADER_RAISE_FULL) + r" & " if has_suite else ""
    method_header = _centered_header_cell("Method", METHOD_COL_WIDTH)
    success_header = _centered_header_cell(r"Success Rate (\%)", SUCCESS_COL_WIDTH)
    combined_header = _centered_header_cell(r"Combined $\uparrow$", COMBINED_COL_WIDTH)
    lines.append(
        prefix + method_header + r" & " + success_header + r" & "
        + r"\multicolumn{" + str(n_hl) + r"}{c|}{\raisebox{-0.20ex}[0pt][0pt]{Human Likeness $\uparrow$}} & " + combined_header + r" \\"
    )
    rule_prefix = r" & & & " if has_suite else r" & & "
    hl_rule_width = _hl_group_rule_width_cm()
    lines.append(
        rule_prefix
        + r"\multicolumn{" + str(n_hl) + r"}{c|}{\rule[0.75ex]{" + hl_rule_width + r"}{0.3pt}}"
        + r" & \\"
    )
    metric_cells = " & ".join(_metric_header_cell(mk) for mk in METRIC_COLS)
    header_prefix = r" & & & " if has_suite else r" & & "
    lines.append(header_prefix + metric_cells + r" & \\")
    lines.append(r"\midrule")

    for block_idx, block in enumerate(blocks):
        if block_idx > 0:
            lines.append(r"\midrule")
        _render_rows(
            lines,
            block["labels"],
            block["hl_data"],
            block["success_rates"],
            block["combined_scores"],
            decimals,
            suite=block["suite"],
            compact=False,
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def generate_latex_compact(blocks, decimals):
    """Generate a compact LaTeX table: SR + Human Likeness (UNIFIED only) + Combined."""
    has_suite = any(block["suite"] is not None for block in blocks)
    method_col = r">{\raggedright\arraybackslash}m{" + METHOD_COL_WIDTH + "}"
    suite_col = r">{\centering\arraybackslash}m{" + SUITE_COL_WIDTH + "}"
    combined_col = r">{\centering\arraybackslash}m{" + COMBINED_COL_WIDTH + "}"
    if has_suite:
        col_spec = (
            suite_col + "|"
            + method_col + "|cc|"
            + combined_col
        )
    else:
        col_spec = method_col + "|cc|" + combined_col

    lines = []
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")
    if has_suite:
        lines.append(
            _compact_header_cell("Suite", SUITE_HEADER_RAISE_COMPACT)
            + r" & \multicolumn{1}{c|}{Method} & Success Rate (\%) & Human Likeness $\uparrow$ & Combined $\uparrow$ \\")
    else:
        lines.append(r"\rule{0pt}{3.2ex}\multicolumn{1}{c|}{Method} & Success Rate (\%) & Human Likeness $\uparrow$ & Combined $\uparrow$ \\")
    lines.append(r"\midrule")

    for block_idx, block in enumerate(blocks):
        if block_idx > 0:
            lines.append(r"\midrule")
        _render_rows(
            lines,
            block["labels"],
            block["hl_data"],
            block["success_rates"],
            block["combined_scores"],
            decimals,
            suite=block["suite"],
            compact=True,
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description="Generate a LaTeX three-line table from hl_compare results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--input_dir", nargs="+", required=True,
                    help="One or more hl_compare result directories "
                         "(each must contain comparison_per_task.csv)")
    ap.add_argument("--labels", nargs="+", default=None,
                    help="Override method labels (one per method, in CSV order).")

    # ── Success rate sources (mutually exclusive) ──
    sr_group = ap.add_mutually_exclusive_group()
    sr_group.add_argument("--success_rates", nargs="+", type=float, default=None,
                          help="Manual success rates (percentage, one per method).")
    sr_group.add_argument("--cycle_dirs", nargs="+", default=None,
                          help="Cycle-test result directories (one per method) "
                               "to read success rates from cycle_test_results.json.")
    sr_group.add_argument("--cycle_compare_dir", default=None,
                          help="Directory containing compare_report.txt from "
                               "A_compare_cycle_tests.py. Auto-reads SR & COMBINED "
                               "for all methods at the --retry threshold.")
    ap.add_argument("--success_rate_key",
                    choices=["auto", "success_rate", "success_rate_average"],
                    default="auto",
                    help="When auto-reading success rates from comparison_report.json, "
                         "choose which key to use. Default: auto.")

    ap.add_argument("--retry", type=int, default=None,
                    help="Default retry threshold for all methods "
                         "(e.g. 1, 3, 5, 10). "
                         "If omitted, lists available thresholds and exits.")
    ap.add_argument("--retry_custom", nargs="+", default=None,
                    help='Per-method retry overrides as Label:N pairs. '
                         'E.g. --retry_custom "TH-IK(Ours):10" "SCAE(Ours):10". '
                         'Methods not listed use the --retry default.')
    ap.add_argument("--threshold", type=int, default=3,
                    help="(Legacy) alias for --retry when using --cycle_dirs.")
    ap.add_argument("--decimals", type=int, default=4,
                    help="Decimal places for HL metrics (default: 4).")
    ap.add_argument("--table_mode", choices=["full", "compact", "both"],
                    default="both",
                    help="Table mode: 'full' (all 7 HL metrics + Combined), "
                         "'compact' (SR + Human Likeness + Combined), "
                         "'both' (generate both). Default: both.")
    ap.add_argument("--suite", nargs="+", choices=sorted(SUITE_LABELS.keys()), default=None,
                    help="Optional suite name(s) to add as the leftmost Suite column. "
                         "Count must match --input_dir, or provide a single suite.")
    ap.add_argument("--output", default=None,
                    help="Output .tex file path (default: <input_dir>/table.tex).")
    args = ap.parse_args()

    try:
        suites = _normalize_suite_args(args.suite, len(args.input_dir))
    except ValueError as exc:
        ap.error(str(exc))

    blocks = []
    labels = None
    for input_dir, suite in zip(args.input_dir, suites):
        block = load_input_block(input_dir, suite, args.labels)
        print(f"[3line_table] Found methods in {input_dir}: {block['labels']}")
        if labels is None:
            labels = list(block["labels"])
        elif block["labels"] != labels:
            ap.error(f"Method labels in {input_dir} do not match the first input_dir")
        blocks.append(block)

    try:
        global_success_rates, global_combined_scores, use_report_auto = resolve_global_success_source(args, labels)
    except ValueError as exc:
        ap.error(str(exc))

    for block in blocks:
        if use_report_auto:
            report_json_path = os.path.join(block["input_dir"], "comparison_report.json")
            success_rates = load_success_from_report_json(
                report_json_path,
                labels,
                success_rate_key=args.success_rate_key,
            )
            if success_rates:
                print(f"[3line_table] Loaded success rates from: {report_json_path}")
                for lbl in labels:
                    if lbl in success_rates:
                        print(f"  {lbl}: SR = {success_rates[lbl]:.1f}% ({args.success_rate_key})")
            block["success_rates"] = success_rates
            block["combined_scores"] = dict(block["combined_from_csv"])
        else:
            block["success_rates"] = dict(global_success_rates)
            block["combined_scores"] = dict(global_combined_scores)

    # ── Generate LaTeX ──
    default_input_dir = args.input_dir[0]
    out_path = args.output or os.path.join(default_input_dir, "table.tex")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    written = []

    if args.table_mode in ("full", "both"):
        tex_full = generate_latex(blocks, args.decimals)
        full_path = out_path
        with open(full_path, "w") as f:
            f.write(tex_full)
            f.write("\n")
        written.append(full_path)
        print(f"\n[3line_table] Full table written to: {full_path}")
        print(tex_full)

        # Write standalone doc for PDF compilation
        _write_standalone_doc(full_path)

    if args.table_mode in ("compact", "both"):
        tex_compact = generate_latex_compact(blocks, args.decimals)
        if args.table_mode == "compact":
            compact_path = out_path
        else:
            base, ext = os.path.splitext(out_path)
            compact_path = f"{base}_compact{ext}"
        with open(compact_path, "w") as f:
            f.write(tex_compact)
            f.write("\n")
        written.append(compact_path)
        print(f"\n[3line_table] Compact table written to: {compact_path}")
        print(tex_compact)

        # Write standalone doc for PDF compilation
        _write_standalone_doc(compact_path)

    for p in written:
        print(f"  → {p}")


def _write_standalone_doc(tex_path):
    """Write a standalone LaTeX document that inputs the table, for PDF compilation."""
    base, _ = os.path.splitext(tex_path)
    doc_path = f"{base}_doc.tex"
    table_input_path = os.path.abspath(tex_path).replace("\\", "/")
    doc = (
        r"\documentclass{article}" "\n"
        r"\usepackage[margin=0.35in]{geometry}" "\n"
        r"\usepackage{array}" "\n"
        r"\usepackage{booktabs}" "\n"
        r"\usepackage{graphicx}" "\n"
        r"\usepackage{hhline}" "\n"
        r"\usepackage{multirow}" "\n"
        r"\pagestyle{empty}" "\n"
        r"\begin{document}" "\n"
        r"\begin{center}" "\n"
        f"\\resizebox{{\\textwidth}}{{!}}{{\\input{{{table_input_path}}}}}" "\n"
        r"\end{center}" "\n"
        r"\end{document}" "\n"
    )
    with open(doc_path, "w") as f:
        f.write(doc)
    print(f"[3line_table] Doc wrapper written to: {doc_path}")


if __name__ == "__main__":
    main()
