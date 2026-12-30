# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2", "pandas>=2.2", "numpy>=2.0", "scipy>=1.14", "tea-tasting>=1.5", "sqlglot>=26.0", "pyyaml>=6.0"]
# ///
"""Deterministic A/B experiment evaluator powered by e10v/tea-tasting (Lesson 3 protocol).

Enforces core Lesson 3 invariants in code before reporting any effect:
  1. Unit-of-analysis / ITT check: verifies unique unit_id (blocks duplicate rows / order-level t-tests)
     and optionally compares against the full assignment registry table to block post-treatment filtering
     (e.g. dropping non-buyers / orders > 0).
  2. SRM (Sample Ratio Mismatch) check via tea-tasting SampleRatio with strict alpha (default 0.001).
  3. Welch t-test (and optional CUPED covariance adjustment) via tea-tasting Mean.
  4. Optional delta-method ratio metric via tea-tasting Ratio.
  5. Intersection-union launch decision:
       - benefit_passed: two-sided 95% CI lower bound > business_floor
       - safety_passed (optional): one-sided 95% upper bound of guardrail diff < guardrail_limit
     Both require verified assignments and a complete observation window. LLM only narrates the frozen JSON result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
import tea_tasting as tt
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_slice  # noqa: E402
import query_ro  # noqa: E402
from _sampling import read_flags  # noqa: E402

SAFE_NA_VALUES = ["", "NULL", "null", "NaN", "nan", "N/A", "n/a", "#N/A"]


def _wilson_bounds(k: float, n: int, z: float) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion p = k / n."""
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z / denom) * float(np.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n)))
    return max(0.0, center - margin), min(1.0, center + margin)


def _guardrail_bound(
    g_ctrl: pd.Series,
    g_treat: pd.Series,
    direction: str = "upper_is_bad",
    limit: float | None = None,
) -> tuple[float, str, str | None]:
    """Return (one_sided_95_bound, method, failure_reason_if_unverifiable).

    direction='upper_is_bad': returns one-sided 95% upper bound of (treat - ctrl); safe iff bound < limit.
    direction='lower_is_bad': returns one-sided 95% lower bound of (treat - ctrl); safe iff bound > limit.
    """
    z = float(stats.norm.ppf(0.95))
    n_c, n_t = len(g_ctrl), len(g_treat)
    ctrl_vals = set(g_ctrl.unique().tolist())
    treat_vals = set(g_treat.unique().tolist())
    all_vals = ctrl_vals | treat_vals
    # Do not treat an all-zero continuous/monetary guardrail (e.g. refund_usd with limit=5.0) as a binary proportion
    is_binary = (all_vals <= {0.0, 1.0}) and (
        1.0 in all_vals or (limit is not None and abs(limit) < 1.0)
    )

    if is_binary:
        p_c = float(g_ctrl.mean())
        p_t = float(g_treat.mean())
        l_c, u_c = _wilson_bounds(float(g_ctrl.sum()), n_c, z)
        l_t, u_t = _wilson_bounds(float(g_treat.sum()), n_t, z)
        if direction == "upper_is_bad":
            bound = float((p_t - p_c) + np.sqrt((u_t - p_t) ** 2 + (p_c - l_c) ** 2))
            return bound, "Newcombe-Wilson (one-sided 95% upper)", None
        bound = float((p_t - p_c) - np.sqrt((p_t - l_t) ** 2 + (u_c - p_c) ** 2))
        return bound, "Newcombe-Wilson (one-sided 95% lower)", None

    var_c = float(g_ctrl.var(ddof=1))
    var_t = float(g_treat.var(ddof=1))
    g_diff = float(g_treat.mean() - g_ctrl.mean())
    if var_c == 0.0 and var_t == 0.0:
        if n_c < 30 or n_t < 30:
            return g_diff, "Welch (zero variance)", (
                f"Guardrail has zero variance in small samples (control={n_c}, treatment={n_t}); cannot certify safety."
            )
        return g_diff, "Welch (zero variance, n>=30)", None

    se_sq = var_t / n_t + var_c / n_c
    g_se = float(np.sqrt(se_sq))
    num = se_sq ** 2
    den = ((var_t / n_t) ** 2) / (n_t - 1) + ((var_c / n_c) ** 2) / (n_c - 1)
    df_w = num / den if den > 0 else float(n_c + n_t - 2)
    t_crit = float(stats.t.ppf(0.95, df_w))
    if direction == "upper_is_bad":
        return float(g_diff + t_crit * g_se), "Welch t (one-sided 95% upper)", None
    return float(g_diff - t_crit * g_se), "Welch t (one-sided 95% lower)", None


def _registry_error(df, registry, metrics):
    def stamps(frame, name):
        if name not in frame or pd.api.types.is_numeric_dtype(frame[name]):
            return None
        values = pd.to_datetime(
            frame[name], utc=True, format="ISO8601", errors="coerce"
        )
        return None if values.isna().any() else values

    assigned = stamps(registry, "assigned_at")
    actual = stamps(df, "assigned_at")
    if assigned is None or actual is None:
        return "REGISTRY_DATES_REQUIRED"
    if (assigned != actual).any():
        return "ASSIGNMENT_MISMATCH"
    observed = stamps(df, "observed_until")
    if observed is None:
        return "OBSERVATION_WINDOW_UNVERIFIED"
    for name in filter(None, metrics):
        closed = stamps(registry, name + "_closed_at")
        if closed is None:
            return "SOURCE_CLOSURE_REQUIRED:" + name
        if (observed > closed).any():
            return "SOURCE_CLOSURE_EXCEEDED:" + name
    return None


def _window_bounds(df: pd.DataFrame, days: int | None) -> dict[str, str] | None:
    if not isinstance(days, int) or isinstance(days, bool) or days <= 0:
        return None
    if not {"assigned_at", "observed_until"} <= set(df):
        return None
    try:
        times = []
        for column in ("assigned_at", "observed_until"):
            if pd.api.types.is_numeric_dtype(df[column]):
                return None
            stamps = pd.to_datetime(df[column], utc=True, errors="coerce", format="ISO8601")
            if stamps.isna().any():
                return None
            times.append(stamps)
        if df.empty or not ((times[1] - times[0]) >= pd.Timedelta(days=days)).all():
            return None
        return {
            f"{name}_{edge}": value.isoformat().replace("+00:00", "Z")
            for name, stamps in zip(("assigned_at", "observed_until"), times)
            for edge, value in (("min", stamps.min()), ("max", stamps.max()))
        }
    except (OverflowError, ValueError):
        return None


def evaluate_ab(
    df: pd.DataFrame,
    unit_col: str,
    variant_col: str,
    control: str,
    treatment: str,
    primary_metric: str,
    business_floor: float = 0.0,
    covariate: str | None = None,
    ratio_num: str | None = None,
    ratio_den: str | None = None,
    guardrail_col: str | None = None,
    guardrail_limit: float | None = None,
    expected_ratio: tuple[float, float] = (0.5, 0.5),
    srm_alpha: float = 0.001,
    expected_units: set | None = None,
    expected_assignments: dict | None = None,
    primary_direction: str = "higher_is_better",
    guardrail_direction: str = "upper_is_bad",
    window_days: int | None = None,
    registry: pd.DataFrame | None = None,
) -> dict:
    # 1. Contract & ITT checks
    if (not isinstance(srm_alpha, (int, float)) or not 0 < srm_alpha < 1
            or not isinstance(expected_ratio, (list, tuple)) or len(expected_ratio) != 2
            or any(not isinstance(x, (int, float)) or isinstance(x, bool) or not np.isfinite(x) or x <= 0 for x in expected_ratio)):
        return {"status": "FAIL", "code": "INVALID_SRM", "detail": "Require 0 < alpha < 1 and two positive finite weights"}
    if primary_direction not in {"higher_is_better", "lower_is_better"}:
        return {
            "status": "FAIL",
            "code": "INVALID_DIRECTION",
            "detail": f"Invalid primary_direction={primary_direction!r}. Use 'higher_is_better' or 'lower_is_better'.",
        }
    if guardrail_direction not in {"upper_is_bad", "lower_is_bad"}:
        return {
            "status": "FAIL",
            "code": "INVALID_DIRECTION",
            "detail": f"Invalid guardrail_direction={guardrail_direction!r}. Use 'upper_is_bad' or 'lower_is_bad'.",
        }
    if not np.isfinite(business_floor):
        return {
            "status": "FAIL",
            "code": "INVALID_BUSINESS_FLOOR",
            "detail": f"business_floor must be finite (got {business_floor!r}).",
        }
    if primary_direction == "lower_is_better" and business_floor > 0:
        return {
            "status": "FAIL",
            "code": "INVALID_BUSINESS_FLOOR",
            "detail": (
                f"effect = treatment - control; for primary_direction='lower_is_better', "
                f"business_floor must be <= 0 (got {business_floor:+.4g}, e.g. use -5.0 for a >=5 unit reduction)."
            ),
        }
    if primary_direction == "higher_is_better" and business_floor < 0:
        return {
            "status": "FAIL",
            "code": "INVALID_BUSINESS_FLOOR",
            "detail": (
                f"effect = treatment - control; for primary_direction='higher_is_better', "
                f"business_floor must be >= 0 (got {business_floor:+.4g})."
            ),
        }
    if (guardrail_col is None) != (guardrail_limit is None):
        return {
            "status": "FAIL",
            "code": "INCOMPLETE_GUARDRAIL_SPEC",
            "detail": "Provide both guardrail_col and guardrail_limit together (cannot evaluate safety with only one).",
        }
    if guardrail_limit is not None and not np.isfinite(guardrail_limit):
        return {
            "status": "FAIL",
            "code": "INVALID_GUARDRAIL_LIMIT",
            "detail": f"guardrail_limit must be finite (got {guardrail_limit!r}).",
        }
    if (ratio_num is None) != (ratio_den is None):
        return {
            "status": "FAIL",
            "code": "INCOMPLETE_RATIO_SPEC",
            "detail": "Provide both ratio_num and ratio_den together.",
        }

    metric_cols = [primary_metric]
    if covariate is not None:
        metric_cols.append(covariate)
    if ratio_num is not None and ratio_den is not None:
        metric_cols.extend([ratio_num, ratio_den])

    required_cols = [unit_col, variant_col, *metric_cols]
    if guardrail_col is not None:
        required_cols.append(guardrail_col)
    for col in required_cols:
        if col not in df.columns:
            return {
                "status": "FAIL",
                "code": "MISSING_COLUMN",
                "detail": (
                    f"Column '{col}' not found in dataset. "
                    "Use run_ab only for A/B experiment queries; for non-A/B SQL or JOIN audits use query_ro."
                ),
            }

    for col in dict.fromkeys(metric_cols):
        na_cnt = int(df[col].isna().sum())
        if na_cnt > 0:
            return {
                "status": "FAIL",
                "code": "NULL_IN_METRIC",
                "detail": (
                    f"Metric column '{col}' contains {na_cnt} NULL value(s). "
                    "Leaving NULLs from LEFT JOIN silently drops non-converting units and breaks ITT — "
                    f"use COALESCE({col}, 0) for confirmed zeros."
                ),
            }
        vals_arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(vals_arr).all():
            return {
                "status": "FAIL",
                "code": "NON_FINITE_IN_METRIC",
                "detail": f"Metric column '{col}' contains non-numeric or +/-inf values.",
            }

    if df[unit_col].isna().any():
        return {"status": "FAIL", "code": "NULL_UNIT_ID", "detail": f"'{unit_col}' contains NULL values."}

    if df[unit_col].nunique() != len(df):
        return {
            "status": "FAIL",
            "code": "UNIT_GRAIN_VIOLATION",
            "detail": (
                f"Expected 1 row per '{unit_col}' (row_grain == unit_of_randomization), "
                f"got {len(df)} rows for {df[unit_col].nunique()} unique units. "
                "Aggregate orders/events to unit level before running A/B."
            ),
        }

    if df[variant_col].isna().any():
        return {
            "status": "FAIL",
            "code": "UNEXPECTED_VARIANT",
            "detail": f"'{variant_col}' contains {int(df[variant_col].isna().sum())} NULL value(s).",
        }
    unexpected_variants = sorted(set(df[variant_col].tolist()) - {control, treatment})
    if unexpected_variants:
        return {
            "status": "FAIL",
            "code": "UNEXPECTED_VARIANT",
            "detail": (
                f"'{variant_col}' contains unexpected variant(s) {unexpected_variants} "
                f"(expected only {[control, treatment]}). Do not drop variants silently before SRM."
            ),
        }

    time_error = "ITT_NOT_VERIFIED" if expected_assignments is None and expected_units is None else "REGISTRY_DATES_REQUIRED"
    if registry is not None:
        if not {unit_col,variant_col} <= set(registry):
            return {"status":"FAIL","code":"MISSING_COLUMN","detail":"Registry needs unit and variant"}
        if registry[unit_col].duplicated().any() or registry[[unit_col,variant_col]].isna().any().any():
            return {"status":"FAIL","code":"REGISTRY_CONFLICT","detail":"Require one assignment per unit"}
        mapping = dict(zip(registry[unit_col],registry[variant_col]))
        if expected_assignments is not None and mapping != expected_assignments:
            return {"status":"FAIL","code":"REGISTRY_CONFLICT"}
        expected_assignments = mapping
    itt_verified = False
    if expected_assignments is not None:
        observed_map = dict(zip(df[unit_col].tolist(), df[variant_col].tolist()))
        expected_keys = set(expected_assignments.keys())
        observed_keys = set(observed_map.keys())
        missing_units = len(expected_keys - observed_keys)
        extra_units = len(observed_keys - expected_keys)
        mismatched = sum(
            1 for uid in (expected_keys & observed_keys)
            if observed_map[uid] != expected_assignments[uid]
        )
        if missing_units > 0 or extra_units > 0 or mismatched > 0:
            return {
                "status": "FAIL",
                "code": "ITT_VIOLATION",
                "detail": (
                    f"ITT mismatch vs assignment registry: missing={missing_units}, extra={extra_units}, "
                    f"variant_mismatch={mismatched} (registry has {len(expected_keys)} assigned units). "
                    "Keep exact assigned population and variants via LEFT JOIN."
                ),
            }
        if registry is not None:
            if "experiment_id" in df or "experiment_id" in registry:
                if (any("experiment_id" not in frame or frame.experiment_id.isna().any()
                        or frame.experiment_id.nunique() != 1 for frame in (df, registry))
                        or str(df.experiment_id.iloc[0]) != str(registry.experiment_id.iloc[0])):
                    return {"status": "FAIL", "code": "REGISTRY_CONFLICT", "detail": "Require a single matching experiment_id"}
            aligned = registry.set_index(unit_col).loc[df[unit_col]].reset_index(drop=True)
            time_error = _registry_error(df.reset_index(drop=True), aligned,
                                         [primary_metric,guardrail_col,ratio_num,ratio_den])
            itt_verified = time_error not in {"REGISTRY_DATES_REQUIRED","ASSIGNMENT_MISMATCH"}
    if expected_units is not None:
        observed_units = set(df[unit_col].tolist())
        missing_units = len(expected_units - observed_units)
        extra_units = len(observed_units - expected_units)
        if missing_units > 0 or extra_units > 0:
            return {
                "status": "FAIL",
                "code": "ITT_VIOLATION",
                "detail": (
                    f"ITT mismatch vs expected units: missing={missing_units}, extra={extra_units} "
                    f"(expected {len(expected_units)} assigned units; possible post-treatment filter or wrong population). "
                    "Keep confirmed zeros via LEFT JOIN."
                ),
            }

    work = df.copy()
    n_ctrl = int((work[variant_col] == control).sum())
    n_treat = int((work[variant_col] == treatment).sum())
    if n_ctrl < 2 or n_treat < 2:
        return {"status": "FAIL", "code": "INSUFFICIENT_SAMPLE", "detail": f"Too few units: {control}={n_ctrl}, {treatment}={n_treat}."}

    if ratio_num and ratio_den:
        den_ctrl = float(work.loc[work[variant_col] == control, ratio_den].astype(float).sum())
        den_treat = float(work.loc[work[variant_col] == treatment, ratio_den].astype(float).sum())
        if den_ctrl == 0.0 or den_treat == 0.0:
            return {
                "status": "FAIL",
                "code": "ZERO_RATIO_DENOMINATOR",
                "detail": f"Ratio denominator '{ratio_den}' sums to zero (control={den_ctrl}, treatment={den_treat}).",
            }

    # 2. Configure tea-tasting experiment
    metrics_spec: dict = {
        "srm": tt.SampleRatio({control: expected_ratio[0], treatment: expected_ratio[1]}),
        "primary_raw": tt.Mean(primary_metric),
    }
    if covariate:
        metrics_spec["primary_cuped"] = tt.Mean(primary_metric, covariate)
    if ratio_num and ratio_den:
        metrics_spec["ratio_delta"] = tt.RatioOfMeans(ratio_num, ratio_den)

    exp = tt.Experiment(metrics_spec, variant=variant_col)
    tt_res = exp.analyze(work, control=control)
    res_df = tt_res.to_pandas().set_index("metric")

    srm_p = float(res_df.loc["srm", "pvalue"])
    if not 0 <= srm_p <= 1:
        return {"status": "FAIL", "code": "INVALID_SRM", "detail": "Invalid SRM p-value"}
    srm_failed = srm_p < srm_alpha

    primary_key = "primary_cuped" if covariate else "primary_raw"
    row_p = res_df.loc[primary_key]
    delta = float(row_p["effect_size"])
    ci_lo = float(row_p["effect_size_ci_lower"])
    ci_hi = float(row_p["effect_size_ci_upper"])
    pval = float(row_p["pvalue"])
    benefit_passed = bool(ci_lo > business_floor) if primary_direction == "higher_is_better" else bool(ci_hi < business_floor)

    out: dict = {
        "status": "SRM_INVESTIGATE" if srm_failed else "OK",
        "itt_verified": itt_verified,
        "units": {control: n_ctrl, treatment: n_treat, "total": n_ctrl + n_treat},
        "srm": {"pvalue": round(srm_p, 6), "threshold": srm_alpha, "passed": not srm_failed},
        "primary": {
            "metric": primary_metric,
            "direction": primary_direction,
            "method": "Welch + CUPED (tea-tasting)" if covariate else "Welch (tea-tasting)",
            "covariate": covariate,
            "control_mean": round(float(row_p["control"]), 6),
            "treatment_mean": round(float(row_p["treatment"]), 6),
            "abs_effect": round(delta, 6),
            "ci95_lower": round(ci_lo, 6),
            "ci95_upper": round(ci_hi, 6),
            "pvalue": round(pval, 6),
            "business_floor": business_floor,
            "benefit_passed": benefit_passed,
        },
        "guardrail": None,
        "ratio_diagnostic": None,
    }

    if covariate:
        raw_row = res_df.loc["primary_raw"]
        out["primary_without_cuped"] = {
            "abs_effect": round(float(raw_row["effect_size"]), 6),
            "ci95_lower": round(float(raw_row["effect_size_ci_lower"]), 6),
            "ci95_upper": round(float(raw_row["effect_size_ci_upper"]), 6),
            "pvalue": round(float(raw_row["pvalue"]), 6),
        }

    if ratio_num and ratio_den:
        r_row = res_df.loc["ratio_delta"]
        out["ratio_diagnostic"] = {
            "numerator": ratio_num,
            "denominator": ratio_den,
            "control_ratio": round(float(r_row["control"]), 6),
            "treatment_ratio": round(float(r_row["treatment"]), 6),
            "abs_effect": round(float(r_row["effect_size"]), 6),
            "ci95_lower": round(float(r_row["effect_size_ci_lower"]), 6),
            "ci95_upper": round(float(r_row["effect_size_ci_upper"]), 6),
            "pvalue": round(float(r_row["pvalue"]), 6),
        }

    safety_passed: bool | None = None
    guardrail_checked = False
    launch_blocked_reason: str | None = None
    if guardrail_col is not None and guardrail_limit is not None:
        g_ctrl = work.loc[work[variant_col] == control, guardrail_col].astype(float)
        g_treat = work.loc[work[variant_col] == treatment, guardrail_col].astype(float)
        nan_ctrl = int(g_ctrl.isna().sum())
        nan_treat = int(g_treat.isna().sum())
        if nan_ctrl > 0 or nan_treat > 0:
            return {
                "status": "FAIL",
                "code": "GUARDRAIL_MISSING_VALUES",
                "detail": (
                    f"Guardrail '{guardrail_col}' contains NaN values "
                    f"(control={nan_ctrl}, treatment={nan_treat}). Impute/verify missing guardrail coverage before launch decision."
                ),
            }
        if not (np.isfinite(g_ctrl.to_numpy()).all() and np.isfinite(g_treat.to_numpy()).all()):
            return {
                "status": "FAIL",
                "code": "NON_FINITE_IN_METRIC",
                "detail": f"Guardrail '{guardrail_col}' contains +/-inf values.",
            }
        guardrail_checked = True
        g_diff = float(g_treat.mean() - g_ctrl.mean())
        g_bound95, g_method, unverifiable_reason = _guardrail_bound(
            g_ctrl, g_treat, direction=guardrail_direction, limit=guardrail_limit
        )
        if unverifiable_reason is not None:
            safety_passed = False
            launch_blocked_reason = unverifiable_reason
        elif guardrail_direction == "upper_is_bad":
            safety_passed = bool(g_bound95 < guardrail_limit)
        else:
            safety_passed = bool(g_bound95 > guardrail_limit)
        g_payload: dict = {
            "metric": guardrail_col,
            "direction": guardrail_direction,
            "method": g_method,
            "control_mean": round(float(g_ctrl.mean()), 6),
            "treatment_mean": round(float(g_treat.mean()), 6),
            "abs_diff": round(g_diff, 6),
            "one_sided_95_bound": round(g_bound95, 6),
            "limit": guardrail_limit,
            "safety_passed": safety_passed,
            "unverifiable_reason": unverifiable_reason,
        }
        if guardrail_direction == "upper_is_bad":
            g_payload["one_sided_95_upper"] = round(g_bound95, 6)
        else:
            g_payload["one_sided_95_lower"] = round(g_bound95, 6)
        out["guardrail"] = g_payload
    else:
        launch_blocked_reason = "GUARDRAIL_NOT_CHECKED"

    bounds = _window_bounds(df, window_days) if time_error is None else None
    window_complete = bounds is not None
    can_launch = bool(window_complete and (not srm_failed) and itt_verified and benefit_passed and (safety_passed is True))
    if not can_launch and launch_blocked_reason is None:
        if srm_failed:
            launch_blocked_reason = "SRM_FAILED"
        elif time_error:
            launch_blocked_reason = time_error
        elif not window_complete:
            launch_blocked_reason = "OBSERVATION_WINDOW_UNVERIFIED"
        elif not benefit_passed:
            launch_blocked_reason = "BENEFIT_FLOOR_NOT_MET"
        elif safety_passed is False:
            launch_blocked_reason = "GUARDRAIL_FAILED"

    out["decision"] = {
        "launch": can_launch,
        "window_days": window_days,
        "window_complete": window_complete,
        "window_bounds_utc": bounds,
        "srm_passed": not srm_failed,
        "benefit_passed": benefit_passed,
        "guardrail_checked": guardrail_checked,
        "safety_passed": safety_passed,
        "itt_verified": itt_verified,
        "blocked_reason": None if can_launch else launch_blocked_reason,
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic A/B evaluation with ITT, SRM, CUPED and two launch gates.")
    parser.add_argument("--csv", type=Path, default=None, help="CSV file with 1 row per randomization unit")
    parser.add_argument("--db", type=Path, default=None, help="DuckDB database path (used with --sql and --metrics)")
    parser.add_argument("--metrics", type=Path, default=None, help="metrics.yaml (for allowed_tables AST check)")
    parser.add_argument("--sql", default=None, help="Read-only SELECT returning 1 row per randomization unit")
    parser.add_argument("--unit-col", default="user_id")
    parser.add_argument("--variant-col", default="variant")
    parser.add_argument("--control", default="A")
    parser.add_argument("--treatment", default="B")
    parser.add_argument("--primary-metric", required=True)
    parser.add_argument(
        "--primary-direction",
        choices=["higher_is_better", "lower_is_better"],
        default="higher_is_better",
        help="Whether higher primary metric is better (default) or lower is better (e.g. latency/churn)",
    )
    parser.add_argument("--business-floor", type=float, default=0.0)
    parser.add_argument("--covariate", default=None)
    parser.add_argument("--ratio-num", default=None)
    parser.add_argument("--ratio-den", default=None)
    parser.add_argument("--guardrail-col", default=None)
    parser.add_argument("--guardrail-limit", type=float, default=None)
    parser.add_argument(
        "--guardrail-direction",
        choices=["upper_is_bad", "lower_is_bad"],
        default="upper_is_bad",
        help="upper_is_bad: increase above limit fails (refunds/errors); lower_is_bad: drop below limit fails (retention)",
    )
    parser.add_argument("--window-days", type=int, help="Required for launch. Supply assigned_at and observed_until in UTC.")
    parser.add_argument("--expected-ratio", default="0.5,0.5")
    parser.add_argument("--srm-alpha", type=float, default=0.001)
    parser.add_argument("--itt-registry-table", default=None, help="DuckDB registry with unit, variant, assigned_at and <metric>_closed_at for launch")
    parser.add_argument(
        "--itt-registry-sql",
        default=None,
        help="Registry SELECT with unit, variant, assigned_at and <metric>_closed_at for launch",
    )
    parser.add_argument("--itt-registry-csv", type=Path, default=None, help="CSV registry with unit, variant, assigned_at and <metric>_closed_at for launch")
    parser.add_argument("--itt-experiment-id", default=None, help="Filter registry by experiment_id. Include matching experiment_id in analysis data.")
    args = parser.parse_args()

    if sum(bool(x) for x in (args.itt_registry_csv, args.itt_registry_sql, args.itt_registry_table)) > 1 or (args.db and args.itt_registry_csv):
        print(json.dumps({"status":"FAIL","code":"INVALID_ARGS","detail":"Choose one matching registry input"}))
        return 2
    reg_df = None
    if args.csv:
        if args.itt_registry_table or args.itt_registry_sql:
            print(json.dumps({
                "status": "FAIL",
                "code": "INVALID_ARGS",
                "detail": "--itt-registry-table / --itt-registry-sql require --db (use --itt-registry-csv with --csv).",
            }, ensure_ascii=False, indent=2))
            return 2
        df = pd.read_csv(args.csv, dtype={args.unit_col: str, "experiment_id": str}, keep_default_na=False, na_values=SAFE_NA_VALUES)
        if args.itt_registry_csv:
            reg_df = pd.read_csv(args.itt_registry_csv, dtype={args.unit_col: str, "experiment_id": str}, keep_default_na=False, na_values=SAFE_NA_VALUES)
    elif args.db and args.sql and args.metrics:
        cfg = yaml.safe_load(args.metrics.read_text(encoding="utf-8"))
        allowed = set(cfg.get("allowed_tables", []))
        ok, reason, _ = query_ro.validate_sql_ast(args.sql, allowed)
        if not ok:
            print(json.dumps({"status": "BLOCKED", "reason": reason}, ensure_ascii=False, indent=2))
            return 2
        if args.itt_registry_sql:
            ok_reg, reason_reg, _ = query_ro.validate_sql_ast(args.itt_registry_sql, allowed)
            if not ok_reg:
                print(json.dumps({"status": "BLOCKED", "reason": f"Registry SQL blocked: {reason_reg}"}, ensure_ascii=False, indent=2))
                return 2
        con = duckdb.connect(str(args.db), read_only=True, config={"enable_external_access": False})
        stage = "preflight"
        try:
            check_slice.apply_session_timezone(con, cfg.get("timezone"))
            tables = {r[0].lower() for r in con.execute("SHOW TABLES").fetchall()}
            checks = cfg.get("data_checks", {})
            wm = checks.get("watermark_table", "_watermarks")
            try:
                ident = check_slice._safe_ident(wm)
                matches = tables.intersection({"_watermarks", wm.lower()})
                if "watermark_table" in checks or matches:
                    if matches != {wm.lower()}:
                        raise ValueError("Missing or ambiguous watermark table")
                    if read_flags(con, ident):
                        print(
                            json.dumps(
                                {
                                    "status": "BLOCKED",
                                    "code": "SAMPLED_DATA",
                                    "detail": "Cannot launch on sampled data",
                                }
                            )
                        )
                        return 2
            except (TypeError, ValueError):
                print(
                    json.dumps(
                        {
                            "status": "BLOCKED",
                            "code": "MISSING_WATERMARKS",
                            "detail": "Check watermark_table and sampling flags",
                        }
                    )
                )
                return 2

            stage = "analysis"
            df = con.execute(args.sql).df()
            stage = "registry"
            if args.itt_registry_sql:
                reg_df = con.execute(args.itt_registry_sql).df()
            elif args.itt_registry_table:
                if args.itt_registry_table not in allowed:
                    print(json.dumps({"status": "BLOCKED", "reason": f"Registry table '{args.itt_registry_table}' not in allowed_tables"}, ensure_ascii=False))
                    return 2
                for ident in (args.itt_registry_table, args.unit_col, args.variant_col):
                    if not query_ro.IDENT_RE.fullmatch(ident):
                        print(json.dumps({"status": "BLOCKED", "reason": f"Unsafe SQL identifier: {ident!r}"}, ensure_ascii=False))
                        return 2
                if args.itt_experiment_id:
                    reg_df = con.execute(
                        f'SELECT * FROM "{args.itt_registry_table}" WHERE experiment_id = ?',
                        [args.itt_experiment_id],
                    ).df()
                else:
                    reg_df = con.execute(
                        f'SELECT * FROM "{args.itt_registry_table}"'
                    ).df()
        except duckdb.Error as exc:
            # DuckDB diagnostics can contain query text and values from the data.
            print(json.dumps({
                "status": "ERROR",
                "code": "SQL_EXECUTION_ERROR",
                "stage": stage,
                "error_type": type(exc).__name__,
                "reason": "DuckDB could not execute the query. Check columns, types and explicit casts.",
            }))
            return 2
        finally:
            con.close()
    else:
        print(json.dumps({"status": "ERROR", "reason": "Provide --csv OR (--db + --metrics + --sql)."}, ensure_ascii=False))
        return 2

    if args.itt_experiment_id:
        if reg_df is None or "experiment_id" not in reg_df:
            print(json.dumps({"status":"FAIL","code":"MISSING_COLUMN","detail":"Require registry experiment_id"}))
            return 2
        reg_df = reg_df.loc[reg_df.experiment_id.astype(str) == args.itt_experiment_id]
    try:
        r_ctrl, r_treat = map(float, args.expected_ratio.split(","))
    except ValueError:
        print(json.dumps({"status": "FAIL", "code": "INVALID_SRM"}))
        return 2
    result = evaluate_ab(
        df=df,
        unit_col=args.unit_col,
        variant_col=args.variant_col,
        control=args.control,
        treatment=args.treatment,
        primary_metric=args.primary_metric,
        business_floor=args.business_floor,
        covariate=args.covariate,
        ratio_num=args.ratio_num,
        ratio_den=args.ratio_den,
        guardrail_col=args.guardrail_col,
        guardrail_limit=args.guardrail_limit,
        expected_ratio=(r_ctrl, r_treat),
        window_days=args.window_days,
        srm_alpha=args.srm_alpha,
        registry=reg_df,
        primary_direction=args.primary_direction,
        guardrail_direction=args.guardrail_direction,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "OK" else 2


if __name__ == "__main__":
    sys.exit(main())
