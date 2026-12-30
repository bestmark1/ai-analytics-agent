# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy>=2.0", "pandas>=2.2"]
# ///
"""Deterministic ML validation & guardrail utilities (Lesson 4 protocol).

Subcommands:
  1. split-leaks       Verify temporal split boundaries (label_ready_at < next_split.timestamp),
                       group disjointness, and NaN drop risk.
  2. validate-dsl      Safe AST-DSL evaluator for LLM-proposed feature formulas (no arbitrary eval()).
  3. cluster-bootstrap Paired cluster bootstrap CI keeping repeated sessions per user together.
  4. judge-eval        Calibrate LLM-as-a-judge (1 / 0 / unknown) on independent gold holdout:
                       coverage, accuracy on answered known gold, unsupported answers on unknown gold.
"""
from __future__ import annotations

import argparse
import ast
import json
import operator
from pathlib import Path
import sys
import numpy as np
import pandas as pd

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
}
CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
def _safe_fillna(x, v):
    if isinstance(x, pd.Series):
        return x.fillna(v)
    return np.where(pd.isna(x), v, x)


SAFE_FUNCS = {
    "log1p": np.log1p,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "clip": np.clip,
    "where": np.where,
    "sin": np.sin,
    "cos": np.cos,
    "fillna": _safe_fillna,
}


def _parse_time_series(series: pd.Series) -> pd.Series:
    non_null = series.dropna()
    if len(non_null) and pd.api.types.is_integer_dtype(series):
        as_str = non_null.astype(str)
        if as_str.str.fullmatch(r"\d{8}").all():
            return pd.to_datetime(series.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    # Never infer a Unix unit, including numbers hidden in mixed object columns.
    if pd.api.types.is_numeric_dtype(series):
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if pd.api.types.is_object_dtype(series):
        series = series.mask(series.map(lambda x: isinstance(x, (int, float, np.number))))
    parsed = pd.to_datetime(series, format="ISO8601", errors="coerce")
    if parsed.dtype == object and len(non_null) > 0:
        parsed = pd.to_datetime(series, utc=True, format="ISO8601", errors="coerce")
    return parsed


def _normalize_group_values(series: pd.Series) -> set[str]:
    out: set[str] = set()
    for val in series.dropna():
        if isinstance(val, (bool, np.bool_)):
            out.add(str(bool(val)).lower())
        elif isinstance(val, (int, np.integer)):
            out.add(str(int(val)))
        elif isinstance(val, (float, np.floating)):
            if np.isfinite(val) and float(val).is_integer():
                out.add(str(int(val)))
            else:
                out.add(str(val))
        else:
            out.add(str(val).strip())
    return out


def check_split_leaks(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    timestamp_col: str = "timestamp",
    label_ready_col: str | None = "label_ready_at",
    group_col: str | None = "group_id",
) -> dict:
    failures: list[dict] = []
    warnings: list[str] = []

    if len(train) == 0 or len(valid) == 0:
        return {
            "status": "FAIL",
            "failures": [{
                "code": "EMPTY_SPLIT",
                "detail": f"Both train and valid splits must be non-empty (got train={len(train)}, valid={len(valid)}).",
            }],
        }

    if timestamp_col not in valid.columns:
        return {
            "status": "FAIL",
            "failures": [{"code": "MISSING_COLUMN", "detail": f"Column '{timestamp_col}' not found in valid split."}],
        }

    effective_ready_col = label_ready_col
    if not effective_ready_col or effective_ready_col not in train.columns:
        return {
            "status": "FAIL",
            "failures": [{"code": "MISSING_COLUMN", "detail": f"Column '{effective_ready_col}' not found in train split."}],
        }

    tr_series = _parse_time_series(train[effective_ready_col])
    va_series = _parse_time_series(valid[timestamp_col])
    if timestamp_col in train and timestamp_col != effective_ready_col:
        events = _parse_time_series(train[timestamp_col])
        if events.isna().any():
            failures.append({"code": "INVALID_TIMESTAMP", "detail": "Invalid training event time"})
        elif (pd.to_datetime(events, utc=True) > pd.to_datetime(tr_series, utc=True)).any():
            failures.append({"code": "LABEL_BEFORE_EVENT", "detail": "Training label precedes its event"})
    tr_nat = int(tr_series.isna().sum())
    va_nat = int(va_series.isna().sum())
    if tr_nat > 0 or va_nat > 0:
        failures.append({
            "code": "INVALID_TIMESTAMP",
            "detail": (
                f"Unparseable or missing timestamps detected: "
                f"train.{effective_ready_col} has {tr_nat} NaT, valid.{timestamp_col} has {va_nat} NaT."
            ),
        })

    if pd.api.types.is_datetime64_any_dtype(tr_series) and pd.api.types.is_datetime64_any_dtype(va_series):
        tr_tz = tr_series.dt.tz
        va_tz = va_series.dt.tz
        if (tr_tz is None) != (va_tz is None):
            warnings.append(
                "Mixed timezone-aware and timezone-naive timestamps detected; normalized naive timestamps as UTC for boundary comparison."
            )
            tr_series = tr_series.dt.tz_localize("UTC") if tr_tz is None else tr_series.dt.tz_convert("UTC")
            va_series = va_series.dt.tz_localize("UTC") if va_tz is None else va_series.dt.tz_convert("UTC")
        elif tr_tz is not None and va_tz is not None and str(tr_tz) != str(va_tz):
            tr_series = tr_series.dt.tz_convert("UTC")
            va_series = va_series.dt.tz_convert("UTC")

    try:
        tr_ready = tr_series.max()
        va_start = va_series.min()
    except TypeError as exc:
        tr_ready = pd.NaT
        va_start = pd.NaT
        failures.append({
            "code": "INVALID_TIMESTAMP",
            "detail": f"Could not compare timestamps due to incompatible types: {exc}",
        })

    if pd.isna(tr_ready) or pd.isna(va_start):
        if not any(f["code"] == "INVALID_TIMESTAMP" for f in failures):
            failures.append({
                "code": "INVALID_TIMESTAMP",
                "detail": f"Could not determine temporal bounds (train_max={tr_ready}, valid_min={va_start}).",
            })
    else:
        try:
            has_overlap = bool(tr_ready >= va_start)
        except TypeError as exc:
            has_overlap = False
            failures.append({
                "code": "INVALID_TIMESTAMP",
                "detail": f"Incompatible timestamp bounds: {exc}",
            })
        if has_overlap:
            failures.append({
                "code": "TEMPORAL_OVERLAP",
                "detail": f"train.{effective_ready_col}.max() ({tr_ready}) >= valid.{timestamp_col}.min() ({va_start})",
            })

    group_checked = False
    if group_col:
        in_train = group_col in train.columns
        in_valid = group_col in valid.columns
        if in_train and in_valid:
            group_checked = True
            tr_g_na = int(train[group_col].isna().sum())
            va_g_na = int(valid[group_col].isna().sum())
            if tr_g_na > 0 or va_g_na > 0:
                failures.append({
                    "code": "NULL_GROUP_ID",
                    "detail": f"Column '{group_col}' contains NULL values (train={tr_g_na}, valid={va_g_na}).",
                })
            overlap = len(_normalize_group_values(train[group_col]) & _normalize_group_values(valid[group_col]))
            if overlap > 0:
                failures.append({
                    "code": "GROUP_LEAKAGE",
                    "detail": f"{overlap} shared '{group_col}' values appear in both train and valid.",
                })
        elif in_train != in_valid:
            failures.append({
                "code": "MISSING_GROUP_COLUMN",
                "detail": (
                    f"Group column '{group_col}' is present in only one split "
                    f"(in_train={in_train}, in_valid={in_valid}); cannot verify group disjointness."
                ),
            })
        elif group_col != "group_id":
            failures.append({
                "code": "MISSING_GROUP_COLUMN",
                "detail": f"Requested group column '{group_col}' was not found in train or valid.",
            })
        else:
            warnings.append("Default group column 'group_id' not present in train/valid; group disjointness was not checked.")

    keep_after_dropna = float(train.dropna().shape[0] / len(train)) if len(train) else 1.0
    if keep_after_dropna < 0.80:
        warnings.append(
            f"dropna() would discard {(1 - keep_after_dropna):.1%} of train rows — do not drop NaN rows blindly."
        )

    return {
        "status": "FAIL" if failures else "PASS",
        "train_label_ready_max": str(tr_ready),
        "valid_timestamp_min": str(va_start),
        "group_checked": group_checked,
        "keep_share_after_dropna": round(keep_after_dropna, 4),
        "warnings": warnings,
        "failures": failures,
    }


def compute_dsl_expression(
    expression: str,
    df: pd.DataFrame,
    allowed_cols: set[str],
    group_col: str | None = "group_id",
) -> pd.Series:
    if not isinstance(expression, str) or len(expression) > 600:
        raise ValueError("Expression is too long or invalid.")
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 100:
        raise ValueError("Expression exceeds 100 AST nodes.")

    def _is_disallowed_binop_operand(val) -> bool:
        if isinstance(val, str):
            return True
        if isinstance(val, pd.Series):
            return not (pd.api.types.is_numeric_dtype(val) or pd.api.types.is_bool_dtype(val))
        if isinstance(val, np.ndarray):
            return not (np.issubdtype(val.dtype, np.number) or np.issubdtype(val.dtype, np.bool_))
        return False

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, str, bool):
            if not isinstance(node.value, bool) and isinstance(node.value, (int, float)) and (
                not np.isfinite(node.value) or abs(node.value) > 1e6
            ):
                raise ValueError("Constant out of allowed finite range.")
            return node.value
        if isinstance(node, ast.Name) and node.id in allowed_cols:
            return df[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if _is_disallowed_binop_operand(left) or _is_disallowed_binop_operand(right):
                raise ValueError("Arithmetic/bitwise operators require numeric or boolean operands in DSL.")
            return BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = _eval(node.operand)
            if _is_disallowed_binop_operand(val):
                raise ValueError("Unary arithmetic operators require numeric or boolean operands in DSL.")
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP_OPS:
            return CMP_OPS[type(node.ops[0])](_eval(node.left), _eval(node.comparators[0]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fname = node.func.id
            args = [_eval(a) for a in node.args]
            if fname in SAFE_FUNCS:
                return SAFE_FUNCS[fname](*args)
            if fname in {"group_mean", "group_min", "group_max"} and len(args) == 1:
                if not group_col or group_col not in df.columns:
                    raise ValueError(f"Group operator '{fname}' requires column '{group_col}'.")
                return pd.Series(args[0], index=df.index).groupby(df[group_col]).transform(fname.split("_")[1])
        raise ValueError(f"Disallowed AST operation or column outside contract: {ast.dump(node)[:120]}")

    with np.errstate(all="ignore"):
        res = _eval(tree)
    series = pd.Series(res, index=df.index, dtype=float)
    if series.isna().any() or not np.isfinite(series.to_numpy()).all():
        raise ValueError("Expression produced NaN or inf. Handle missing values and zero denominators explicitly.")
    return series


def validate_dsl_plan(
    plan: dict,
    df: pd.DataFrame,
    allowed_cols: set[str],
    group_col: str | None = "group_id",
) -> dict:
    items = plan.get("features")
    if not isinstance(items, list) or not (1 <= len(items) <= 5):
        return {"status": "REJECTED", "reason": "Plan must contain 1..5 features."}
    seen: set[str] = set()
    computed: list[dict] = []
    for item in items:
        name = item.get("name", "")
        expr = item.get("expression", "")
        if not name.isidentifier() or not name.startswith("ai_") or len(name) > 60:
            return {"status": "REJECTED", "reason": f"Invalid feature name: {name!r} (must start with ai_)."}
        if name in seen or name in allowed_cols:
            return {"status": "REJECTED", "reason": f"Duplicate or colliding feature name: {name!r}."}
        seen.add(name)
        try:
            s = compute_dsl_expression(expr, df, allowed_cols, group_col=group_col)
        except Exception as exc:
            return {"status": "REJECTED", "feature": name, "reason": str(exc)}
        computed.append({"name": name, "mean": round(float(s.mean()), 6), "std": round(float(s.std()), 6)})
    return {"status": "ACCEPTED", "features": computed}


def paired_cluster_bootstrap(
    df: pd.DataFrame,
    cluster_col: str,
    score_a_col: str,
    score_b_col: str,
    repeats: int = 1000,
    seed: int = 42,
) -> dict:
    for col in (cluster_col, score_a_col, score_b_col):
        if col not in df.columns:
            return {"status": "FAIL", "code": "MISSING_COLUMN", "reason": f"Column '{col}' not found."}
    if len(df) == 0:
        return {"status": "FAIL", "code": "EMPTY_INPUT", "reason": "Input dataframe is empty."}

    null_clusters = int(df[cluster_col].isna().sum())
    score_a = pd.to_numeric(df[score_a_col], errors="coerce")
    score_b = pd.to_numeric(df[score_b_col], errors="coerce")
    bad_scores = int((score_a.isna() | score_b.isna() | ~np.isfinite(score_a.fillna(0)) | ~np.isfinite(score_b.fillna(0))).sum())
    if null_clusters > 0 or bad_scores > 0:
        return {
            "status": "FAIL",
            "code": "MISSING_OR_INVALID_VALUES",
            "reason": (
                f"Cannot run paired cluster bootstrap with missing/non-finite inputs "
                f"(null_clusters={null_clusters}, invalid_scores={bad_scores})."
            ),
        }

    diff = score_b.astype(float) - score_a.astype(float)
    clustered = pd.DataFrame({"delta": diff, "cluster": df[cluster_col]}).groupby("cluster", dropna=False).delta.agg(["sum", "count"])
    if len(clustered) < 2:
        return {
            "status": "FAIL",
            "code": "INSUFFICIENT_CLUSTERS",
            "reason": f"At least 2 clusters are required for cluster bootstrap (got {len(clustered)}).",
        }
    values = clustered.to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.empty(repeats, dtype=float)
    for i in range(repeats):
        sample = values[rng.integers(0, len(values), len(values))]
        boot[i] = sample[:, 0].sum() / sample[:, 1].sum()
    return {
        "status": "OK",
        "delta": round(float(values[:, 0].sum() / values[:, 1].sum()), 6),
        "ci95_lower": round(float(np.quantile(boot, 0.025)), 6),
        "ci95_upper": round(float(np.quantile(boot, 0.975)), 6),
        "observations": int(values[:, 1].sum()),
        "clusters": int(len(clustered)),
    }


def _normalize_judge_label(series: pd.Series) -> pd.Series:
    def _norm(v) -> str:
        if isinstance(v, (bool, np.bool_)):
            return "1" if v else "0"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            if np.isfinite(v) and float(v).is_integer():
                return str(int(v))
            return str(v)
        s = str(v).strip().lower()
        if s == "0.0":
            return "0"
        if s == "1.0":
            return "1"
        return s

    return series.map(_norm)


def evaluate_judge(df: pd.DataFrame, gold_col: str = "gold_relevant", pred_col: str = "label") -> dict:
    for col in (gold_col, pred_col):
        if col not in df.columns:
            return {"status": "FAIL", "reason": f"Column '{col}' not found."}
    if len(df) == 0:
        return {"status": "FAIL", "reason": "Input dataframe is empty."}
    if df[gold_col].isna().any() or df[pred_col].isna().any():
        return {
            "status": "FAIL",
            "reason": (
                f"NULL values in judge evaluation columns "
                f"(gold_na={int(df[gold_col].isna().sum())}, pred_na={int(df[pred_col].isna().sum())})."
            ),
        }
    gold = _normalize_judge_label(df[gold_col])
    pred = _normalize_judge_label(df[pred_col])
    valid_labels = {"0", "1", "unknown"}
    bad_gold = sorted(set(gold) - valid_labels)
    if bad_gold:
        return {"status": "FAIL", "reason": f"Invalid gold label(s): {bad_gold}. Allowed: 0, 1, unknown."}
    bad = sorted(set(pred) - valid_labels)
    if bad:
        return {"status": "FAIL", "reason": f"Invalid judge label(s): {bad}. Allowed: 0, 1, unknown."}

    known_gold = gold != "unknown"
    covered = pred != "unknown"
    measured = known_gold & covered
    acc = float((gold[measured] == pred[measured]).mean()) if measured.any() else None
    unsupported = int((~known_gold & covered).sum())
    errors = int((gold[measured] != pred[measured]).sum())
    return {
        "status": "OK",
        "pairs": int(len(df)),
        "coverage": round(float(covered.mean()), 4) if len(df) else 0.0,
        "accuracy_on_answered_known_gold": round(acc, 4) if acc is not None else None,
        "unsupported_answers_when_gold_unknown": unsupported,
        "errors_among_answered_pairs": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic ML validation checks (Lesson 4).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("split-leaks")
    p1.add_argument("--train-csv", required=True, type=Path)
    p1.add_argument("--valid-csv", required=True, type=Path)
    p1.add_argument("--timestamp-col", default="timestamp")
    p1.add_argument("--label-ready-col", default="label_ready_at")
    p1.add_argument("--group-col", default="group_id")

    p2 = sub.add_parser("validate-dsl")
    p2.add_argument("--plan-json", required=True, type=Path)
    p2.add_argument("--data-csv", required=True, type=Path)
    p2.add_argument("--allowed-cols", required=True, help="Comma-separated pre-event column names")
    p2.add_argument("--group-col", default="group_id")

    p3 = sub.add_parser("cluster-bootstrap")
    p3.add_argument("--data-csv", required=True, type=Path)
    p3.add_argument("--cluster-col", default="user_id")
    p3.add_argument("--score-a", required=True)
    p3.add_argument("--score-b", required=True)
    p3.add_argument("--repeats", type=int, default=1000)

    p4 = sub.add_parser("judge-eval")
    p4.add_argument("--data-csv", required=True, type=Path)
    p4.add_argument("--gold-col", default="gold_relevant")
    p4.add_argument("--pred-col", default="label")

    args = parser.parse_args()
    if args.cmd == "split-leaks":
        res = check_split_leaks(
            pd.read_csv(args.train_csv),
            pd.read_csv(args.valid_csv),
            args.timestamp_col,
            args.label_ready_col,
            args.group_col,
        )
    elif args.cmd == "validate-dsl":
        plan = json.loads(args.plan_json.read_text(encoding="utf-8"))
        allowed = {c.strip() for c in args.allowed_cols.split(",") if c.strip()}
        res = validate_dsl_plan(plan, pd.read_csv(args.data_csv), allowed, group_col=args.group_col)
    elif args.cmd == "cluster-bootstrap":
        res = paired_cluster_bootstrap(
            pd.read_csv(args.data_csv), args.cluster_col, args.score_a, args.score_b, repeats=args.repeats
        )
    else:
        res = evaluate_judge(pd.read_csv(args.data_csv), args.gold_col, args.pred_col)

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["status"] in {"OK", "PASS", "ACCEPTED"} else 2


if __name__ == "__main__":
    sys.exit(main())
