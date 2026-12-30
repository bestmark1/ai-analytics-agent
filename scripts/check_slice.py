# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2", "pyyaml>=6.0", "sqlglot>=26.0"]
# ///
"""Deterministic preflight check for an analytical slice before any metric calculation.

Checks:
  1. Half-open date range [start, end) validity.
  2. Watermarks (_watermarks): max_closed_date covers [start, end) and is_sampled is false.
  3. Metric version boundary in metrics.yaml (blocks silent comparison across v1 -> v2).
  4. Date continuity (missing days) in configured daily table.
  5. Non-null key columns.
  6. Unexpected enum values (catches silent tracking / status drift).

Exits with code 0 on PASS, 2 on FAIL (agent must stop and return Unknowns / Next check).
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import re
import sys
import duckdb
import yaml
import sqlglot
from sqlglot import exp
from _sampling import read_flags
from sqlglot.optimizer.scope import traverse_scope

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
TZ_RE = re.compile(r"^[A-Za-z0-9_/+:-]{1,64}$")


def apply_session_timezone(con: duckdb.DuckDBPyConnection, tz: str | None) -> None:
    """Apply timezone from metrics.yaml to DuckDB session so TIMESTAMPTZ casts match contract."""
    if not tz:
        return
    tz_clean = str(tz).strip()
    if not TZ_RE.fullmatch(tz_clean):
        raise ValueError(f"Unsafe timezone string in metrics.yaml: {tz!r}")
    con.execute(f"SET TimeZone = '{tz_clean}'")


def _safe_ident(name: str) -> str:
    if not IDENT_RE.fullmatch(name):
        raise ValueError(f"Unsafe SQL identifier in metrics.yaml: {name!r}")
    return f'"{name}"'


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _check_table_dates(
    con: duckdb.DuckDBPyConnection,
    wm_ident: str,
    source_name: str | None,
    required_tables: set[str],
    existing_tables: set[str],
    last_included_d: date,
    failures: list[dict],
) -> dict[str, str]:
    """Require per-table evidence even when the snapshot-wide date looks current."""
    columns = {col[0] for col in con.execute(f"DESCRIBE {wm_ident}").fetchall()}
    table_dates = {}
    if "table_dates" in columns:
        query = f"SELECT table_dates FROM {wm_ident}"
        if source_name:
            query += " WHERE source_name = ?"
        for (raw,) in con.execute(query, [source_name] if source_name else []).fetchall():
            try:
                dates = json.loads(raw)
                if not isinstance(dates, dict):
                    raise ValueError
                for table in required_tables.intersection(dates):
                    day = date.fromisoformat(dates[table])
                    table_dates[table] = min(day, table_dates.get(table, day))
            except (TypeError, ValueError):
                failures.append({"code": "MISSING_WATERMARKS", "detail": "Invalid table_dates"})
    for table in sorted(required_tables):
        if table not in existing_tables:
            failures.append({"code": "MISSING_TABLE", "detail": table})
        elif table not in table_dates:
            failures.append({"code": "MISSING_WATERMARKS", "detail": f"No closed date for {table}. Rebuild snapshot."})
        elif table_dates[table] < last_included_d:
            failures.append({"code": "INCOMPLETE_WINDOW", "detail": f"{table} closed through {table_dates[table]}, need {last_included_d}"})
    return {k: str(d) for k, d in table_dates.items()}


def _integrity(con, checks, failures):
    for kind in ("unique_keys", "relationships"):
        for rule in checks.get(kind, []):
            try:
                table = _safe_ident(rule["table"])
                if kind == "unique_keys":
                    if not isinstance(rule["columns"], list) or not rule["columns"]:
                        raise ValueError
                    keys = ", ".join(map(_safe_ident, rule["columns"]))
                    label = f"{table} ({keys})"
                    code = "DUPLICATE_KEY"
                    sql = f"SELECT count(*) FROM (SELECT {keys} FROM {table} GROUP BY {keys} HAVING count(*)>1)"
                else:
                    col, parent, key = map(
                        _safe_ident, (rule["column"], rule["parent"], rule["key"])
                    )
                    label = f"{table}.{col} -> {parent}.{key}"
                    code = "MISSING_PARENT"
                    sql = f"SELECT count(*) FROM {table} c ANTI JOIN {parent} p ON c.{col}=p.{key}"
                    if rule.get("allow_null") is True:
                        sql += f" WHERE c.{col} IS NOT NULL"
                count = con.execute(sql).fetchone()[0]
                if count:
                    failures.append({"code": code, "detail": label, "count": count})
            except (KeyError, ValueError, TypeError, duckdb.Error):
                failures.append({"code": "INVALID_RULE", "detail": kind})
                return


def _daily(con, cfg, rule, metric, version, tree, start, end, failures):
    from query_ro import validate_sql_ast

    try:
        if metric is None:
            # Only opt in for a control covering all rows of the declared table.
            table = _safe_ident(rule["slice_table"])
            source = _safe_ident(rule["alias"])
            date_field = _safe_ident(rule["timestamp"])
            tree = sqlglot.parse_one(
                f"SELECT * FROM {table} AS {source} "
                f"WHERE {source}.{date_field} >= DATE ':start' "
                f"AND {source}.{date_field} < DATE ':end'",
                read="duckdb",
            )
        elif version not in rule["versions"][metric] or not isinstance(tree, exp.Select):
            raise ValueError
        dc = cfg["data_checks"]["date_continuity"]
        columns = rule.get("control_columns", {}).get(metric, {}).get(version, rule)
        control, day, n, total, alias, stamp, amount = map(
            _safe_ident,
            (
                dc["table"],
                dc["date_column"],
                columns["count_column"],
                columns["sum_column"],
                rule["alias"],
                rule["timestamp"],
                rule["amount"],
            ),
        )
        scale = rule["decimals"]
        if (
            not isinstance(scale, int)
            or isinstance(scale, bool)
            or not 0 <= scale <= 10
        ):
            raise ValueError
        # Keep the selected version's joins and predicates, before report rounding.
        projection = f"CAST({alias}.{stamp} AS DATE) AS d, count(*) AS qty"
        reference_extra = mismatch_extra = ""
        sums = rule.get("additional_sums", {})
        if not isinstance(sums, dict):
            raise ValueError
        pairs = [(amount, total)] + [
            (_safe_ident(field), _safe_ident(column)) for field, column in sums.items()
        ]
        for index, (field, column) in enumerate(pairs):
            # SUM ignores NULL, including a missing value that used to be zero.
            name = f"amount_{index}"
            source = f"{alias}.{field}"
            projection += (
                f", CASE WHEN count({source}) = count(*) THEN "
                f"round(sum({source}),{scale}) END AS {name}"
            )
            reference_extra += f", {column} AS {name}"
            mismatch_extra += (
                f" OR r.{name} IS NULL OR r.{name} IS DISTINCT FROM "
                f"CASE WHEN a.d IS NULL THEN 0 ELSE a.{name} END"
            )
        if metric in rule.get("distinct_counts", {}):
            distinct = rule["distinct_counts"][metric]
            field = _safe_ident(distinct["field"])
            column = _safe_ident(distinct["column"])
            projection += f", count(distinct {alias}.{field}) as people"
            reference_extra += f", {column} as people"
            mismatch_extra += " OR r.people IS DISTINCT FROM coalesce(a.people,0)"
        daily = (
            tree.select(
                *sqlglot.parse_one("SELECT " + projection, read="duckdb").expressions,
                append=False,
                dialect="duckdb",
            )
            .group_by("1")
            .sql(dialect="duckdb")
        )
        daily = daily.replace("':start'", f"'{start}'").replace("':end'", f"'{end}'")
        if not validate_sql_ast(daily, set(cfg["allowed_tables"]))[0]:
            raise ValueError
        count = con.execute(
            f"""
            WITH actual AS ({daily}), reference AS (
                SELECT {day}::date d, {n} qty, count(*) OVER (PARTITION BY {day}::date) copies {reference_extra}
                FROM {control} WHERE {day}>=? AND {day}<?
            )
            SELECT count(*) FROM actual a FULL JOIN reference r USING(d)
            WHERE r.d IS NULL OR r.copies<>1 OR r.qty IS DISTINCT FROM coalesce(a.qty,0)
               {mismatch_extra}
        """,
            [start, end],
        ).fetchone()[0]
        if count:
            failures.append(
                {"code": "DAILY_MISMATCH", "count": count, "detail": dc["table"]}
            )
    except (ValueError, KeyError, TypeError, duckdb.Error, sqlglot.errors.SqlglotError):
        failures.append({"code": "INVALID_RULE", "detail": "daily_reconciliation"})


def check_slice(
    db_path: Path,
    metrics_path: Path,
    start_str: str,
    end_str: str,
    metric_name: str | None = None,
    source_name: str | None = None,
    *,
    connection: duckdb.DuckDBPyConnection | None = None,
    config: dict | None = None,
) -> dict:
    cfg = yaml.safe_load(metrics_path.read_text(encoding="utf-8")) if config is None else config
    failures: list[dict] = []
    info: dict = {
        "status": "PASS",
        "period": {"start": start_str, "end": end_str, "interval": "[start, end)"},
        "timezone": cfg.get("timezone", "UTC"),
        "metric": metric_name,
        "metric_version": None,
        "watermarks": [],
        "check_scopes": {
            "date_continuity": "period",
            "non_null_keys": "table",
            "expected_enums": "table",
        },
        "failures": failures,
    }

    try:
        start_d = _parse_date(start_str)
        end_d = _parse_date(end_str)
    except ValueError as exc:
        failures.append({"code": "INVALID_DATE", "detail": str(exc)})
        info["status"] = "FAIL"
        return info

    if start_d >= end_d:
        failures.append({"code": "INVALID_RANGE", "detail": f"start ({start_d}) must be strictly before end ({end_d})"})
        info["status"] = "FAIL"
        return info

    last_included_d = end_d - timedelta(days=1)
    expected_days = (end_d - start_d).days

    required_tables: set[str] = set()
    # 1. Check metric version boundaries in metrics.yaml
    if metric_name is not None:
        metrics_map = cfg.get("metrics", {})
        if metric_name not in metrics_map:
            failures.append({"code": "UNKNOWN_METRIC", "detail": f"Metric '{metric_name}' not found in {metrics_path.name}"})
        else:
            versions = metrics_map[metric_name].get("versions", [])
            overlapping = []
            for v in versions:
                v_from = _parse_date(str(v["valid_from"]))
                v_to = _parse_date(str(v["valid_to"])) if v.get("valid_to") else None
                # Half-open intervals [start_d, end_d) and [v_from, v_to) overlap iff start_d < v_to and v_from < end_d
                overlaps = (v_to is None or start_d < v_to) and (v_from < end_d)
                if overlaps:
                    overlapping.append((v, v_from, v_to))

            if len(overlapping) == 0:
                failures.append({
                    "code": "NO_METRIC_VERSION",
                    "detail": f"No version of '{metric_name}' covers [{start_d}, {end_d})",
                })
            elif len(overlapping) > 1:
                ver_list = [f"{v['version']} ({vf}..{vt or 'open'})" for v, vf, vt in overlapping]
                failures.append({
                    "code": "VERSION_BOUNDARY",
                    "detail": f"Period [{start_d}, {end_d}) crosses metric version boundary for '{metric_name}': {', '.join(ver_list)}",
                })
            else:
                v, vf, vt = overlapping[0]
                if start_d < vf or (vt is not None and end_d > vt):
                    failures.append({
                        "code": "VERSION_BOUNDARY",
                        "detail": f"Period [{start_d}, {end_d}) is only partially covered by '{metric_name}' {v['version']} [{vf}, {vt})",
                    })
                else:
                    base = metrics_map[metric_name].get("base_table")
                    try:
                        tree = sqlglot.parse_one(v.get("sql") or "", read="duckdb")
                        tables = {
                            src.name for scope in traverse_scope(tree) for src in scope.sources.values()
                            if isinstance(src, exp.Table) and isinstance(src.this, exp.Identifier)
                        }
                    except sqlglot.errors.SqlglotError as exc:
                        failures.append({"code": "INVALID_METRIC_SQL", "detail": str(exc)})
                        tables = set()
                    if not isinstance(base, str) or base not in tables or base not in cfg.get("allowed_tables", []) or not IDENT_RE.fullmatch(base):
                        failures.append({"code": "INVALID_BASE_TABLE", "detail": f"Check base_table for {metric_name}"})
                    else:
                        required_tables = (tables - set(cfg.get("data_checks", {}).get("static_tables", []))) | {base}
                    info["metric_version"] = {
                        "base_table": base,
                        "version": v["version"],
                        "valid_from": str(vf),
                        "valid_to": str(vt) if vt else None,
                        "grain": metrics_map[metric_name].get("grain"),
                    }

    # Open DuckDB strictly READ_ONLY without external file/network access
    con = connection if connection is not None else duckdb.connect(
        str(db_path), read_only=True, config={"enable_external_access": False}
    )
    try:
        apply_session_timezone(con, cfg.get("timezone"))
        checks = cfg.get("data_checks", {})

        rule = checks.get("daily_reconciliation")
        reconcile = bool(rule and metric_name in rule.get("versions", {}))
        if rule and metric_name is None and "slice_table" in rule:
            table = rule["slice_table"]
            if not isinstance(table, str) or not IDENT_RE.fullmatch(table) or table not in cfg.get("allowed_tables", []):
                failures.append({"code": "INVALID_RULE", "detail": "daily_reconciliation.slice_table"})
            else:
                required_tables.add(table)
                reconcile = True
        if reconcile and checks.get("date_continuity"):
            required_tables.add(checks["date_continuity"]["table"])

        # 2. Check _watermarks (freshness + sampling)
        wm_table = checks.get("watermark_table", "_watermarks")
        wm_ident = _safe_ident(wm_table)
        existing_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if wm_table not in existing_tables:
            failures.append({"code": "MISSING_WATERMARKS", "detail": f"Table '{wm_table}' not found in {db_path.name}"})
        else:
            try:
                if read_flags(con, wm_ident, source_name):
                    failures.append({"code":"SAMPLED_DATA","detail":"A source is sampled"})
            except (TypeError, ValueError):
                failures.append({"code":"MISSING_WATERMARKS","detail":"Missing or invalid sampling evidence"})
                info["status"]="FAIL"
                return info
            if required_tables:
                info["table_dates"] = _check_table_dates(
                    con, wm_ident, source_name, required_tables, existing_tables, last_included_d, failures
                )
            if source_name:
                wm_rows = con.execute(
                    f"SELECT source_name, CAST(max_closed_date AS VARCHAR), CAST(loaded_at_utc AS VARCHAR), is_sampled "
                    f"FROM {wm_ident} WHERE source_name = ?",
                    [source_name],
                ).fetchall()
            else:
                wm_rows = con.execute(
                    f"SELECT source_name, CAST(max_closed_date AS VARCHAR), CAST(loaded_at_utc AS VARCHAR), is_sampled "
                    f"FROM {wm_ident} ORDER BY source_name"
                ).fetchall()

            if not wm_rows:
                failures.append({"code": "MISSING_WATERMARKS", "detail": f"No watermark rows found (source={source_name})"})
            for src, max_closed_str, loaded_at, is_sampled in wm_rows:
                if not max_closed_str:
                    info["watermarks"].append({
                        "source_name": src,
                        "max_closed_date": None,
                        "loaded_at_utc": loaded_at,
                        "is_sampled": bool(is_sampled),
                    })
                    failures.append({
                        "code": "MISSING_WATERMARKS",
                        "detail": f"Source '{src}' has no max_closed_date (no temporal columns detected during profiling)",
                    })
                    continue
                max_closed = _parse_date(max_closed_str[:10])
                info["watermarks"].append({
                    "source_name": src,
                    "max_closed_date": str(max_closed),
                    "loaded_at_utc": loaded_at,
                    "is_sampled": bool(is_sampled),
                })
                if max_closed < last_included_d:
                    failures.append({
                        "code": "INCOMPLETE_WINDOW",
                        "detail": f"Source '{src}' is closed only through {max_closed}, but requested [{start_d}, {end_d}) needs through {last_included_d}",
                    })
        # 3. Check date continuity in daily table
        dc = checks.get("date_continuity")
        if dc:
            dc_tbl = dc.get("table")
            if not dc_tbl or dc_tbl not in existing_tables:
                failures.append({
                    "code": "MISSING_TABLE",
                    "detail": f"Table '{dc_tbl}' listed in date_continuity does not exist",
                })
            else:
                t_ident = _safe_ident(dc_tbl)
                c_ident = _safe_ident(dc["date_column"])
                excluded={_parse_date(str(d)) for d in dc.get("excluded_dates",[])}
                expected_days-=sum(start_d<=d<end_d for d in excluded)
                days=con.execute(
                    f"SELECT DISTINCT CAST({c_ident} AS DATE) FROM {t_ident} "
                    f"WHERE CAST({c_ident} AS DATE) >= ? AND CAST({c_ident} AS DATE) < ?",
                    [start_d,end_d]).fetchall()
                actual_days=sum(day not in excluded for day, in days)
                if actual_days < expected_days:
                    failures.append({
                        "code": "MISSING_DAYS",
                        "detail": f"Table '{dc_tbl}' has {actual_days} distinct days in [{start_d}, {end_d}), expected {expected_days}",
                    })

        _integrity(con, checks, failures)
        # 4. Check non-null keys
        for spec in checks.get("non_null_keys", []):
            tbl = spec["table"]
            if tbl not in existing_tables:
                failures.append({"code": "MISSING_TABLE", "detail": f"Table '{tbl}' listed in non_null_keys does not exist"})
                continue
            t_ident = _safe_ident(tbl)
            for col in spec["columns"]:
                c_ident = _safe_ident(col)
                null_cnt = con.execute(f"SELECT COUNT(*) FROM {t_ident} WHERE {c_ident} IS NULL").fetchone()[0]
                if null_cnt > 0:
                    failures.append({
                        "code": "NULL_KEYS",
                        "detail": f"{tbl}.{col} contains {null_cnt} NULL value(s)",
                    })

        # 5. Check expected enums (catches silent status/category drift)
        for spec in checks.get("expected_enums", []):
            tbl = spec["table"]
            col = spec["column"]
            allowed = set(spec["allowed"])
            if tbl not in existing_tables:
                failures.append({"code": "MISSING_TABLE", "detail": f"Table '{tbl}' listed in expected_enums does not exist"})
                continue
            t_ident = _safe_ident(tbl)
            c_ident = _safe_ident(col)
            observed = {
                r[0]
                for r in con.execute(f"SELECT DISTINCT {c_ident} FROM {t_ident} WHERE {c_ident} IS NOT NULL").fetchall()
            }
            unexpected = sorted(str(x) for x in (observed - allowed))
            if unexpected:
                failures.append({
                    "code": "UNEXPECTED_ENUM",
                    "detail": f"{tbl}.{col} has undocumented value(s): {unexpected}. Update metrics.yaml before calculating.",
                })

        if reconcile:
            if not dc or dc["table"] not in existing_tables or any(f["code"]=="MISSING_DAYS" for f in failures):
                failures.append({"code":"MISSING_CONTROL","detail":"Daily control unavailable"})
            elif not failures:
                version = info["metric_version"]["version"] if metric_name is not None else None
                _daily(con, cfg, rule, metric_name, version, tree if metric_name is not None else None,
                       start_d, end_d, failures)
                if not failures:
                    info["check_scopes"]["daily_sums"] = [rule["amount"], *rule.get("additional_sums", {})]
    finally:
        if connection is None:
            con.close()

    if failures:
        info["status"] = "FAIL"
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight slice validation before analytical SQL.")
    parser.add_argument("--db", required=True, type=Path, help="Path to DuckDB file")
    parser.add_argument("--metrics", required=True, type=Path, help="Path to metrics.yaml")
    parser.add_argument("--start", required=True, help="Inclusive start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Exclusive end date YYYY-MM-DD")
    parser.add_argument("--metric", default=None, help="Optional metric name to validate version boundaries")
    parser.add_argument("--source", default=None, help="Optional source_name filter in _watermarks")
    args = parser.parse_args()

    result = check_slice(
        db_path=args.db,
        metrics_path=args.metrics,
        start_str=args.start,
        end_str=args.end,
        metric_name=args.metric,
        source_name=args.source,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
