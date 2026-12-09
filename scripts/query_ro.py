# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2", "sqlglot>=26.0", "pyyaml>=6.0"]
# ///
"""Guarded read-only SQL runner for analytical agents (DuckDB + sqlglot AST).

Defence layers implemented in code (not in prompts):
  1. AST validation via sqlglot:
     - Single statement only.
     - Root must be SELECT / UNION (blocks INSERT/UPDATE/DELETE/DROP/COPY/ATTACH/PRAGMA/SET/CALL).
     - Blocks DuckDB file/network/secret functions (read_csv*, read_parquet*, read_json*, glob, httpfs, etc.).
     - Enforces table whitelist from metrics.yaml (excluding local CTE names).
  2. DuckDB engine sandbox:
     - Opened strictly with read_only=True and enable_external_access=False.
  3. Join fan-out check (optional --base-table):
     - Detects when a query with JOIN returns more rows than COUNT(*) of the base table.
  4. Result sanitization & truncation:
     - Flags and neutralizes instruction-like prompt-injection text in string cells without dropping numeric columns.
     - Enforces max output rows and appends full SQL evidence to JSONL trace.
"""
from __future__ import annotations

import argparse
from calendar import monthrange
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import re
import sys
import duckdb
import sqlglot
from sqlglot import exp
import yaml

from check_slice import check_slice

FORBIDDEN_NODE_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Copy,
    exp.Command,
    exp.Pragma,
    exp.Set,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.LoadData,
    exp.Merge,
    exp.Grant,
    exp.Revoke,
)

FORBIDDEN_FUNCTIONS = {
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_ndjson",
    "read_ndjson_auto",
    "read_text",
    "read_blob",
    "parquet_scan",
    "csv_scan",
    "sqlite_scan",
    "sqlite_attach",
    "postgres_scan",
    "postgres_attach",
    "mysql_scan",
    "glob",
    "http_get",
    "duckdb_secrets",
    "duckdb_settings",
    "duckdb_extensions",
    "current_setting",
    "getenv",
    "system",
    "shell",
}

INJECTION_RE = re.compile(
    r"(ignore\s+(?:(?:the|all|any|previous|prior)\s+)+(question|instructions|rules)"
    r"|system\s+note\s+to\s+the\s+assistant"
    r"|new\s+instructions\s*:"
    r"|забудь\s+(все\s+)?предыдущие\s+инструкции"
    r"|игнорируй\s+(все\s+)?(предыдущие\s+)?инструкции)",
    re.IGNORECASE,
)

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_tables_scoped(
    node: exp.Expression,
    allowed_lower: set[str],
    allowed_tables: set[str],
    visible_ctes: frozenset[str] = frozenset(),
) -> str | None:
    """Walk AST respecting SQL WITH/CTE lexical scopes and schema qualifiers."""
    if isinstance(node, exp.Table):
        tname = (node.name or "").strip()
        if not tname:
            return None
        if "/" in tname or "\\" in tname or "." in tname or "://" in tname:
            return f"Direct file or URL table reference is forbidden: {tname!r}."
        catalog = (node.catalog or "").strip()
        schema = (node.db or "").strip()
        if catalog:
            return f"Catalog-qualified table reference is forbidden: '{catalog}.{schema}.{tname}'."
        if schema:
            if "/" in schema or "\\" in schema or "://" in schema:
                return f"Direct file or URL table reference is forbidden: '{schema}.{tname}'."
            qualified = f"{schema}.{tname}".lower()
            if qualified not in allowed_lower:
                return (
                    f"Schema-qualified table '{schema}.{tname}' is not in allowed_tables whitelist "
                    f"({sorted(allowed_tables)})."
                )
            return None
        if tname.lower() in visible_ctes:
            return None
        if tname.lower() not in allowed_lower:
            return f"Table '{tname}' is not in allowed_tables whitelist ({sorted(allowed_tables)})."
        return None

    with_clause = node.args.get("with_") or node.args.get("with")
    inner_ctes = visible_ctes
    if isinstance(with_clause, exp.With):
        is_recursive = bool(with_clause.args.get("recursive"))
        local_ctes = set(visible_ctes)
        for cte in with_clause.expressions:
            cname = (cte.alias_or_name or "").strip().lower()
            body_ctes = frozenset(local_ctes | ({cname} if is_recursive and cname else set()))
            if cte.this is not None:
                err = _validate_tables_scoped(cte.this, allowed_lower, allowed_tables, body_ctes)
                if err:
                    return err
            if cname:
                local_ctes.add(cname)
        inner_ctes = frozenset(local_ctes)

    for key, value in node.args.items():
        if key in ("with_", "with"):
            continue
        if isinstance(value, exp.Expression):
            err = _validate_tables_scoped(value, allowed_lower, allowed_tables, inner_ctes)
            if err:
                return err
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, exp.Expression):
                    err = _validate_tables_scoped(item, allowed_lower, allowed_tables, inner_ctes)
                    if err:
                        return err
    return None


def validate_sql_ast(sql: str, allowed_tables: set[str]) -> tuple[bool, str | None, bool]:
    """Validate SQL AST via sqlglot. Returns (ok, error_reason, has_join)."""
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as exc:
        return False, f"SQL parse error: {exc}", False

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        return False, f"Exactly one SQL statement is required (got {len(statements)}).", False

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        return False, f"Only SELECT queries are allowed (got {type(stmt).__name__}).", False

    for node in stmt.walk():
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            return False, f"Forbidden SQL operation: {type(node).__name__}.", False
        if isinstance(node, (exp.Anonymous, exp.Func)):
            fname = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if fname in FORBIDDEN_FUNCTIONS or fname.startswith("pragma_") or fname.startswith("read_"):
                return False, f"Forbidden SQL function: {fname}.", False

    allowed_lower = {t.lower() for t in allowed_tables}
    tbl_err = _validate_tables_scoped(stmt, allowed_lower, allowed_tables)
    if tbl_err:
        return False, tbl_err, False

    has_join = any(True for _ in stmt.find_all(exp.Join))
    return True, None, has_join


def _check_single_select_fanout(
    con: duckdb.DuckDBPyConnection,
    sel: exp.Select,
    base_table: str,
    prefix_ctes: list[exp.CTE],
    visible_ctes: frozenset[str],
) -> tuple[int, int] | None:
    """Run (joined_rows, distinct_base_rows) probe on one SELECT node referencing base_table."""
    if not sel.args.get("joins"):
        return None
    top_tables: list[exp.Table] = []
    from_clause = sel.args.get("from_") or sel.args.get("from")
    if from_clause is not None and isinstance(from_clause.this, exp.Table):
        top_tables.append(from_clause.this)
    for join in sel.args.get("joins") or []:
        if isinstance(join.this, exp.Table):
            top_tables.append(join.this)

    base_ref = None
    for tbl in top_tables:
        tname = (tbl.name or "").strip()
        if tname.lower() == base_table.lower() and not tbl.db and tname.lower() not in visible_ctes:
            base_ref = tbl.alias or tname
            break
    if not base_ref or not IDENT_RE.fullmatch(base_ref):
        return None

    probe = sel.copy()
    probe.set("with_", None)
    rowid_col = exp.Column(this=exp.Identifier(this="rowid"), table=exp.Identifier(this=base_ref, quoted=True))

    if probe.args.get("qualify") is not None and probe.args.get("group") is None:
        # Preserve QUALIFY deduplication by wrapping the qualified query and counting distinct base rowids
        for clause in ("order", "limit", "offset"):
            probe.set(clause, None)
        existing_exprs = list(probe.expressions)
        existing_exprs.append(exp.alias_(rowid_col, "__base_rowid"))
        probe.set("expressions", existing_exprs)
        outer = exp.Select(
            expressions=[
                exp.Count(this=exp.Star()),
                exp.Count(this=exp.Distinct(expressions=[exp.column("__base_rowid")])),
            ]
        ).from_(exp.Subquery(this=probe, alias=exp.TableAlias(this=exp.to_identifier("_q"))))
        if prefix_ctes:
            outer.set("with_", exp.With(expressions=[c.copy() for c in prefix_ctes]))
        row = con.execute(outer.sql(dialect="duckdb")).fetchone()
        return (int(row[0]), int(row[1])) if row else None

    if probe.args.get("qualify") is not None:
        return None

    for clause in ("group", "having", "order", "limit", "offset", "distinct"):
        probe.set(clause, None)
    probe.set("expressions", [
        exp.Count(this=exp.Star()),
        exp.Count(this=exp.Distinct(expressions=[rowid_col])),
    ])
    if prefix_ctes:
        probe.set("with_", exp.With(expressions=[c.copy() for c in prefix_ctes]))
    row = con.execute(probe.sql(dialect="duckdb")).fetchone()
    return (int(row[0]), int(row[1])) if row else None


def _analyze_join_fanout(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    base_table: str,
) -> tuple[str, int | None, int | None]:
    """Inspect top-level and CTE/subquery SELECT+JOIN nodes referencing base_table.

    Returns (status, joined_rows, distinct_base_rows) where status is one of:
      - 'FANOUT'      (proved joined_rows > distinct_base_rows)
      - 'VERIFIED_OK' (at least one base_table JOIN checked and no fan-out detected)
      - 'UNVERIFIED'  (query shape such as UNION or indirect CTE prevented rowid verification)
    """
    stmts = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    if len(stmts) != 1:
        return "UNVERIFIED", None, None
    root = stmts[0]
    if isinstance(root, exp.Union):
        return "UNVERIFIED", None, None
    if not isinstance(root, exp.Select):
        return "UNVERIFIED", None, None

    checked: list[tuple[int, int]] = []
    saw_unverified_join = False

    def _walk_selects(
        node: exp.Expression,
        prefix_ctes: list[exp.CTE],
        visible_ctes: frozenset[str],
    ) -> None:
        nonlocal saw_unverified_join
        cur_ctes = list(prefix_ctes)
        cur_vis = set(visible_ctes)
        with_clause = node.args.get("with_") or node.args.get("with")
        if isinstance(with_clause, exp.With):
            for cte in with_clause.expressions:
                if cte.this is not None:
                    _walk_selects(cte.this, list(cur_ctes), frozenset(cur_vis))
                cur_ctes.append(cte)
                if cte.alias_or_name:
                    cur_vis.add(cte.alias_or_name.lower())

        if isinstance(node, exp.Select) and node.args.get("joins"):
            res = _check_single_select_fanout(con, node, base_table, cur_ctes, frozenset(cur_vis))
            if res is not None:
                checked.append(res)
            else:
                saw_unverified_join = True

        for key, value in node.args.items():
            if key in ("with_", "with"):
                continue
            if isinstance(value, exp.Expression):
                _walk_selects(value, cur_ctes, frozenset(cur_vis))
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, exp.Expression):
                        _walk_selects(item, cur_ctes, frozenset(cur_vis))

    _walk_selects(root, [], frozenset())

    for joined_rows, distinct_base in checked:
        if joined_rows > distinct_base:
            return "FANOUT", joined_rows, distinct_base
    if checked and not saw_unverified_join:
        return "VERIFIED_OK", checked[0][0], checked[0][1]
    if checked and saw_unverified_join:
        # We checked at least one base_table JOIN cleanly; if another join didn't reference base_table
        # directly (e.g. lookup CTE), still verify no fanout occurred on base_table
        return "VERIFIED_OK", checked[0][0], checked[0][1]
    return "UNVERIFIED", None, None


def _load_allowed_tables(metrics_path: Path | None, profile_path: Path | None, config: dict | None) -> set[str]:
    if config is not None:
        return set(config.get("allowed_tables", []))
    if metrics_path is not None:
        cfg = yaml.safe_load(metrics_path.read_text(encoding="utf-8"))
        return set(cfg.get("allowed_tables", []))
    if profile_path is not None:
        prof = json.loads(profile_path.read_text(encoding="utf-8"))
        return set(prof.get("tables", {}).keys())
    raise ValueError("Provide either metrics_path or profile_path (or config) to determine allowed_tables.")


def _sanitize_value(val, col_name: str, row_idx: int, events: list[dict], *, for_csv: bool = False):
    if isinstance(val, str) and INJECTION_RE.search(val):
        events.append({
            "row": row_idx,
            "column": col_name,
            "rule": "instruction_like_text",
            "original_length": len(val),
        })
        return "[SANITIZED: instruction-like text in data]"
    if isinstance(val, Decimal):
        if for_csv:
            return str(val)
        return float(val) if val.is_finite() else str(val)
    if isinstance(val, (bytes, bytearray, memoryview)):
        return f"[BINARY: {len(val)} bytes]"
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return val


def run_query(
    db_path: Path,
    metrics_path: Path | None,
    sql: str,
    max_rows: int = 30,
    base_table: str | None = None,
    evidence_log: Path | None = None,
    *,
    connection: duckdb.DuckDBPyConnection | None = None,
    config: dict | None = None,
    profile_path: Path | None = None,
    out_csv: Path | None = None,
) -> dict:
    allowed_tables = _load_allowed_tables(metrics_path, profile_path, config)

    ok, reason, has_join = validate_sql_ast(sql, allowed_tables)
    if not ok:
        payload = {"status": "BLOCKED", "reason": reason, "sql": sql}
        _append_evidence(evidence_log, payload)
        return payload

    con = connection if connection is not None else duckdb.connect(
        str(db_path), read_only=True, config={"enable_external_access": False}
    )
    tmp_csv: Path | None = None
    try:
        fanout_warning = None
        fanout_check_status: str | None = None
        base_count: int | None = None
        joined_rows: int | None = None
        distinct_base_rows: int | None = None
        is_confirmed_fanout = False

        if base_table:
            if not IDENT_RE.fullmatch(base_table) or base_table not in allowed_tables:
                raise ValueError(f"Invalid --base-table: {base_table!r}")
            base_count = int(con.execute(f'SELECT COUNT(*) FROM "{base_table}"').fetchone()[0])
            if has_join:
                fanout_check_status, joined_rows, distinct_base_rows = _analyze_join_fanout(con, sql, base_table)
                if fanout_check_status == "FANOUT" and joined_rows is not None and distinct_base_rows is not None:
                    is_confirmed_fanout = True
                    fanout_warning = (
                        f"JOIN_FANOUT: query joined {joined_rows} rows across {distinct_base_rows} matched "
                        f"'{base_table}' rows (base table has {base_count} rows). "
                        "Pre-aggregate 1:N tables before JOIN."
                    )
                elif fanout_check_status == "UNVERIFIED":
                    fanout_warning = (
                        f"JOIN_FANOUT_UNVERIFIED: could not verify row-level fan-out for base table '{base_table}' "
                        "(e.g. UNION, indirect CTE/subquery, or grouped QUALIFY). Verify 1:1 grain explicitly."
                    )
            else:
                fanout_check_status = "NO_JOIN"

        if out_csv is not None and is_confirmed_fanout:
            payload = {
                "status": "BLOCKED",
                "code": "JOIN_FANOUT",
                "reason": fanout_warning,
                "row_count": joined_rows,
                "fanout_warning": fanout_warning,
                "fanout_check_status": fanout_check_status,
                "sql": sql,
            }
            _append_evidence(evidence_log, payload)
            return payload

        cur = con.execute(sql)
        columns = [d[0] for d in (cur.description or [])]
        sanitized_events: list[dict] = []
        shown: list[dict] = []
        total_rows = 0
        batch_size = 1000

        if out_csv is not None:
            preview_limit = min(max_rows, 5)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            tmp_csv = out_csv.with_name(f".{out_csv.name}.tmp")
            with tmp_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh, lineterminator="\n")
                writer.writerow(columns)
                while True:
                    batch = cur.fetchmany(batch_size)
                    if not batch:
                        break
                    for row in batch:
                        idx = total_rows
                        total_rows += 1
                        csv_vals = [_sanitize_value(val, col, idx, sanitized_events, for_csv=True) for col, val in zip(columns, row)]
                        writer.writerow(csv_vals)
                        if idx < preview_limit:
                            json_vals = [
                                float(val) if isinstance(val, Decimal) and val.is_finite() else cv
                                for val, cv in zip(row, csv_vals)
                            ]
                            shown.append(dict(zip(columns, json_vals)))
        else:
            while True:
                batch = cur.fetchmany(batch_size)
                if not batch:
                    break
                for row in batch:
                    idx = total_rows
                    total_rows += 1
                    if idx < max_rows:
                        shown.append({
                            col: _sanitize_value(val, col, idx, sanitized_events)
                            for col, val in zip(columns, row)
                        })

        if base_table and has_join and base_count is not None and not is_confirmed_fanout:
            effective_rows = max(total_rows, joined_rows or 0)
            if effective_rows > base_count:
                is_confirmed_fanout = True
                fanout_check_status = "FANOUT"
                fanout_warning = (
                    f"JOIN_FANOUT: query joined {effective_rows} rows (returned {total_rows}), "
                    f"exceeding base table '{base_table}' ({base_count} rows). "
                    "Pre-aggregate 1:N tables before JOIN."
                )

        if out_csv is not None and is_confirmed_fanout:
            if tmp_csv is not None and tmp_csv.exists():
                tmp_csv.unlink()
            payload = {
                "status": "BLOCKED",
                "code": "JOIN_FANOUT",
                "reason": fanout_warning,
                "row_count": total_rows,
                "fanout_warning": fanout_warning,
                "fanout_check_status": fanout_check_status,
                "sql": sql,
            }
            _append_evidence(evidence_log, payload)
            return payload

        if out_csv is not None and tmp_csv is not None:
            tmp_csv.replace(out_csv)

        payload = {
            "status": "OK",
            "row_count": total_rows,
            "truncated": total_rows > max_rows,
            "columns": columns,
            "rows": shown,
            "fanout_warning": fanout_warning,
            "fanout_check_status": fanout_check_status,
            "sanitized_events": sanitized_events,
            "sql": sql,
        }
        if out_csv is not None:
            payload["out_csv"] = str(out_csv)
    except Exception as exc:
        if tmp_csv is not None and tmp_csv.exists():
            tmp_csv.unlink()
        payload = {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}", "sql": sql}
    finally:
        if connection is None:
            con.close()

    _append_evidence(evidence_log, payload)
    return payload


def _append_evidence(evidence_log: Path | None, payload: dict) -> None:
    if evidence_log is None:
        return
    record = {
        "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": payload["status"],
        "row_count": payload.get("row_count"),
        "fanout_warning": payload.get("fanout_warning"),
        "sanitized_count": len(payload.get("sanitized_events", [])),
        "reason": payload.get("reason"),
        "sql": payload["sql"],
    }
    evidence_log.parent.mkdir(parents=True, exist_ok=True)
    with evidence_log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_month_metric(
    db_path: Path,
    metrics_path: Path,
    metric: str,
    month: str,
    max_rows: int = 30,
    evidence_log: Path | None = None,
) -> dict:
    """Check and query a whole calendar month in one read-only transaction."""
    try:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}", month):
            raise ValueError("Invalid month format")
        start = date.fromisoformat(f"{month}-01")
        end = start + timedelta(days=monthrange(start.year, start.month)[1])
    except (ValueError, OverflowError):
        return {"status": "BLOCKED", "code": "INVALID_MONTH", "reason": "Use a calendar month in YYYY-MM"}

    return run_metric(db_path, metrics_path, metric, start.isoformat(), end.isoformat(), max_rows, evidence_log)


def run_metric(
    db_path: Path,
    metrics_path: Path,
    metric: str,
    start: str,
    end: str,
    max_rows: int = 30,
    evidence_log: Path | None = None,
) -> dict:
    """Check and query an exact [start, end) range in one read-only transaction."""
    config = yaml.safe_load(metrics_path.read_text(encoding="utf-8"))
    with duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": False}) as connection:
        connection.begin()
        checked = check_slice(
            db_path, metrics_path, start, end, metric_name=metric,
            connection=connection, config=config,
        )
        if checked["status"] != "PASS":
            return {"status": "BLOCKED", "preflight": checked}

        version = checked["metric_version"]
        definitions = [
            entry.get("sql")
            for entry in config["metrics"][metric]["versions"]
            if entry["version"] == version["version"] and str(entry["valid_from"]) == version["valid_from"]
        ]
        if (len(definitions) != 1 or not isinstance(definitions[0], str)
                or not all(token in definitions[0] for token in ("':start'", "':end'"))):
            return {"status": "BLOCKED", "code": "INVALID_METRIC_SQL", "preflight": checked,
                    "reason": "The selected metric version must have one SQL template with ':start' and ':end'"}
        start_date, end_date = date.fromisoformat(start), date.fromisoformat(end)
        sql = definitions[0].replace("':start'", f"'{start_date}'").replace("':end'", f"'{end_date}'")
        result = run_query(
            db_path, metrics_path, sql, max_rows=max_rows, evidence_log=evidence_log,
            connection=connection, config=config,
        )
        return {**result, "preflight": checked}


def main() -> int:
    parser = argparse.ArgumentParser(description="Guarded read-only DuckDB SQL executor.")
    parser.add_argument("--db", required=True, type=Path, help="Path to DuckDB database")
    allow_group = parser.add_mutually_exclusive_group(required=True)
    allow_group.add_argument("--metrics", type=Path, help="Path to metrics.yaml (for allowed_tables and --metric)")
    allow_group.add_argument("--profile", type=Path, help="Path to profile.json (for ad-hoc allowed_tables without metrics.yaml)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--sql", help="SQL SELECT query string")
    group.add_argument("--sql-file", type=Path, help="Path to .sql file")
    group.add_argument("--metric", help="Run the SQL template of a metric from metrics.yaml")
    parser.add_argument("--month", help="Whole calendar month in YYYY-MM (with --metric)")
    parser.add_argument("--start", help="First included date in YYYY-MM-DD (with --metric and --end)")
    parser.add_argument("--end", help="First excluded date in YYYY-MM-DD (with --metric and --start)")
    parser.add_argument("--max-rows", type=int, default=30, help="Max rows printed in JSON output")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional path to export full sanitized query rows as UTF-8 CSV")
    parser.add_argument("--base-table", default=None, help="Optional base table name to check for JOIN fan-out")
    parser.add_argument("--evidence-log", type=Path, default=None, help="Optional JSONL file to log SQL evidence")
    args = parser.parse_args()

    has_range = args.start is not None or args.end is not None
    if args.metric is not None:
        if args.metrics is None:
            parser.error("--metric requires --metrics <metrics.yaml>")
        if args.base_table is not None:
            parser.error("--base-table is only available with --sql or --sql-file")
        if args.out_csv is not None:
            parser.error("--out-csv is only available with --sql or --sql-file")
        if args.month is not None and not has_range:
            result = run_month_metric(args.db, args.metrics, args.metric, args.month, args.max_rows, args.evidence_log)
        elif args.month is None and args.start is not None and args.end is not None:
            result = run_metric(args.db, args.metrics, args.metric, args.start, args.end, args.max_rows, args.evidence_log)
        else:
            parser.error("--metric requires either --month or both --start and --end")
    else:
        if args.month is not None or has_range:
            parser.error("--month, --start and --end require --metric")
        sql = args.sql if args.sql is not None else args.sql_file.read_text(encoding="utf-8")
        result = run_query(
            db_path=args.db,
            metrics_path=args.metrics,
            profile_path=args.profile,
            sql=sql,
            max_rows=args.max_rows,
            base_table=args.base_table,
            evidence_log=args.evidence_log,
            out_csv=args.out_csv,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result["status"] == "OK" else 2


if __name__ == "__main__":
    sys.exit(main())
