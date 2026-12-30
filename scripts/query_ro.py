# /// script
# requires-python = ">=3.13"
# dependencies = ["duckdb>=1.2", "sqlglot>=26.0", "pyyaml>=6.0"]
# ///
"""Guarded read-only SQL runner for analytical agents (DuckDB + sqlglot AST).

Defence layers implemented in code (not in prompts):
  1. AST validation via sqlglot:
     - Single statement only.
     - Root must be SELECT / UNION (blocks INSERT/UPDATE/DELETE/DROP/COPY/ATTACH/PRAGMA/SET/CALL).
     - Whitelists table-valued functions (range, generate_series, unnest only) and blocks file/network/catalog functions.
     - Enforces lexical-scope table whitelist from metrics.yaml / profile.json (excluding local CTE names).
  2. DuckDB engine sandbox:
     - Opened strictly with read_only=True, enable_external_access=False, and session TimeZone from metrics.yaml.
  3. Join fan-out check (optional --base-table):
     - Compares joined row count against distinct base-table rowids across top-level and CTE SELECT+JOIN nodes,
       respecting QUALIFY deduplication and fan-out-invariant COUNT(DISTINCT)/MIN/MAX queries.
  4. Result sanitization & streaming:
     - Flags and neutralizes instruction-like prompt-injection text and masks email/phone PII without leaking raw snippets.
     - Streams rows via fetchmany, enforces max output rows, and appends SQL evidence when --evidence-log is set.
"""
from __future__ import annotations

import argparse
from calendar import monthrange
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
import hashlib
import tempfile
from pathlib import Path
import re
import sys
import duckdb
import sqlglot
from sqlglot import exp
import yaml

from check_slice import apply_session_timezone, check_slice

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
    "query",
    "query_table",
    "sniff_csv",
    "parquet_metadata",
    "parquet_schema",
    "parquet_file_metadata",
    "current_setting",
    "getenv",
    "system",
    "shell",
}

ALLOWED_TABLE_FUNCTIONS = {"range", "generate_series", "unnest"}
MAX_SANITIZED_EVENTS = 50

INJECTION_RE = re.compile(
    r"(ignore\s+(?:(?:the|all|any|previous|prior)\s+)+(question|instructions|rules)"
    r"|system\s+note\s+to\s+the\s+assistant"
    r"|new\s+instructions\s*:"
    r"|забудь\s+(все\s+)?предыдущие\s+инструкции"
    r"|игнорируй\s+(все\s+)?(предыдущие\s+)?инструкции)",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ISO_DATE_OR_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$")
PHONE_INLINE_RE = re.compile(
    r"(?<!\d)(?:\+\d[\d\s().-]{8,18}\d|\(\d{3}\)[\s.-]?\d{3}[\s.-]\d{2,4}(?:[\s.-]\d{2})?|\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b)(?!\d)"
)
PII_PHONE_COL_TOKENS = ("phone", "mobile", "tel", "msisdn")
PII_EMAIL_COL_TOKENS = ("email", "e_mail", "mail")
PII_SECRET_COL_TOKENS = ("passport", "ssn", "secret", "password", "token")

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _is_allowed_table_func(expr: exp.Expression) -> bool:
    if isinstance(expr, (exp.GenerateSeries, exp.Unnest)):
        return True
    if isinstance(expr, exp.Anonymous):
        return expr.name.lower() in ALLOWED_TABLE_FUNCTIONS
    if isinstance(expr, exp.Func):
        return expr.sql_name().lower() in ALLOWED_TABLE_FUNCTIONS
    return False


def _validate_tables_scoped(
    node: exp.Expression,
    allowed_lower: set[str],
    allowed_tables: set[str],
    visible_ctes: frozenset[str] = frozenset(),
) -> str | None:
    """Walk AST respecting SQL WITH/CTE lexical scopes, schema qualifiers, and table-function whitelist."""
    if isinstance(node, (exp.From, exp.Join, exp.Lateral)) and node.this is not None:
        if isinstance(node.this, (exp.Anonymous, exp.Func)) and not _is_allowed_table_func(node.this):
            fname = node.this.name if isinstance(node.this, exp.Anonymous) else node.this.sql_name()
            return (
                f"Table-valued function '{fname}' is forbidden "
                f"(allowed table functions: {sorted(ALLOWED_TABLE_FUNCTIONS)})."
            )

    if isinstance(node, exp.Table):
        if not isinstance(node.this, exp.Identifier):
            if node.this is not None and _is_allowed_table_func(node.this):
                # Recursively validate subqueries/expressions inside allowed table-function arguments!
                return _validate_tables_scoped(node.this, allowed_lower, allowed_tables, visible_ctes)
            fname = (
                node.this.name
                if isinstance(node.this, exp.Anonymous)
                else (node.this.sql_name() if isinstance(node.this, exp.Func) else type(node.this).__name__)
            )
            return (
                f"Table-valued function or non-table source '{fname}' is forbidden "
                f"(allowed table functions: {sorted(ALLOWED_TABLE_FUNCTIONS)})."
            )
        tname = (node.name or "").strip()
        if not tname:
            return "Empty or non-identifier table reference is forbidden."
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
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError) as exc:
        # The parser's raw diagnostic may include SQL literals.
        return False, f"SQL parse error: {type(exc).__name__}. Check syntax and quoting.", False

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
            if (
                fname in FORBIDDEN_FUNCTIONS
                or fname.startswith("pragma_")
                or fname.startswith("read_")
                or fname.startswith("duckdb_")
            ):
                return False, f"Forbidden SQL function: {fname}.", False

    allowed_lower = {t.lower() for t in allowed_tables}
    tbl_err = _validate_tables_scoped(stmt, allowed_lower, allowed_tables)
    if tbl_err:
        return False, tbl_err, False

    has_join = any(True for _ in stmt.find_all(exp.Join))
    return True, None, has_join


def _is_fanout_invariant_select(sel: exp.Select) -> bool:
    """Return True if SELECT aggregates only via fan-out-invariant ops (COUNT(DISTINCT), MIN, MAX)."""
    aggs: list[exp.AggFunc] = []
    for expr in sel.expressions:
        for agg in expr.find_all(exp.AggFunc):
            aggs.append(agg)
    having = sel.args.get("having")
    if having is not None:
        for agg in having.find_all(exp.AggFunc):
            aggs.append(agg)
    if not aggs:
        return False
    for agg in aggs:
        if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Distinct):
            continue
        if isinstance(agg, (exp.Min, exp.Max)):
            continue
        return False
    return True


def _check_single_select_fanout(
    con: duckdb.DuckDBPyConnection,
    sel: exp.Select,
    target_table: str,
    prefix_ctes: list[exp.CTE],
    visible_ctes: frozenset[str],
    *,
    is_root: bool = False,
    with_recursive: bool = False,
) -> tuple[str, int, int] | None:
    """Run (status, joined_rows, distinct_target_rows) probe on one SELECT node referencing target_table."""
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
        if tname.lower() == target_table.lower() and not tbl.db and tname.lower() not in visible_ctes:
            base_ref = tbl.alias or tname
            break
    if not base_ref or not IDENT_RE.fullmatch(base_ref):
        return None

    probe = sel.copy()
    probe.set("with_", None)
    rowid_col = exp.Column(this=exp.Identifier(this="rowid"), table=exp.Identifier(this=base_ref, quoted=True))

    def _attach_ctes(q: exp.Select) -> None:
        if prefix_ctes:
            q.set("with_", exp.With(expressions=[c.copy() for c in prefix_ctes], recursive=with_recursive))

    if probe.args.get("qualify") is not None and probe.args.get("group") is None:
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
        _attach_ctes(outer)
        row = con.execute(outer.sql(dialect="duckdb")).fetchone()
        if not row:
            return None
        j_rows, d_rows = int(row[0]), int(row[1])
        return ("FANOUT" if j_rows > d_rows else "OK"), j_rows, d_rows

    if probe.args.get("qualify") is not None:
        return None

    is_distinct_no_group = bool(probe.args.get("distinct")) and probe.args.get("group") is None
    for clause in ("group", "having", "order", "limit", "offset", "distinct"):
        probe.set(clause, None)
    probe.set("expressions", [
        exp.Count(this=exp.Star()),
        exp.Count(this=exp.Distinct(expressions=[rowid_col])),
    ])
    _attach_ctes(probe)
    row = con.execute(probe.sql(dialect="duckdb")).fetchone()
    if not row:
        return None
    j_rows, d_rows = int(row[0]), int(row[1])

    if j_rows <= d_rows:
        return "OK", j_rows, d_rows

    # Fan-out exists at the JOIN level — check if this SELECT mathematically eliminates it
    if _is_fanout_invariant_select(sel):
        return "OK", d_rows, d_rows

    if is_distinct_no_group:
        # Check per-base-rowid uniqueness after DISTINCT (prevents LEFT JOIN NULL-collapse false OK)
        dist_probe = sel.copy()
        dist_probe.set("with_", None)
        for clause in ("order", "limit", "offset"):
            dist_probe.set(clause, None)
        dist_exprs = list(dist_probe.expressions)
        dist_exprs.append(exp.alias_(rowid_col, "__base_rowid"))
        dist_probe.set("expressions", dist_exprs)
        outer = exp.Select(
            expressions=[
                exp.Count(this=exp.Star()),
                exp.Count(this=exp.Distinct(expressions=[exp.column("__base_rowid")])),
            ]
        ).from_(exp.Subquery(this=dist_probe, alias=exp.TableAlias(this=exp.to_identifier("_d"))))
        _attach_ctes(outer)
        d_out = con.execute(outer.sql(dialect="duckdb")).fetchone()
        if d_out and int(d_out[0]) <= int(d_out[1]):
            return "OK", int(d_out[0]), int(d_out[1])

    return "FANOUT", j_rows, d_rows


def _analyze_join_fanout(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    base_table: str,
) -> tuple[str, int | None, int | None, str | None]:
    """Inspect top-level and CTE/subquery SELECT+JOIN nodes for fan-out.

    Returns (status, joined_rows, distinct_base_rows, fanout_table) where status is one of:
      - 'FANOUT'      (proved joined_rows > distinct_rows on base_table or a CTE's leading FROM table)
      - 'VERIFIED_OK' (every SELECT+JOIN in the query was verified and none fanned out)
      - 'UNVERIFIED'  (at least one JOIN/UNION/grouped-QUALIFY could not be verified)
    """
    stmts = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    if len(stmts) != 1:
        return "UNVERIFIED", None, None, None
    root = stmts[0]
    if isinstance(root, exp.Union) or not isinstance(root, exp.Select):
        return "UNVERIFIED", None, None, None

    checked: list[tuple[str, int, int, str]] = []
    saw_unverified_join = False

    def _walk_selects(
        node: exp.Expression,
        prefix_ctes: list[exp.CTE],
        visible_ctes: frozenset[str],
        with_recursive: bool = False,
    ) -> None:
        nonlocal saw_unverified_join
        cur_ctes = list(prefix_ctes)
        cur_vis = set(visible_ctes)
        cur_rec = with_recursive
        with_clause = node.args.get("with_") or node.args.get("with")
        if isinstance(with_clause, exp.With):
            if with_clause.args.get("recursive"):
                cur_rec = True
            for cte in with_clause.expressions:
                if cte.this is not None:
                    _walk_selects(cte.this, list(cur_ctes), frozenset(cur_vis), cur_rec)
                cur_ctes.append(cte)
                if cte.alias_or_name:
                    cur_vis.add(cte.alias_or_name.lower())

        if isinstance(node, exp.Select) and node.args.get("joins"):
            res = _check_single_select_fanout(
                con, node, base_table, cur_ctes, frozenset(cur_vis), is_root=(node is root), with_recursive=cur_rec
            )
            checked_tbl = base_table
            if res is None:
                from_clause = node.args.get("from_") or node.args.get("from")
                if from_clause is not None and isinstance(from_clause.this, exp.Table):
                    lead_name = (from_clause.this.name or "").strip()
                    if lead_name and not from_clause.this.db and lead_name.lower() not in cur_vis:
                        res = _check_single_select_fanout(
                            con, node, lead_name, cur_ctes, frozenset(cur_vis), is_root=False, with_recursive=cur_rec
                        )
                        checked_tbl = lead_name
            if res is not None:
                checked.append((res[0], res[1], res[2], checked_tbl))
            else:
                saw_unverified_join = True

        for key, value in node.args.items():
            if key in ("with_", "with"):
                continue
            if isinstance(value, exp.Expression):
                _walk_selects(value, cur_ctes, frozenset(cur_vis), cur_rec)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, exp.Expression):
                        _walk_selects(item, cur_ctes, frozenset(cur_vis), cur_rec)

    _walk_selects(root, [], frozenset(), False)

    for st, joined_rows, distinct_base, tbl_checked in checked:
        if st == "FANOUT":
            return "FANOUT", joined_rows, distinct_base, tbl_checked
    if checked and not saw_unverified_join:
        return "VERIFIED_OK", checked[0][1], checked[0][2], checked[0][3]
    return "UNVERIFIED", None, None, None


def _load_allowed_and_timezone(
    metrics_path: Path | None, profile_path: Path | None, config: dict | None
) -> tuple[set[str], str | None]:
    if config is not None:
        return set(config.get("allowed_tables", [])), config.get("timezone")
    if metrics_path is not None:
        cfg = yaml.safe_load(metrics_path.read_text(encoding="utf-8"))
        return set(cfg.get("allowed_tables", [])), cfg.get("timezone")
    if profile_path is not None:
        prof = json.loads(profile_path.read_text(encoding="utf-8"))
        return set(prof.get("tables", {}).keys()), None
    raise ValueError("Provide either metrics_path or profile_path (or config) to determine allowed_tables.")


def _record_sanitized(events: list[dict], counter: list[int], item: dict) -> None:
    counter[0] += 1
    if len(events) < MAX_SANITIZED_EVENTS:
        events.append(item)


def _sanitize_value(
    val,
    col_name: str,
    row_idx: int,
    events: list[dict],
    counter: list[int],
    *,
    for_csv: bool = False,
):
    if val is not None:
        col_low = col_name.lower()
        if any(tok in col_low for tok in PII_SECRET_COL_TOKENS):
            _record_sanitized(events, counter, {"row": row_idx, "column": col_name, "rule": "pii_secret_column"})
            return "[REDACTED: pii]"
        if any(tok in col_low for tok in PII_EMAIL_COL_TOKENS):
            _record_sanitized(events, counter, {"row": row_idx, "column": col_name, "rule": "pii_email"})
            return "[REDACTED: email]"
        if any(tok in col_low for tok in PII_PHONE_COL_TOKENS):
            digits = sum(ch.isdigit() for ch in str(val))
            if digits >= 7:
                _record_sanitized(events, counter, {"row": row_idx, "column": col_name, "rule": "pii_phone"})
                return "[REDACTED: phone]"
    if isinstance(val, str):
        if INJECTION_RE.search(val):
            _record_sanitized(events, counter, {
                "row": row_idx,
                "column": col_name,
                "rule": "instruction_like_text",
                "original_length": len(val),
            })
            return "[SANITIZED: instruction-like text in data]"
        stripped = val.strip()
        if EMAIL_RE.search(stripped):
            _record_sanitized(events, counter, {"row": row_idx, "column": col_name, "rule": "pii_email"})
            return "[REDACTED: email]"
        if not ISO_DATE_OR_TS_RE.fullmatch(stripped) and PHONE_INLINE_RE.search(stripped):
            _record_sanitized(events, counter, {"row": row_idx, "column": col_name, "rule": "pii_phone"})
            return "[REDACTED: phone]"
    if isinstance(val, Decimal):
        if for_csv:
            return str(val)
        return float(val) if val.is_finite() else str(val)
    if isinstance(val, (bytes, bytearray, memoryview)):
        return f"[BINARY: {len(val)} bytes]"
    if hasattr(val, "isoformat"):
        return val.isoformat()
    return val


def _collision(output, *protected):
    if output is None:
        return None
    for path in protected:
        if path is None:
            continue
        if output.resolve() == path.resolve() or (output.exists() and path.exists() and output.samefile(path)):
            return {"status": "BLOCKED", "code": "IO_PATH_COLLISION", "reason": "Use separate input, export and evidence files"}
    return None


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
    strict_fanout: bool = False,
) -> dict:
    if collision := _collision(evidence_log, db_path, metrics_path, profile_path, out_csv):
        return collision
    if collision := _collision(out_csv, db_path, metrics_path, profile_path):
        return collision
    allowed_tables, session_tz = _load_allowed_and_timezone(metrics_path, profile_path, config)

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
        if connection is None:
            apply_session_timezone(con, session_tz)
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
                fanout_check_status, joined_rows, distinct_base_rows, fanout_tbl = _analyze_join_fanout(
                    con, sql, base_table
                )
                if fanout_check_status == "FANOUT" and joined_rows is not None and distinct_base_rows is not None:
                    is_confirmed_fanout = True
                    target_label = fanout_tbl or base_table
                    fanout_warning = (
                        f"JOIN_FANOUT: query joined {joined_rows} rows across {distinct_base_rows} matched "
                        f"'{target_label}' rows (base table '{base_table}' has {base_count} rows). "
                        "Pre-aggregate 1:N tables before JOIN."
                    )
                elif fanout_check_status == "UNVERIFIED":
                    fanout_warning = (
                        f"JOIN_FANOUT_UNVERIFIED: could not verify row-level fan-out for base table '{base_table}' "
                        "(e.g. UNION, indirect CTE/subquery, or grouped QUALIFY). Verify 1:1 grain explicitly."
                    )
            else:
                fanout_check_status = "NO_JOIN"

        if (strict_fanout or out_csv is not None) and (is_confirmed_fanout or fanout_check_status == "UNVERIFIED"):
            block_code = "JOIN_FANOUT" if is_confirmed_fanout else "JOIN_FANOUT_UNVERIFIED"
            payload = {
                "status": "BLOCKED",
                "code": block_code,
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
        sanitized_counter = [0]
        shown: list[dict] = []
        total_rows = 0
        batch_size = 1000

        if out_csv is not None:
            preview_limit = min(max_rows, 5)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=out_csv.parent, delete=False, encoding="utf-8", newline="") as fh:
                tmp_csv = Path(fh.name)
                writer = csv.writer(fh, lineterminator="\n")
                writer.writerow(columns)
                while True:
                    batch = cur.fetchmany(batch_size)
                    if not batch:
                        break
                    for row in batch:
                        idx = total_rows
                        total_rows += 1
                        csv_vals = [
                            _sanitize_value(val, col, idx, sanitized_events, sanitized_counter, for_csv=True)
                            for col, val in zip(columns, row)
                        ]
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
                            col: _sanitize_value(val, col, idx, sanitized_events, sanitized_counter)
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

        if (strict_fanout or out_csv is not None) and is_confirmed_fanout:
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
            "sanitized_total_count": sanitized_counter[0],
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
        "sanitized_count": payload.get("sanitized_total_count", len(payload.get("sanitized_events", []))),
        "reason": payload.get("reason"),
        "sql": payload["sql"],
    }
    _write_record(evidence_log,record)


def _write_record(evidence_log,record):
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
    if collision := _collision(evidence_log, db_path, metrics_path):
        return collision
    try:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}", month):
            raise ValueError("Invalid month format")
        start = date.fromisoformat(f"{month}-01")
        end = start + timedelta(days=monthrange(start.year, start.month)[1])
    except (ValueError, OverflowError):
        result = {"status": "BLOCKED", "code": "INVALID_MONTH", "reason": "Use a calendar month in YYYY-MM"}

        _metric_event(evidence_log,db_path,metric,{"month":month},result)
        return result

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
    if collision := _collision(evidence_log, db_path, metrics_path):
        return collision
    try:
        result = _calculate(db_path,metrics_path,metric,start,end,max_rows)
    except Exception:
        _metric_event(evidence_log,db_path,metric,{"start":start,"end":end},{"status":"ERROR","code":"REQUEST_ERROR"})
        raise
    _metric_event(evidence_log,db_path,metric,{"start":start,"end":end},result)
    return result


def _metric_event(log, db, key, period, result):
    if log is None:
        return
    check = result.get("preflight", {})
    version = (check.get("metric_version") or {}).get("version")
    codes = [item["code"] for item in check.get("failures", [])]
    ok = result["status"] == "OK"
    identity = str(db.resolve())
    if db.is_file():
        stat = db.stat()
        identity += f":{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"
    record = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot": hashlib.sha256(identity.encode()).hexdigest(),
        "status": result["status"],
        "metric": key if IDENT_RE.fullmatch(key) else None,
        "version": version if re.fullmatch(r"[a-zA-Z0-9_.-]+", str(version)) else None,
        "period": {
            k: v if re.fullmatch(r"[0-9-]{1,10}", v) else None
            for k, v in period.items()
        },
        "stage": "complete" if ok else ("preflight" if codes or not check else "query"),
        "reason": None
        if ok
        else (",".join(codes) or result.get("code") or "QUERY_FAILED"),
        "row_count": result.get("row_count"),
    }
    if ok:
        sql = result["sql"]
        record["sql_sha256"] = hashlib.sha256(sql.encode()).hexdigest()
        # Keep only the requested date literals. Drop comments and other literal values.
        tree = sqlglot.parse_one(sql, read="duckdb")
        for node in tree.walk():
            node.comments = None
            if isinstance(node, exp.Literal) and node.this not in period.values():
                node.replace(exp.Placeholder())
        record["sql"] = tree.sql(dialect="duckdb")
    _write_record(log, record)


def _calculate(db_path, metrics_path, metric, start, end, max_rows):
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
            db_path, metrics_path, sql, max_rows=max_rows, evidence_log=None,
            connection=connection, config=config, base_table=version["base_table"], strict_fanout=True,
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
        for output in (args.out_csv, args.evidence_log):
            if collision := _collision(output, args.sql_file):
                print(json.dumps(collision))
                return 2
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
