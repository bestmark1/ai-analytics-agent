# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "duckdb>=1.2",
#   "numpy>=2.0",
#   "openpyxl>=3.1",
#   "pandas>=2.2",
#   "pyyaml>=6.0",
#   "sqlalchemy>=2.0",
#   "psycopg[binary]>=3.2",
#   "pymysql>=1.1",
#   "clickhouse-connect>=0.8",
# ]
# ///
"""Universal read-only data ingestor and profiler for AI Analytics Agent onboarding.

Supports out of the box:
  - Local files: CSV, TSV, Excel (.xlsx), JSON/JSONL, Parquet, SQLite (.db/.sqlite/.sqlite3), DuckDB (.duckdb)
  - Remote server DBs via local .env file (ANALYTICS_DB_URL — NEVER pass passwords on CLI or in chat):
      PostgreSQL (postgresql://...), MySQL (mysql://...), ClickHouse (clickhouse://... / clickhouses://...), SQLite

Outputs:
  1. Local DuckDB snapshot (snapshot.duckdb) with an auto-populated `_watermarks` table.
  2. Compact `profile.json` listing schemas, NULL shares, enum candidates (<=20 distinct),
     duplicate ID checks, date ranges, incomplete last-day detection, and suspicious timestamp shifts
     (e.g. paid_at vs created_at +3h) so the agent can ask targeted onboarding questions.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import urlparse
import duckdb
import numpy as np
import pandas as pd
import secrets
from _sampling import sampled

SAFE_TABLE_RE = re.compile(r"[^A-Za-z0-9_]+")
SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
QUALIFIED_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$")
INJECTION_RE = re.compile(
    r"(ignore\s+(?:(?:the|all|any|previous|prior)\s+)+(question|instructions|rules)"
    r"|system\s+note\s+to\s+the\s+assistant"
    r"|new\s+instructions\s*:"
    r"|забудь\s+(все\s+)?предыдущие\s+инструкции"
    r"|игнорируй\s+(все\s+)?(предыдущие\s+)?инструкции)",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ISO_TS_NAIVE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$")
ISO_DATE_OR_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?$")
PHONE_RE = re.compile(r"^(?:\+\d[\d\s().-]{8,18}\d|\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{2,4}(?:[\s.-]\d{2})?)$")
LEADING_ZERO_RE = re.compile(r"^[+-]?0\d+$")
INT_STR_RE = re.compile(r"^[+-]?\d+$")
FLOAT_STR_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1
PII_COL_TOKENS = ("email", "e_mail", "mail", "phone", "mobile", "tel", "msisdn", "passport", "ssn", "secret", "password", "token")
FUTURE_HORIZON_TOKENS = ("expir", "valid_to", "valid_until", "contract_end", "due_date", "maturity", "deadline")


def _infer_safe_csv_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw string CSV/Excel columns while preserving leading-zero keys, 64-bit IDs, and ISO dates."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        non_null = s.dropna()
        if len(non_null) == 0:
            continue
        if non_null.str.match(LEADING_ZERO_RE).any():
            continue
        low = non_null.str.lower()
        if low.isin({"true", "false"}).all():
            out[col] = s.str.lower().map({"true": True, "false": False}).astype("boolean")
            continue
        if non_null.str.fullmatch(INT_STR_RE).all():
            parsed = [int(v) for v in non_null.tolist()]
            if min(parsed) >= INT64_MIN and max(parsed) <= INT64_MAX:
                if s.isna().any():
                    out[col] = pd.array([int(v) if pd.notna(v) else pd.NA for v in s.tolist()], dtype="Int64")
                else:
                    out[col] = np.array(parsed, dtype=np.int64)
            continue
        if non_null.str.fullmatch(FLOAT_STR_RE).all():
            num = pd.to_numeric(s, errors="coerce")
            finite_mask = num.dropna().to_numpy(dtype=float)
            if len(finite_mask) == len(non_null) and np.isfinite(finite_mask).all():
                out[col] = num
            continue
        if non_null.str.fullmatch(ISO_DATE_RE).all():
            dt_parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
            if dt_parsed.notna().sum() == len(non_null):
                out[col] = dt_parsed.dt.date
            continue
        if non_null.str.fullmatch(ISO_TS_NAIVE_RE).all():
            ts_parsed = pd.to_datetime(s, format="mixed", errors="coerce")
            if ts_parsed.notna().sum() == len(non_null):
                out[col] = ts_parsed
    return out


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sanitize_table_name(raw: str) -> str:
    cleaned = SAFE_TABLE_RE.sub("_", raw.strip()).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def _register_table_source(table_sources: dict[str, str], table_name: str, source_desc: str) -> None:
    if table_name in table_sources:
        raise ValueError(
            f"Table name collision for '{table_name}': both '{table_sources[table_name]}' and '{source_desc}' "
            "map to the same normalized table name. Rename or separate inputs before ingesting."
        )
    table_sources[table_name] = source_desc


def _sanitize_enum_values(col_name: str, vals: list[str], tbl: str, traps: list[dict]) -> tuple[list[str] | None, bool]:
    col_low = col_name.lower()
    if any(tok in col_low for tok in PII_COL_TOKENS):
        return None, True
    str_vals = [str(v) for v in vals]
    pii_hits = sum(
        1
        for v in str_vals
        if EMAIL_RE.fullmatch(v.strip())
        or (not ISO_DATE_OR_TS_RE.fullmatch(v.strip()) and PHONE_RE.fullmatch(v.strip()))
    )
    if str_vals and (pii_hits / len(str_vals)) >= 0.5:
        return None, True
    cleaned: list[str] = []
    flagged_injection = False
    for v in str_vals:
        if INJECTION_RE.search(v):
            cleaned.append("[SANITIZED: instruction-like text]")
            flagged_injection = True
        else:
            cleaned.append(v)
    if flagged_injection:
        traps.append({
            "code": "PROMPT_INJECTION_SUSPECTED",
            "table": tbl,
            "column": col_name,
            "detail": f"{tbl}.{col_name} contains instruction-like text in string values (redacted from profile.json)",
        })
    return cleaned, False


def _load_env_file(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


SAFE_NA_VALUES = ["", "NULL", "null", "NaN", "nan", "N/A", "n/a", "#N/A"]


def _snapshot_limits(src, tables, watermark):
    rows = src.execute(f"SELECT * FROM {_quote_ident(watermark)}")
    names = [c[0].lower() for c in rows.description]
    records = [dict(zip(names, row)) for row in rows.fetchall()]
    if not records or any(not isinstance(r.get("is_sampled"), bool) for r in records):
        raise ValueError("Require a boolean is_sampled in every watermark row")
    dates = {t: [] for t in tables}
    global_dates = []
    sources = []
    for row in records:
        try:
            bound = date.fromisoformat(str(row.get("max_closed_date")))
            mapping = json.loads(row.get("table_dates"))
            if not isinstance(mapping, dict):
                raise ValueError
        except (ValueError, TypeError):
            bound, mapping = None, {}
        global_dates.append(bound)
        source = {"name": row.get("source_name"), "date": str(bound) if bound else None,
                  "sampled": sampled(row["is_sampled"], row.get("source_limits")), "table_dates": {}}
        if row.get("source_limits"):
            source["inputs"] = json.loads(row["source_limits"])
        sources.append(source)
        for table in tables:
            if table in mapping:
                try:
                    day = date.fromisoformat(mapping[table])
                except (ValueError, TypeError):
                    day = None
                dates[table].append(day)
                source["table_dates"][_sanitize_table_name(table)] = str(day) if day else None
    return (min(global_dates) if None not in global_dates else None,
            {_sanitize_table_name(t): min(days) if days and None not in days else None
             for t, days in dates.items()}, sources)


def _ingest_local_file(
    con: duckdb.DuckDBPyConnection,
    file_path: Path,
    imported: list[str],
    *,
    limits: list | None = None,
    watermark_table: str = "_watermarks",
    encoding: str = "utf-8-sig",
    sep: str | None = None,
    table_sources: dict[str, str] | None = None,
) -> bool:
    """Ingest a local file into DuckDB. Returns True if an input DuckDB snapshot was flagged as sampled."""
    if table_sources is None:
        table_sources = {t: f"previous:{t}" for t in imported}
    inherited_sampled = False
    suffix = file_path.suffix.lower()
    stem = _sanitize_table_name(file_path.stem)

    if suffix in {".csv", ".tsv"}:
        actual_sep = sep if sep is not None else ("\t" if suffix == ".tsv" else ",")
        try:
            raw_df = pd.read_csv(
                file_path,
                sep=actual_sep,
                encoding=encoding,
                dtype=str,
                low_memory=False,
                keep_default_na=False,
                na_values=SAFE_NA_VALUES,
            )
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"CSV '{file_path.name}' could not be decoded with encoding '{encoding}'. "
                "Re-run with explicit --encoding (for example cp1251, gbk, or latin1)."
            ) from exc
        df = _infer_safe_csv_dtypes(raw_df)
        _register_table_source(table_sources, stem, file_path.name)
        _write_df(con, stem, df)
        imported.append(stem)
    elif suffix in {".parquet", ".pq"}:
        _register_table_source(table_sources, stem, file_path.name)
        con.execute(f"CREATE OR REPLACE TABLE {_quote_ident(stem)} AS SELECT * FROM read_parquet(?)", [str(file_path)])
        imported.append(stem)
    elif suffix in {".json", ".jsonl", ".ndjson"}:
        try:
            df = pd.read_json(file_path, lines=suffix in {".jsonl", ".ndjson"}, dtype=False)
        except ValueError:
            df = pd.read_json(file_path, lines=True, dtype=False)
        _register_table_source(table_sources, stem, file_path.name)
        _write_df(con, stem, df)
        imported.append(stem)
    elif suffix == ".xlsx":
        sheets = pd.read_excel(
            file_path,
            sheet_name=None,
            dtype=str,
            keep_default_na=False,
            na_values=SAFE_NA_VALUES,
        )
        for sheet_name, raw_df in sheets.items():
            df = _infer_safe_csv_dtypes(raw_df)
            tname = stem if len(sheets) == 1 else _sanitize_table_name(f"{stem}_{sheet_name}")
            _register_table_source(table_sources, tname, f"{file_path.name}::{sheet_name}")
            _write_df(con, tname, df)
            imported.append(tname)
    elif suffix == ".xls":
        raise ValueError(
            f"Legacy Excel format '{file_path.name}' (.xls) is not supported out of the box (xlrd is not installed). "
            "Convert the file to .xlsx or UTF-8 .csv before ingesting."
        )
    elif suffix in {".sqlite", ".sqlite3", ".db"}:
        scon = sqlite3.connect(f"file:{file_path}?mode=ro", uri=True)
        try:
            tables = [r[0] for r in scon.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()]
            for tbl in tables:
                df = pd.read_sql_query(f"SELECT * FROM {_quote_ident(tbl)}", scon)
                tname = _sanitize_table_name(tbl)
                _register_table_source(table_sources, tname, f"{file_path.name}::{tbl}")
                _write_df(con, tname, df)
                imported.append(tname)
        finally:
            scon.close()
    elif suffix == ".duckdb":
        src = duckdb.connect(str(file_path), read_only=True, config={"enable_external_access": False})
        try:
            all_src_tables = [r[0] for r in src.execute("SHOW TABLES").fetchall()]
            candidates = [t for t in all_src_tables if t.lower() in {"_watermarks", watermark_table.lower()}]
            if len(candidates) > 1 or (not candidates and watermark_table.lower() != "_watermarks"):
                raise ValueError("Missing or ambiguous watermark table")
            tables = [t for t in all_src_tables if t not in candidates]
            if candidates:
                bound, dates, sources = _snapshot_limits(src, tables, candidates[0])
                inherited_sampled = any(r["sampled"] for r in sources)
                if limits is not None:
                    limits.append((file_path.name, bound, dates, sources))
            for tbl in tables:
                df = src.execute(f"SELECT * FROM {_quote_ident(tbl)}").df()
                tname = _sanitize_table_name(tbl)
                _register_table_source(table_sources, tname, f"{file_path.name}::{tbl}")
                _write_df(con, tname, df)
                imported.append(tname)
        finally:
            src.close()
    else:
        raise ValueError(f"Unsupported file format: {file_path.name}")
    return inherited_sampled


def _write_df(con: duckdb.DuckDBPyConnection, table_name: str, df: pd.DataFrame) -> None:
    tmp = f"_stage_{table_name}"
    con.register(tmp, df)
    try:
        con.execute(f"CREATE OR REPLACE TABLE {_quote_ident(table_name)} AS SELECT * FROM {_quote_ident(tmp)}").fetchall()
    finally:
        con.unregister(tmp)


def _quote_qualified_remote(tbl: str, backtick: bool = False) -> str:
    if not QUALIFIED_SQL_IDENT_RE.fullmatch(tbl):
        raise ValueError(f"Unsafe table name: {tbl!r}")
    parts = tbl.split(".")
    if backtick:
        return ".".join(f"`{p}`" for p in parts)
    return ".".join(f'"{p}"' for p in parts)


def _ingest_remote_db(
    con: duckdb.DuckDBPyConnection,
    dsn: str,
    tables: list[str] | None,
    row_limit: int,
    imported: list[str],
    *,
    table_sources: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Ingest remote RO DB tables with limit+1 truncation check. Returns (source_label, truncated_tables)."""
    if table_sources is None:
        table_sources = {t: f"previous:{t}" for t in imported}
    if row_limit < 1:
        raise ValueError(f"row_limit must be >= 1 (got {row_limit})")
    parsed = urlparse(dsn)
    scheme = parsed.scheme.lower()
    truncated_tables: list[str] = []
    fetch_limit = int(row_limit) + 1

    if scheme in {"clickhouse", "clickhouses", "http", "https"}:
        import clickhouse_connect

        secure = scheme in {"clickhouses", "https"}
        port = parsed.port or (8443 if secure else 8123)
        db = parsed.path.lstrip("/") or "default"
        client = clickhouse_connect.get_client(
            host=parsed.hostname,
            port=port,
            username=parsed.username or "default",
            password=parsed.password or "",
            database=db,
            secure=secure,
            settings={"readonly": 1},
        )
        target_tables = tables or [r[0] for r in client.query("SHOW TABLES").result_rows]
        for tbl in target_tables:
            quoted_remote = _quote_qualified_remote(tbl, backtick=True)
            df = client.query_df(f"SELECT * FROM {quoted_remote} LIMIT {fetch_limit}")
            tname = _sanitize_table_name(tbl.replace(".", "_"))
            if len(df) > row_limit:
                df = df.iloc[:row_limit].copy()
                truncated_tables.append(tname)
            _register_table_source(table_sources, tname, f"clickhouse:{db}::{tbl}")
            _write_df(con, tname, df)
            imported.append(tname)
        return f"clickhouse:{db}", truncated_tables

    # PostgreSQL / MySQL / SQLite via SQLAlchemy read-only transaction
    from sqlalchemy import create_engine, inspect, text

    sa_dsn = dsn
    if scheme == "postgres":
        sa_dsn = "postgresql+psycopg://" + dsn.split("://", 1)[1]
    elif scheme == "postgresql":
        sa_dsn = "postgresql+psycopg://" + dsn.split("://", 1)[1]
    elif scheme == "mysql":
        sa_dsn = "mysql+pymysql://" + dsn.split("://", 1)[1]

    engine = create_engine(sa_dsn)
    try:
        insp = inspect(engine)
        target_tables = tables or insp.get_table_names()
        with engine.connect() as conn:
            if scheme.startswith("postgres"):
                conn.execute(text("SET TRANSACTION READ ONLY"))
            elif scheme.startswith("mysql"):
                conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
            for tbl in target_tables:
                quoted_remote = _quote_qualified_remote(tbl, backtick=scheme.startswith("mysql"))
                df = pd.read_sql_query(text(f"SELECT * FROM {quoted_remote} LIMIT :lim"), conn, params={"lim": fetch_limit})
                tname = _sanitize_table_name(tbl.replace(".", "_"))
                if len(df) > row_limit:
                    df = df.iloc[:row_limit].copy()
                    truncated_tables.append(tname)
                _register_table_source(table_sources, tname, f"{scheme}::{tbl}")
                _write_df(con, tname, df)
                imported.append(tname)
    finally:
        engine.dispose()
    return f"{scheme}:{parsed.path.lstrip('/') or 'db'}", truncated_tables


def profile_duckdb(
    con: duckdb.DuckDBPyConnection,
    source_name: str,
    is_sampled: bool = False,
    *,
    limits: list | None = None,
    truncated_tables: list[str] | None = None,
) -> dict:
    tables = sorted(r[0] for r in con.execute("SHOW TABLES").fetchall() if r[0] != "_watermarks")
    effective_sampled = bool(is_sampled or truncated_tables)
    profile: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_name": source_name,
        "is_sampled": effective_sampled,
        "truncated_tables": list(truncated_tables or []),
        "tables": {},
        "detected_traps": [],
        "suggested_max_closed_date": None,
    }
    if truncated_tables:
        profile["detected_traps"].append({
            "code": "SAMPLED_REMOTE_TRUNCATION",
            "detail": (
                f"Remote snapshot hit row_limit and truncated table(s): {sorted(truncated_tables)}. "
                "Snapshot is flagged is_sampled=true; raise --row-limit or filter on DB side before computing full totals."
            ),
        })

    # Track (last_raw_day, closed_day) per observed temporal column to separate active fact tables from static dimensions
    temporal_bounds: list[tuple[date, date]] = []
    today_limit = datetime.now(timezone.utc).date() + timedelta(days=1)

    for tbl in tables:
        t_ident = _quote_ident(tbl)
        row_count = int(con.execute(f"SELECT COUNT(*) FROM {t_ident}").fetchall()[0][0])
        desc = con.execute(f"DESCRIBE {t_ident}").fetchall()
        cols_info = []
        ts_cols: list[str] = []
        tbl_closed_dates: list[date] = []

        for col_name, col_type, *_ in desc:
            c_ident = _quote_ident(col_name)
            stats = con.execute(
                f"SELECT COUNT(*) FILTER (WHERE {c_ident} IS NULL), COUNT(DISTINCT {c_ident}) FROM {t_ident}"
            ).fetchall()[0]
            null_cnt, n_dist = int(stats[0]), int(stats[1])
            null_share = round(null_cnt / row_count, 4) if row_count else 0.0
            cinfo: dict = {
                "name": col_name,
                "type": col_type,
                "null_count": null_cnt,
                "null_share": null_share,
                "n_distinct": n_dist,
            }

            col_low = col_name.lower()
            is_key_like = (
                col_low in {"id", "status", "date", "created_at", "ts"}
                or col_low.endswith("_id")
                or (col_name.endswith("ID") and len(col_name) > 2)
                or (col_name.endswith("Id") and len(col_name) > 2)
            )
            if null_cnt > 0 and is_key_like:
                profile["detected_traps"].append({
                    "code": "NULL_IN_KEY_COLUMN",
                    "table": tbl,
                    "column": col_name,
                    "detail": f"{tbl}.{col_name} has {null_cnt} NULLs ({null_share:.1%})",
                })

            if col_name != col_name.strip():
                profile["detected_traps"].append({
                    "code": "DIRTY_COLUMN_NAME",
                    "table": tbl,
                    "column": col_name,
                    "detail": f"{tbl}.{col_name!r} has leading/trailing whitespace — quote exact name or trim in SQL",
                })

            col_upper = col_type.upper()
            is_complex = any(tok in col_upper for tok in ("[]", "LIST", "STRUCT", "MAP", "UNION"))
            if is_complex:
                cinfo["is_nested"] = True
                if col_upper.endswith("[]") and row_count > 0:
                    empty_cnt = int(
                        con.execute(
                            f"SELECT COUNT(*) FILTER (WHERE len({c_ident}) = 0) FROM {t_ident}"
                        ).fetchall()[0][0]
                    )
                    cinfo["empty_list_count"] = empty_cnt

            # Numeric bounds & negative-value check (skip PII columns like numeric phone numbers)
            is_pii_col = any(tok in col_low for tok in PII_COL_TOKENS)
            if is_pii_col:
                cinfo["pii_redacted"] = True
            is_numeric = (not is_complex) and any(
                k in col_upper for k in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "REAL")
            )
            if is_numeric and row_count > 0 and not is_key_like and not is_pii_col:
                num_stats = con.execute(
                    f"SELECT MIN({c_ident}), MAX({c_ident}), "
                    f"COUNT(*) FILTER (WHERE {c_ident} < 0), "
                    f"COUNT(*) FILTER (WHERE {c_ident} > 0) "
                    f"FROM {t_ident}"
                ).fetchall()[0]
                if num_stats[0] is not None:
                    cinfo["min"] = float(num_stats[0])
                    cinfo["max"] = float(num_stats[1])
                    neg_cnt, pos_cnt = int(num_stats[2]), int(num_stats[3])
                    if neg_cnt > 0 and pos_cnt > 0:
                        cinfo["negative_count"] = neg_cnt
                        profile["detected_traps"].append({
                            "code": "NEGATIVE_VALUES",
                            "table": tbl,
                            "column": col_name,
                            "detail": (
                                f"{tbl}.{col_name} has {neg_cnt} negative values "
                                f"(min={cinfo['min']}, max={cinfo['max']}) — verify returns/adjustments before summing"
                            ),
                        })

            # Duplicate ID check on primary-looking column
            if row_count > 0 and (col_name == "id" or col_name == f"{tbl.rstrip('s')}_id") and n_dist < row_count:
                profile["detected_traps"].append({
                    "code": "DUPLICATE_PRIMARY_KEY",
                    "table": tbl,
                    "column": col_name,
                    "detail": f"{tbl}.{col_name} has {row_count} rows but only {n_dist} distinct values",
                })

            # Enum candidates & dirty string checks (whitespace / numeric strings with sentinels)
            if (not is_complex) and ("CHAR" in col_upper or "TEXT" in col_upper or "STRING" in col_upper):
                if 1 <= n_dist <= 20:
                    vals = [
                        r[0]
                        for r in con.execute(
                            f"SELECT DISTINCT {c_ident} FROM {t_ident} WHERE {c_ident} IS NOT NULL ORDER BY 1"
                        ).fetchall()
                    ]
                    safe_vals, is_pii = _sanitize_enum_values(col_name, vals, tbl, profile["detected_traps"])
                    if is_pii:
                        cinfo["pii_redacted"] = True
                    elif safe_vals is not None:
                        cinfo["enum_values"] = safe_vals

                non_null_cnt = row_count - null_cnt
                if non_null_cnt > 0:
                    cleaned_num = f"REGEXP_REPLACE(TRIM({c_ident}), '[$€£%,]', '', 'g')"
                    ws_cnt, num_ok_cnt, bad_num_cnt, fmt_num_cnt = con.execute(
                        f"SELECT "
                        f"COUNT(*) FILTER (WHERE {c_ident} != TRIM({c_ident})), "
                        f"COUNT(*) FILTER (WHERE TRY_CAST({cleaned_num} AS DOUBLE) IS NOT NULL), "
                        f"COUNT(*) FILTER (WHERE {c_ident} IS NOT NULL AND TRY_CAST({cleaned_num} AS DOUBLE) IS NULL), "
                        f"COUNT(*) FILTER (WHERE TRY_CAST({cleaned_num} AS DOUBLE) IS NOT NULL AND TRY_CAST(TRIM({c_ident}) AS DOUBLE) IS NULL) "
                        f"FROM {t_ident}"
                    ).fetchall()[0]
                    ws_cnt, num_ok_cnt, bad_num_cnt, fmt_num_cnt = (
                        int(ws_cnt), int(num_ok_cnt), int(bad_num_cnt), int(fmt_num_cnt)
                    )
                    if ws_cnt > 0:
                        cinfo["whitespace_dirty_count"] = ws_cnt
                        profile["detected_traps"].append({
                            "code": "DIRTY_STRING_WHITESPACE",
                            "table": tbl,
                            "column": col_name,
                            "detail": (
                                f"{tbl}.{col_name} has {ws_cnt} values with leading/trailing whitespace "
                                "— use TRIM() before JOIN or GROUP BY"
                            ),
                        })
                    if bad_num_cnt > 0 and (num_ok_cnt / non_null_cnt) >= 0.70 and not is_pii_col:
                        sample_bad = [
                            r[0]
                            for r in con.execute(
                                f"SELECT DISTINCT {c_ident} FROM {t_ident} "
                                f"WHERE {c_ident} IS NOT NULL AND TRY_CAST({cleaned_num} AS DOUBLE) IS NULL "
                                "LIMIT 3"
                            ).fetchall()
                        ]
                        redacted_bad: list[str] = []
                        for v in sample_bad:
                            sv = str(v).strip()
                            if INJECTION_RE.search(sv):
                                redacted_bad.append("[SANITIZED: instruction-like text]")
                            elif EMAIL_RE.fullmatch(sv) or (not ISO_DATE_OR_TS_RE.fullmatch(sv) and PHONE_RE.fullmatch(sv)):
                                redacted_bad.append("[REDACTED: pii]")
                            else:
                                redacted_bad.append(v)
                        cinfo["non_numeric_sentinel_count"] = bad_num_cnt
                        cinfo["non_numeric_sentinel_examples"] = redacted_bad
                        profile["detected_traps"].append({
                            "code": "NUMERIC_STRING_WITH_SENTINELS",
                            "table": tbl,
                            "column": col_name,
                            "detail": (
                                f"{tbl}.{col_name} is stored as {col_type} despite {num_ok_cnt}/{non_null_cnt} numeric values "
                                f"because of {bad_num_cnt} non-numeric sentinels (e.g. {redacted_bad}) "
                                "— inspect locale/units (decimal comma vs thousands comma, % scaling) before cleaning and TRY_CAST AS DOUBLE"
                            ),
                        })
                    elif fmt_num_cnt > 0 and (num_ok_cnt / non_null_cnt) >= 0.70 and not is_pii_col:
                        cinfo["formatted_numeric_count"] = fmt_num_cnt
                        profile["detected_traps"].append({
                            "code": "FORMATTED_NUMERIC_STRING",
                            "table": tbl,
                            "column": col_name,
                            "detail": (
                                f"{tbl}.{col_name} has {fmt_num_cnt}/{non_null_cnt} formatted numeric strings (currency/commas/percent) "
                                "— verify decimal vs thousands separator (e.g. '12,50' vs '1,250') and % unit scaling before stripping symbols and TRY_CAST AS DOUBLE"
                            ),
                        })

            # Date/Timestamp analysis (skip bio/demographic dates like birthdate/dob from freshness watermarks)
            is_bio_date = any(tok in col_low for tok in ("birth", "dob"))
            is_future_name = any(tok in col_low for tok in FUTURE_HORIZON_TOKENS)
            is_temporal = (not is_complex) and (not is_bio_date) and any(k in col_upper for k in ("DATE", "TIMESTAMP"))
            is_temporal_name = (
                col_low in {"dt", "day", "created", "updated"}
                or any(k in col_low for k in ("_at", "date", "timestamp", "ts", "_time"))
            )
            if (not is_complex) and (not is_bio_date) and not is_temporal and is_temporal_name:
                # Check if string column parses as timestamps
                sample_ok = con.execute(
                    f"SELECT COUNT(*) FROM {t_ident} WHERE TRY_CAST({c_ident} AS TIMESTAMP) IS NOT NULL"
                ).fetchall()[0][0]
                if row_count > 0 and sample_ok / row_count > 0.8:
                    is_temporal = True

            if is_temporal and row_count > 0:
                ts_cols.append(col_name)
                rng = con.execute(
                    f"SELECT CAST(MIN(TRY_CAST({c_ident} AS TIMESTAMP)) AS VARCHAR), "
                    f"CAST(MAX(TRY_CAST({c_ident} AS TIMESTAMP)) AS VARCHAR) FROM {t_ident}"
                ).fetchall()[0]
                cinfo["min"] = rng[0]
                cinfo["max"] = rng[1]

                # Incomplete last day detection (volume drop OR early intraday timestamp cutoff)
                daily = con.execute(
                    f"SELECT CAST(TRY_CAST({c_ident} AS TIMESTAMP) AS DATE) AS d, COUNT(*) AS cnt, "
                    f"MAX(EXTRACT(HOUR FROM TRY_CAST({c_ident} AS TIMESTAMP)) + EXTRACT(MINUTE FROM TRY_CAST({c_ident} AS TIMESTAMP)) / 60.0) AS max_hr "
                    f"FROM {t_ident} WHERE TRY_CAST({c_ident} AS TIMESTAMP) IS NOT NULL "
                    f"GROUP BY 1 ORDER BY 1"
                ).fetchall()
                if daily:
                    total_valid_rows = sum(r[1] for r in daily)
                    future_rows = sum(r[1] for r in daily if r[0] > today_limit)
                    is_future_horizon = is_future_name or (total_valid_rows > 0 and (future_rows / total_valid_rows) >= 0.05)
                    if is_future_horizon:
                        cinfo["is_future_horizon"] = True
                    else:
                        if future_rows > 0:
                            profile["detected_traps"].append({
                                "code": "FUTURE_DATE_OUTLIERS",
                                "table": tbl,
                                "column": col_name,
                                "detail": (
                                    f"{tbl}.{col_name} has {future_rows}/{total_valid_rows} future-dated outlier row(s) "
                                    f"(max={daily[-1][0]} > {today_limit}) — excluded from watermark heuristic, inspect source data"
                                ),
                            })
                        observed_daily = [r for r in daily if r[0] <= today_limit]
                        if observed_daily:
                            last_day = observed_daily[-1][0]
                            if len(observed_daily) >= 4:
                                recent_window = observed_daily[-15:-1]
                                prev_counts = sorted(r[1] for r in recent_window)
                                median_prev = prev_counts[len(prev_counts) // 2]
                                prev_hrs = sorted(float(r[2]) for r in recent_window if r[2] is not None)
                                median_hr = prev_hrs[len(prev_hrs) // 2] if prev_hrs else 0.0
                                last_cnt, last_hr = observed_daily[-1][1], float(observed_daily[-1][2] or 0.0)
                                low_volume = median_prev >= 5 and last_cnt < 0.30 * median_prev
                                early_cutoff = median_hr >= 15.0 and last_hr < median_hr - 3.5 and last_cnt < 0.85 * median_prev
                                if low_volume or early_cutoff:
                                    reason_txt = (
                                        f"only {last_cnt} rows vs median {median_prev}"
                                        if low_volume
                                        else f"stops at {last_hr:.1f}h vs median day end {median_hr:.1f}h ({last_cnt} rows vs median {median_prev})"
                                    )
                                    profile["detected_traps"].append({
                                        "code": "INCOMPLETE_LAST_DAY",
                                        "table": tbl,
                                        "column": col_name,
                                        "detail": f"{tbl}.{col_name}: last day {last_day} {reason_txt} -> likely partial day",
                                    })
                                    closed_day = observed_daily[-2][0]
                                else:
                                    closed_day = last_day
                                temporal_bounds.append((last_day, closed_day))
                                tbl_closed_dates.append(closed_day)
                            else:
                                temporal_bounds.append((last_day, last_day))
                                tbl_closed_dates.append(last_day)

            cols_info.append(cinfo)

        # Exact duplicate payload detection (for event/log tables with surrogate ID and timestamp)
        surrogate_ids = {"event_id", "row_id", "id"}
        has_surrogate_id = any(c["name"] in surrogate_ids for c in cols_info)
        non_id_cols = [c["name"] for c in cols_info if c["name"] not in surrogate_ids]
        if has_surrogate_id and ts_cols and row_count > 10 and non_id_cols and len(non_id_cols) <= 12:
            cols_sql = ", ".join(_quote_ident(c) for c in non_id_cols)
            distinct_payloads = int(con.execute(f"SELECT COUNT(*) FROM (SELECT DISTINCT {cols_sql} FROM {t_ident})").fetchall()[0][0])
            if distinct_payloads < row_count:
                dup_cnt = row_count - distinct_payloads
                dup_share = dup_cnt / row_count
                if dup_share >= 0.005:
                    profile["detected_traps"].append({
                        "code": "DUPLICATE_PAYLOAD_ROWS",
                        "table": tbl,
                        "detail": f"{tbl} has {dup_cnt} duplicate payload rows ({dup_share:.1%}) ignoring surrogate id (possible tracker retries)",
                    })

        # Detect suspicious fixed timezone shift between pairs of timestamp columns (e.g. paid_at - created_at ~ +3h)
        if len(ts_cols) >= 2:
            for i in range(len(ts_cols)):
                for j in range(i + 1, len(ts_cols)):
                    c1, c2 = ts_cols[i], ts_cols[j]
                    q1, q2 = _quote_ident(c1), _quote_ident(c2)
                    diff_rows = con.execute(
                        f"SELECT MEDIAN(EPOCH(TRY_CAST({q2} AS TIMESTAMP)) - EPOCH(TRY_CAST({q1} AS TIMESTAMP))) / 3600.0 "
                        f"FROM {t_ident} WHERE TRY_CAST({q1} AS TIMESTAMP) IS NOT NULL AND TRY_CAST({q2} AS TIMESTAMP) IS NOT NULL"
                    ).fetchall()
                    diff_row = diff_rows[0] if diff_rows else None
                    if diff_row and diff_row[0] is not None:
                        med_hours = float(diff_row[0])
                        if abs(med_hours) >= 2.0 and abs(med_hours) <= 12.5:
                            profile["detected_traps"].append({
                                "code": "SUSPECTED_TIMEZONE_SHIFT",
                                "table": tbl,
                                "columns": [c1, c2],
                                "detail": f"{tbl}: median({c2} - {c1}) = {med_hours:+.2f} hours — verify timezones before filtering",
                            })

        tbl_entry: dict = {
            "row_count": row_count,
            "column_count": len(cols_info),
            "suggested_max_closed_date": str(min(tbl_closed_dates)) if tbl_closed_dates else None,
        }
        if len(cols_info) > 40:
            trap_cols = {
                t["column"]
                for t in profile["detected_traps"]
                if t.get("table") == tbl and isinstance(t.get("column"), str)
            }
            kept_idx = set(range(10)) | set(range(len(cols_info) - 10, len(cols_info))) | {
                i for i, c in enumerate(cols_info) if c["name"] in trap_cols
            }
            type_counts: dict[str, int] = {}
            for c in cols_info:
                type_counts[c["type"]] = type_counts.get(c["type"], 0) + 1
            kept_cols = [cols_info[i] for i in sorted(kept_idx)]
            tbl_entry["columns_truncated"] = True
            tbl_entry["omitted_column_count"] = len(cols_info) - len(kept_cols)
            tbl_entry["column_types_summary"] = dict(sorted(type_counts.items()))
            tbl_entry["columns"] = kept_cols
        else:
            tbl_entry["columns"] = cols_info
        profile["tables"][tbl] = tbl_entry

    if temporal_bounds:
        latest_raw = max(raw_d for raw_d, _ in temporal_bounds)
        active_closed = [closed_d for raw_d, closed_d in temporal_bounds if (latest_raw - raw_d).days <= 7]
        max_closed: date | None = min(active_closed) if active_closed else max(closed_d for _, closed_d in temporal_bounds)
    else:
        max_closed = None
    profile["event_estimate"] = str(max_closed) if max_closed else None
    profile["snapshot_limits"] = []
    for filename, bound, dates, sources in limits or []:
        profile["snapshot_limits"].append({"file":filename,"date":str(bound) if bound else None,"sources":sources})
        max_closed = min(max_closed,bound) if max_closed and bound else None
        for name, day in dates.items():
            table = profile["tables"][name]
            estimate = table["suggested_max_closed_date"]
            table["event_estimate"] = estimate
            table["snapshot_limit"] = str(day) if day else None
            table["suggested_max_closed_date"] = min(str(day),estimate) if day and estimate else table["snapshot_limit"]
    profile["suggested_max_closed_date"] = str(max_closed) if max_closed is not None else None

    wm_df = pd.DataFrame([{
        "source_name": source_name,
        "max_closed_date": max_closed,
        "table_dates": json.dumps({
            name: table["suggested_max_closed_date"] for name, table in profile["tables"].items()
        }),
        "source_limits": json.dumps(profile["snapshot_limits"]),
        "loaded_at_utc": datetime.now(timezone.utc),
        "is_sampled": effective_sampled,
    }])
    _write_df(con, "_watermarks", wm_df)
    return profile


def _validate_no_io_collision(
    file_list: list[Path],
    out_db: Path,
    out_profile: Path,
    input_dir: Path | None = None,
) -> None:
    out_db_res = out_db.resolve()
    out_prof_res = out_profile.resolve()
    wal = out_db.with_name(out_db.name + ".wal").resolve()
    if wal in {out_prof_res, *(path.resolve() for path in file_list)}:
        raise ValueError("Output DuckDB WAL collides with input or profile")
    if out_db_res == out_prof_res:
        raise ValueError(f"--out-db and --out-profile resolve to the same path: {out_db_res}")
    if input_dir is not None:
        in_dir_res = input_dir.resolve()
        for label, target in (("--out-db", out_db_res), ("--out-profile", out_prof_res)):
            if target.parent == in_dir_res:
                raise ValueError(
                    f"{label} ('{target}') is placed inside --input-dir ('{in_dir_res}'). "
                    "Place --out-db and --out-profile outside --input-dir so reruns cannot re-ingest outputs."
                )
    for fpath in file_list:
        f_res = fpath.resolve()
        if f_res == out_db_res or f_res == out_prof_res:
            raise ValueError(
                f"Output path collides with input file '{fpath}'. "
                "Place --out-db and --out-profile outside --input-dir and distinct from --files."
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest files or read-only DB into DuckDB snapshot and build profile.json.")
    parser.add_argument("--out-db", required=True, type=Path, help="Output DuckDB snapshot path")
    parser.add_argument("--out-profile", required=True, type=Path, help="Output profile JSON path")
    parser.add_argument("--watermark-table", default="_watermarks", help="Input DuckDB watermark table; output uses _watermarks")
    parser.add_argument("--source-name", default="primary", help="Watermark source_name")
    parser.add_argument("--files", nargs="*", type=Path, default=[], help="Local files to ingest (CSV/TSV/Excel/JSON/Parquet/SQLite/DuckDB)")
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory of local files to ingest")
    parser.add_argument("--env-file", type=Path, default=None, help="Local .env file with ANALYTICS_DB_URL for remote RO DB")
    parser.add_argument("--tables", nargs="*", default=None, help="Optional subset of remote tables to snapshot")
    parser.add_argument("--row-limit", type=int, default=200000, help="Max rows per remote table snapshot (safety guard)")
    parser.add_argument("--encoding", default="utf-8-sig", help="Text encoding for CSV/TSV files (e.g. utf-8-sig, cp1251, gbk)")
    parser.add_argument("--sep", default=None, help="Explicit field delimiter for CSV/TSV files (default ',' for CSV, '\\t' for TSV)")
    parser.add_argument("--sampled", action="store_true", help="Flag snapshot as sampled in _watermarks")
    args = parser.parse_args()

    file_list = list(args.files)
    if args.input_dir and args.input_dir.is_dir():
        for p in sorted(args.input_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".csv", ".tsv", ".xlsx", ".xls", ".json", ".jsonl", ".ndjson", ".parquet", ".pq", ".sqlite", ".sqlite3", ".db", ".duckdb"}:
                file_list.append(p)

    dsn = None
    if args.env_file:
        env_vals = _load_env_file(args.env_file)
        dsn = env_vals.get("ANALYTICS_DB_URL") or os.environ.get("ANALYTICS_DB_URL")
    elif os.environ.get("ANALYTICS_DB_URL") and not file_list:
        dsn = os.environ.get("ANALYTICS_DB_URL")

    if not file_list and not dsn:
        print(json.dumps({"status": "ERROR", "reason": "Provide --files/--input-dir or --env-file with ANALYTICS_DB_URL."}, ensure_ascii=False))
        return 2

    try:
        _validate_no_io_collision(file_list, args.out_db, args.out_profile, input_dir=args.input_dir)
    except ValueError as exc:
        print(json.dumps({"status": "ERROR", "code": "IO_PATH_COLLISION", "reason": str(exc)}, ensure_ascii=False))
        return 2

    args.out_db.parent.mkdir(parents=True, exist_ok=True)
    args.out_profile.parent.mkdir(parents=True, exist_ok=True)
    suffix = secrets.token_hex(12)
    tmp_db = args.out_db.with_name(f".{args.out_db.name}.tmp.{suffix}")
    tmp_profile = args.out_profile.with_name(f".{args.out_profile.name}.tmp.{suffix}")

    imported: list[str] = []
    table_sources: dict[str, str] = {}
    source_label = args.source_name
    inherited_sampled = False
    truncated_tables: list[str] = []
    con = duckdb.connect(str(tmp_db))
    try:
        limits = []
        for fpath in file_list:
            if _ingest_local_file(
                con,
                fpath,
                imported,
                limits=limits,
                watermark_table=args.watermark_table,
                encoding=args.encoding,
                sep=args.sep,
                table_sources=table_sources,
            ):
                inherited_sampled = True
        if dsn:
            source_label, truncated_tables = _ingest_remote_db(
                con,
                dsn,
                args.tables,
                args.row_limit,
                imported,
                table_sources=table_sources,
            )
        profile = profile_duckdb(
            con,
            source_name=source_label,
            limits=limits,
            is_sampled=bool(args.sampled or inherited_sampled),
            truncated_tables=truncated_tables,
        )
    except Exception as exc:
        con.close()
        for leftover in (tmp_db, tmp_db.with_name(tmp_db.name + ".wal"), tmp_profile):
            if leftover.exists():
                leftover.unlink()
        print(json.dumps({"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 2
    else:
        con.close()

    try:
        tmp_profile.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
        # Retain the previous inode until the companion profile is published.
        backup = tmp_db.with_name(tmp_db.name + ".previous")
        had_db = args.out_db.exists()
        if had_db:
            os.link(args.out_db, backup)
        try:
            os.replace(tmp_db, args.out_db)
        except OSError:
            backup.unlink(missing_ok=True)
            raise
        try:
            os.replace(tmp_profile, args.out_profile)
        except OSError:
            if had_db:
                os.replace(backup, args.out_db)
            else:
                args.out_db.unlink()
            raise
        backup.unlink(missing_ok=True)
        stale_wal = args.out_db.with_name(args.out_db.name + ".wal")
        if stale_wal.exists():
            stale_wal.unlink()
    except Exception as exc:
        for leftover in (tmp_db, tmp_db.with_name(tmp_db.name + ".wal"), tmp_profile):
            if leftover.exists():
                leftover.unlink()
        print(json.dumps({"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        return 2

    summary = {
        "status": "OK",
        "snapshot_db": str(args.out_db),
        "profile_json": str(args.out_profile),
        "tables_imported": imported,
        "is_sampled": profile["is_sampled"],
        "truncated_tables": profile["truncated_tables"],
        "suggested_max_closed_date": profile["suggested_max_closed_date"],
        "detected_traps_count": len(profile["detected_traps"]),
        "detected_traps": profile["detected_traps"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
