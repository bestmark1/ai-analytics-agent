"""Sampling evidence shared by snapshot import and direct readers."""

import json


def sampled(flag, history=None):
    if not isinstance(flag, bool):
        raise ValueError("Require a boolean is_sampled in every watermark row")
    pending = [json.loads(history)] if history is not None else []
    while pending:
        inputs = pending.pop()
        if not isinstance(inputs, list):
            raise ValueError("Invalid source_limits")
        for item in inputs:
            sources = item.get("sources") if isinstance(item, dict) else None
            if not isinstance(sources, list) or not sources:
                raise ValueError("Missing source_limits.sources")
            for source in sources:
                if not isinstance(source, dict) or not isinstance(
                    source.get("sampled"), bool
                ):
                    raise ValueError("Missing source sampling flag")
                flag = flag or source["sampled"]
                if "inputs" in source:
                    pending.append(source["inputs"])
    return flag


def read_flags(con, table, source=None):
    columns = {c[0].lower() for c in con.execute(f"DESCRIBE {table}").fetchall()}
    if "is_sampled" not in columns:
        raise ValueError("Missing is_sampled")
    history = "source_limits" if "source_limits" in columns else "NULL"
    query = f"SELECT is_sampled,{history} FROM {table}"
    if source:
        query += " WHERE source_name=?"
    rows = con.execute(query, [source] if source else []).fetchall()
    if not rows:
        raise ValueError("Missing watermarks")
    return any(sampled(*row) for row in rows)
