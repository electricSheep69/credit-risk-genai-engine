import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import sqlglot
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError
from sqlglot import exp
from sqlglot.errors import ParseError

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-helium",
    "gemini-3.8-flash",
]

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "portfolio.db"
AUDIT_LOG_PATH = BASE_DIR / "logs" / "genai_audit.jsonl"

ALLOWED_TABLES = frozenset({"loans_cleaned"})
DEFAULT_LIMIT = 100
MAX_LIMIT = 500

FORBIDDEN_FUNCTIONS = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_ndjson_auto",
        "read_blob",
        "read_text",
        "parquet_scan",
        "csv_scan",
        "json_scan",
        "sqlite_scan",
        "postgres_scan",
        "mysql_scan",
        "iceberg_scan",
        "delta_scan",
        "sniff_csv",
        "glob",
        "httpfs",
        "duckdb_extensions",
        "duckdb_settings",
        "duckdb_secrets",
        "duckdb_tables",
        "duckdb_views",
        "duckdb_databases",
        "pragma_version",
        "current_setting",
        "getenv",
        "system",
        "load_extension",
        "install_extension",
        "st_read",
        "query",
        "query_table",
    }
)

# Defense-in-depth secondary check for DuckDB commands that might fail to parse cleanly
FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|INSTALL|LOAD|CHECKPOINT|VACUUM|SET)\b",
    re.IGNORECASE,
)

# Match currency ($1,234.56, $12.3M, $450K) and percentage (21.87%, 4.5%) tokens
NUMERIC_TOKEN_RE = re.compile(
    r"(?P<currency>\$[\d,]+(?:\.\d+)?(?:[KMBkmb]\b)?)|(?P<pct>\d+(?:\.\d+)?%)"
)


def _call_gemini_with_fallback(
    client: genai.Client,
    contents: str,
    config: types.GenerateContentConfig,
    model: str = DEFAULT_MODEL,
    retries: int = 2,
) -> tuple[str, str]:
    """Retry transient 503/429 spikes and fall back to available models automatically.

    Returns ``(response_text, model_used)``.
    """
    candidates = list(dict.fromkeys([model, *FALLBACK_MODELS]))
    errors: list[str] = []
    for model_name in candidates:
        for attempt in range(retries + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                return (response.text or "").strip(), model_name
            except APIError as e:
                if e.code in (429, 503) and attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                errors.append(f"{model_name}: {e}")
                if e.code in (429, 503, 404):
                    break  # move to next fallback model
                raise
    raise RuntimeError("All Gemini models unavailable:\n" + "\n".join(errors))


def get_schema_context(db_path: Path = DB_PATH, table_name: str = "loans_cleaned") -> str:
    """Read column names and data types from DuckDB to ground Text-to-SQL."""
    if table_name not in ALLOWED_TABLES:
        raise ValueError(f"Table '{table_name}' is not in the allowlist.")
    with duckdb.connect(str(db_path), read_only=True) as con:
        schema_df = con.execute(f"DESCRIBE {table_name};").df()
    cols = [
        f"- {row['column_name']} ({row['column_type']})"
        for _, row in schema_df.iterrows()
    ]
    return f"Table: {table_name}\nColumns:\n" + "\n".join(cols)


def _func_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return node.sql_name().lower()


def _enforce_limit(
    statement: exp.Expression,
    default_limit: int = DEFAULT_LIMIT,
    max_limit: int = MAX_LIMIT,
) -> exp.Expression:
    """Ensure top-level SELECT/UNION has a bounded LIMIT clause."""
    existing_limit = statement.args.get("limit")
    if existing_limit is None:
        return statement.limit(default_limit)

    limit_expr = existing_limit.expression
    if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
        value = int(limit_expr.this)
        if value > max_limit:
            existing_limit.set("expression", exp.Literal.number(max_limit))
        elif value <= 0:
            raise ValueError("LIMIT must be a positive integer.")
    return statement


def sanitize_and_validate_sql(
    raw_sql: str,
    allowed_tables: frozenset[str] = ALLOWED_TABLES,
    default_limit: int = DEFAULT_LIMIT,
    max_limit: int = MAX_LIMIT,
) -> str:
    """Parse SQL with sqlglot and enforce strict AST-level safety guardrails."""
    sql = re.sub(
        r"^```(?:sql)?\s*|\s*```$", "", raw_sql.strip(), flags=re.IGNORECASE
    ).strip()

    if sql.upper().startswith("REFUSE:"):
        raise ValueError(sql)

    sql = sql.rstrip(";").strip()
    if not sql:
        raise ValueError("Empty SQL query.")
    if ";" in sql:
        raise ValueError("Multiple SQL statements are not allowed.")

    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except ParseError as exc:
        raise ValueError(f"SQL failed AST parsing: {exc}") from exc

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise ValueError("Exactly one SQL statement is permitted.")

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        raise ValueError("Only read-only SELECT / WITH queries are permitted.")

    if stmt.find(exp.Into) is not None:
        raise ValueError("SELECT INTO is not allowed.")

    # Secondary defense-in-depth keyword check on raw SQL outside string literals
    no_literals = re.sub(r"'(?:''|[^'])*'", "", sql)
    if FORBIDDEN_SQL_PATTERN.search(no_literals):
        raise ValueError("Query contains a forbidden SQL keyword.")

    # Check functions for file readers, network/system scanners, or duckdb internals
    for func in stmt.find_all(exp.Func):
        if isinstance(func, (exp.ReadCSV, exp.ReadParquet)):
            raise ValueError("File-reading functions are not allowed.")
        fname = _func_name(func)
        if (
            fname in FORBIDDEN_FUNCTIONS
            or fname.startswith(("read_", "duckdb_"))
            or fname.endswith("_scan")
        ):
            raise ValueError(f"Disallowed SQL function: {fname}")

    # Collect CTE names so references to CTEs are allowed
    cte_names = {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }

    # Allowlist tables and reject schema/catalog-qualified references or table functions
    found_allowed = False
    for table in stmt.find_all(exp.Table):
        if table.catalog or table.db:
            raise ValueError(
                f"Qualified table reference '{table.sql(dialect='duckdb')}' is not allowed."
            )
        if not isinstance(table.this, exp.Identifier):
            raise ValueError("Dynamic table expressions/functions are not allowed.")
        tname = table.name.lower()
        if tname in allowed_tables:
            found_allowed = True
        elif tname not in cte_names:
            raise ValueError(
                f"Table '{table.name}' is not allowlisted. Allowed: {sorted(allowed_tables)}."
            )

    if not found_allowed:
        raise ValueError(
            f"Query must read from an allowlisted table: {sorted(allowed_tables)}."
        )

    # Disallow explicit CROSS JOINs and implicit comma joins without ON/USING
    for join in stmt.find_all(exp.Join):
        kind = (join.args.get("kind") or "").upper()
        if kind == "CROSS":
            raise ValueError("CROSS JOINs are not allowed.")
        has_condition = (
            join.args.get("on") is not None or join.args.get("using") is not None
        )
        if not has_condition and kind not in ("NATURAL",):
            raise ValueError("Unbounded implicit joins without ON/USING are not allowed.")

    bounded = _enforce_limit(stmt, default_limit=default_limit, max_limit=max_limit)
    return bounded.sql(dialect="duckdb")


def _parse_token_value(token: str) -> tuple[str, float]:
    """Parse a currency or percentage string into ``(kind, numeric_value)``."""
    clean = token.strip()
    if clean.endswith("%"):
        return "pct", float(clean[:-1])
    clean = clean.lstrip("$").replace(",", "").strip()
    multiplier = 1.0
    if clean and clean[-1].upper() in ("K", "M", "B"):
        suffix = clean[-1].upper()
        clean = clean[:-1].strip()
        multiplier = {"K": 1e3, "M": 1e6, "B": 1e9}[suffix]
    return "currency", float(clean) * multiplier


def _matches_any(val: float, kind: str, candidates: list[float]) -> bool:
    for cand in candidates:
        if kind == "pct":
            if abs(val - cand) <= 0.15 or abs(val - cand * 100.0) <= 0.15:
                return True
        else:
            tol = max(1.0, abs(cand) * 0.015)
            if abs(val - cand) <= tol:
                return True
    return False


def check_numeric_grounding(
    summary: str,
    result_df: pd.DataFrame,
    question: str = "",
    sql: str = "",
) -> dict[str, Any]:
    """Verify currency and percentage figures cited in the memo exist in SQL results.

    Also allows numeric thresholds explicitly supplied in the user question or SQL.
    """
    candidates: list[float] = []
    if not result_df.empty:
        for col in result_df.columns:
            series = pd.to_numeric(result_df[col], errors="coerce").dropna()
            candidates.extend(float(v) for v in series.tolist())

    # Allow threshold numbers explicitly mentioned in the question or executed SQL
    for text in (question, sql):
        for match in re.findall(r"\b\d+(?:\.\d+)?\b", text or ""):
            try:
                candidates.append(float(match))
            except ValueError:
                pass

    checked: list[str] = []
    ungrounded: list[str] = []
    for match in NUMERIC_TOKEN_RE.finditer(summary or ""):
        token = match.group(0)
        checked.append(token)
        kind, val = _parse_token_value(token)
        if not _matches_any(val, kind, candidates):
            ungrounded.append(token)

    return {
        "grounded": len(ungrounded) == 0,
        "checked_tokens": checked,
        "ungrounded_tokens": ungrounded,
    }


def log_audit_event(
    user_prompt: str,
    validated_sql: str | None,
    status: str,
    model_used: str | None,
    row_count: int | None = None,
    grounding: dict[str, Any] | None = None,
    error: str | None = None,
    log_path: Path = AUDIT_LOG_PATH,
) -> dict[str, Any]:
    """Append a structured governance audit record to local JSONL log."""
    grounding_ok = grounding["grounded"] if grounding is not None else None
    ungrounded_tokens = grounding["ungrounded_tokens"] if grounding is not None else []
    human_review_flag = (status != "ok") or (grounding_ok is False)

    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "user_prompt": user_prompt,
        "validated_sql": validated_sql,
        "status": status,
        "model_used": model_used,
        "row_count": row_count,
        "grounding_ok": grounding_ok,
        "ungrounded_tokens": ungrounded_tokens,
        "human_review_flag": human_review_flag,
        "error": error,
    }
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        # Cloud deployments with read-only filesystems should still return results
        pass
    return record


def generate_sql(
    question: str,
    client: genai.Client,
    schema_context: str,
    model: str = DEFAULT_MODEL,
) -> tuple[str, str]:
    """Translate a plain-English portfolio question into validated DuckDB SQL.

    Returns ``(validated_sql, model_used)``.
    """
    system_instruction = (
        "You are a senior credit risk SQL analyst using DuckDB. "
        "Return ONLY a single valid, read-only DuckDB SQL query (SELECT or WITH) targeting "
        "ONLY the table `loans_cleaned`, with no explanation or markdown. "
        "If the question is unrelated to the credit portfolio, too ambiguous to answer safely, "
        "or asks to modify/drop data or read external files, respond strictly with: "
        "REFUSE: <brief reason>. "
        "Note: loan_status = 1 means default, 0 means non-default. "
        "Round percentages and monetary averages to 2 decimal places, and limit unaggregated outputs to 20 rows."
    )
    prompt = f"{schema_context}\n\nQuestion: {question}\n\nSQL:"

    raw_response, model_used = _call_gemini_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
        ),
        model=model,
    )
    return sanitize_and_validate_sql(raw_response), model_used


def summarize_results(
    question: str,
    sql: str,
    result_df: pd.DataFrame,
    client: genai.Client,
    model: str = DEFAULT_MODEL,
) -> tuple[str, str]:
    """Generate a concise 3-bullet executive risk memo from query results."""
    preview_md = (
        result_df.head(15).to_markdown(index=False)
        if not result_df.empty
        else "No rows returned."
    )

    prompt = (
        f"Business Question: {question}\n\n"
        f"Executed SQL:\n{sql}\n\n"
        f"Query Result:\n{preview_md}\n\n"
        "Write a crisp 3-bullet executive risk summary for a Head of Credit Risk. "
        "Cite ONLY numbers present in the Query Result table (do not invent or extrapolate figures) "
        "and end with 1 actionable underwriting takeaway."
    )

    return _call_gemini_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
        model=model,
    )


def ask_portfolio(
    question: str,
    db_path: Path = DB_PATH,
    model: str = DEFAULT_MODEL,
    audit_log_path: Path = AUDIT_LOG_PATH,
) -> dict[str, Any]:
    """End-to-end Text-to-SQL -> AST guardrails -> DuckDB -> Grounded memo -> Audit log."""
    client = genai.Client()  # Reads GEMINI_API_KEY from environment/.env
    schema_context = get_schema_context(db_path=db_path)

    sql: str | None = None
    model_used: str | None = None
    try:
        sql, model_used = generate_sql(
            question, client=client, schema_context=schema_context, model=model
        )
    except ValueError as exc:
        msg = str(exc)
        status = "refused" if msg.upper().startswith("REFUSE:") else "blocked"
        log_audit_event(
            user_prompt=question,
            validated_sql=sql,
            status=status,
            model_used=model_used,
            error=msg,
            log_path=audit_log_path,
        )
        raise

    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            result_df = con.execute(sql).df()

        summary, summary_model = summarize_results(
            question, sql, result_df, client=client, model=model
        )
        model_used = summary_model or model_used
        grounding = check_numeric_grounding(
            summary, result_df, question=question, sql=sql
        )
        log_audit_event(
            user_prompt=question,
            validated_sql=sql,
            status="ok",
            model_used=model_used,
            row_count=len(result_df),
            grounding=grounding,
            log_path=audit_log_path,
        )
        return {
            "question": question,
            "sql": sql,
            "data": result_df,
            "summary": summary,
            "grounding": grounding,
            "model_used": model_used,
        }
    except Exception as exc:
        log_audit_event(
            user_prompt=question,
            validated_sql=sql,
            status="error",
            model_used=model_used,
            error=str(exc),
            log_path=audit_log_path,
        )
        raise


if __name__ == "__main__":
    sample_q = (
        "Which loan intent has the highest default rate for loans with an interest rate above 15%, "
        "and what is the average loan amount for each?"
    )
    output = ask_portfolio(sample_q)
    print("\n--- Generated SQL ---")
    print(output["sql"])
    print("\n--- Query Results ---")
    print(output["data"].to_string(index=False))
    print("\n--- Executive Risk Summary ---")
    print(output["summary"])
    print("\n--- Grounding Check ---")
    print(output["grounding"])
