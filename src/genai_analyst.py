import os
import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

import time
from google.genai.errors import APIError

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-helium",
    "gemini-3.8-flash",
]


def _call_gemini_with_fallback(
    client: genai.Client,
    contents: str,
    config: types.GenerateContentConfig,
    model: str = DEFAULT_MODEL,
    retries: int = 2,
) -> str:
    """Retry transient 503/429 spikes and fall back to available models automatically."""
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
                return (response.text or "").strip()
            except APIError as e:
                if e.code in (429, 503) and attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                errors.append(f"{model_name}: {e}")
                if e.code in (429, 503, 404):
                    break  # move to next fallback model
                raise
    raise RuntimeError("All Gemini models unavailable:\n" + "\n".join(errors))


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "portfolio.db"

# Block any mutating, file-I/O, or system commands
FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL)\b",
    re.IGNORECASE,
)


def get_schema_context(db_path: Path = DB_PATH, table_name: str = "loans_cleaned") -> str:
    """Read column names and data types from DuckDB to ground Text-to-SQL."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        schema_df = con.execute(f"DESCRIBE {table_name};").df()
    cols = [
        f"- {row['column_name']} ({row['column_type']})"
        for _, row in schema_df.iterrows()
    ]
    return f"Table: {table_name}\nColumns:\n" + "\n".join(cols)


def sanitize_and_validate_sql(raw_sql: str) -> str:
    """Strip markdown fences and enforce strict single-statement read-only SELECT."""
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", raw_sql.strip(), flags=re.IGNORECASE).strip()
    sql = sql.rstrip(";").strip()

    if ";" in sql:
        raise ValueError("Multiple SQL statements are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
        raise ValueError("Only read-only SELECT / WITH queries are permitted.")
    if FORBIDDEN_SQL_PATTERN.search(sql):
        raise ValueError("Query contains a forbidden SQL keyword.")

    return sql


def generate_sql(
    question: str,
    client: genai.Client,
    schema_context: str,
    model: str = DEFAULT_MODEL,
) -> str:
    """Translate a plain-English portfolio question into DuckDB SQL."""
    system_instruction = (
        "You are a senior credit risk SQL analyst using DuckDB. "
        "Return ONLY a single valid, read-only DuckDB SQL query (SELECT or WITH) with no explanation or markdown. "
        "Note: loan_status = 1 means default, 0 means non-default. "
        "Round percentages and monetary averages to 2 decimal places, and limit unaggregated outputs to 20 rows."
    )
    prompt = f"{schema_context}\n\nQuestion: {question}\n\nSQL:"

    response = _call_gemini_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
        ),
        model=model,
    )
    return sanitize_and_validate_sql(response)


def summarize_results(
    question: str,
    sql: str,
    result_df: pd.DataFrame,
    client: genai.Client,
    model: str = DEFAULT_MODEL,
) -> str:
    """Generate a concise 3-bullet executive risk memo from query results."""
    preview_md = result_df.head(15).to_markdown(index=False) if not result_df.empty else "No rows returned."

    prompt = (
        f"Business Question: {question}\n\n"
        f"Executed SQL:\n{sql}\n\n"
        f"Query Result:\n{preview_md}\n\n"
        "Write a crisp 3-bullet executive risk summary for a Head of Credit Risk. "
        "Lead with concrete numbers from the table and end with 1 actionable underwriting takeaway."
    )

    response = _call_gemini_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
        model=model,
    )
    return response


def ask_portfolio(
    question: str,
    db_path: Path = DB_PATH,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """End-to-end Text-to-SQL -> DuckDB execution -> Executive Summary pipeline."""
    client = genai.Client()  # Reads GEMINI_API_KEY from environment/.env
    schema_context = get_schema_context(db_path=db_path)

    sql = generate_sql(question, client=client, schema_context=schema_context, model=model)

    with duckdb.connect(str(db_path), read_only=True) as con:
        result_df = con.execute(sql).df()

    summary = summarize_results(question, sql, result_df, client=client, model=model)
    return {
        "question": question,
        "sql": sql,
        "data": result_df,
        "summary": summary,
    }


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