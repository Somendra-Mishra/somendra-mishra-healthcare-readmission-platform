"""Data acquisition from five offline sources.

Covers course Sessions 2–4 and 12:
CSV, Excel, nested JSON, SQL (SQLite + SQLAlchemy), a local REST API, and a
local HTML page. Nothing here touches the public internet.
"""
from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup
from sqlalchemy import create_engine, text

from . import config


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def load_csv(
    filename: str | Path,
    usecols: list[str] | None = None,
    dtype: dict[str, str] | None = None,
    parse_dates: list[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load a CSV with the smart-loading options from Session 4."""
    path = Path(filename)
    if not path.is_absolute():
        path = config.RAW_DIR / path
    return pd.read_csv(
        path,
        usecols=usecols,
        dtype=dtype,
        parse_dates=parse_dates,
        nrows=nrows,
    )


def load_csv_chunked(filename: str | Path, chunksize: int = 5_000):
    """Yield chunks so a file larger than memory can still be processed."""
    path = Path(filename)
    if not path.is_absolute():
        path = config.RAW_DIR / path
    return pd.read_csv(path, chunksize=chunksize)


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------
def load_excel(
    filename: str | Path | None = None,
    sheet_name: str | int | list[str] | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    path = Path(filename or (config.RAW_DIR / "patients.xlsx"))
    return pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------
def load_json_nested(filename: str | Path | None = None) -> pd.DataFrame:
    """Flatten nested patient JSON with ``pd.json_normalize`` (Session 12)."""
    path = Path(filename or (config.RAW_DIR / "patients_nested.json"))
    records = json.loads(path.read_text(encoding="utf-8"))
    return pd.json_normalize(records)


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def get_engine(db_path: str | Path | None = None):
    path = Path(db_path or (config.RAW_DIR / "meridian.db"))
    return create_engine(f"sqlite:///{path.as_posix()}")


def load_sql_table(table: str, engine=None) -> pd.DataFrame:
    engine = engine or get_engine()
    return pd.read_sql_table(table, engine)


def load_sql_query(query: str, engine=None, params: dict[str, Any] | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    with engine.connect() as conn:
        return pd.read_sql_query(text(query), conn, params=params or {})


def write_sql_table(df: pd.DataFrame, table: str, engine=None, if_exists: str = "replace") -> None:
    engine = engine or get_engine()
    df.to_sql(table, engine, if_exists=if_exists, index=False)


# ---------------------------------------------------------------------------
# REST API (local FastAPI mock)
# ---------------------------------------------------------------------------
DEFAULT_API_BASE = "http://127.0.0.1:8000"


def load_api(
    endpoint: str = "/api/v1/patients",
    base_url: str = DEFAULT_API_BASE,
    params: dict[str, Any] | None = None,
    api_key: str = "meridian-demo-key",
    timeout: int = 10,
) -> pd.DataFrame:
    """Call the local mock API with real status-code and header handling.

    Raises a clear, typed error if the server is not running so the caller can
    fall back to the local CSV/JSON copy.
    """
    url = f"{base_url.rstrip('/')}{endpoint}"
    response = requests.get(
        url,
        params=params or {},
        headers={"X-API-Key": api_key, "Accept": "application/json"},
        timeout=timeout,
    )
    if response.status_code == 401:
        raise PermissionError("API returned 401 Unauthorized — check X-API-Key.")
    if response.status_code == 404:
        raise FileNotFoundError(f"API endpoint not found: {url}")
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict) and "items" in payload:
        payload = payload["items"]
    return pd.json_normalize(payload)


# ---------------------------------------------------------------------------
# Web (local HTML)
# ---------------------------------------------------------------------------
def load_web_table(
    filename: str | Path | None = None,
    table_id: str = "departments",
) -> pd.DataFrame:
    """Parse a local HTML table — the offline equivalent of web scraping."""
    path = Path(filename or (config.RAW_DIR / "hospital_directory.html"))
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    table = soup.find("table", id=table_id) or soup.find("table")
    if table is None:
        raise ValueError("No table found in the HTML page.")
    headers = [th.get_text(strip=True) for th in table.find_all("th")]
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        rows.append(cells)
    return pd.DataFrame(rows, columns=headers)


# ---------------------------------------------------------------------------
# Source reconciliation
# ---------------------------------------------------------------------------
def source_inventory() -> pd.DataFrame:
    """One row per available source, used in the report and notebook 01."""
    candidates = [
        ("CSV", config.RAW_DIR / "patients.csv", "patients"),
        ("Excel", config.RAW_DIR / "patients.xlsx", "patients (2 sheets)"),
        ("JSON", config.RAW_DIR / "patients_nested.json", "patients (nested)"),
        ("SQLite", config.RAW_DIR / "meridian.db", "patients + encounters"),
        ("HTML", config.RAW_DIR / "hospital_directory.html", "department directory"),
        ("External XLSX", config.EXTERNAL_WORKBOOK, "faculty clinic extract (11 sheets)"),
    ]
    rows = []
    for kind, path, description in candidates:
        rows.append(
            {
                "source_type": kind,
                "path": str(path.relative_to(config.PROJECT_ROOT)) if path.exists() else str(path),
                "description": description,
                "exists": path.exists(),
                "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0.0,
            }
        )
    return pd.DataFrame(rows)


def load_patients_multi_source() -> dict[str, pd.DataFrame]:
    """Load patients through every format and return each representation."""
    return {
        "csv": load_csv("patients.csv"),
        "excel": load_excel(sheet_name="patients_raw"),
        "json": load_json_nested(),
        "sql": load_sql_table("patients"),
    }


if __name__ == "__main__":
    inventory = source_inventory()
    print(inventory.to_string(index=False))
    frames = load_patients_multi_source()
    for name, frame in frames.items():
        print(f"{name:6s} -> {frame.shape}")
