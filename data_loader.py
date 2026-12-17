#Data Loader - CSV / Excel / Parquet ingestion into the database

import os
import re
import pandas as pd
from dotenv import load_dotenv
load_dotenv()

# Importing Libraries
from sqlalchemy import create_engine, inspect

# ---------- Database setup ----------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///analyst.db")
engine = create_engine(DATABASE_URL)


# ---------- Helpers ----------
def clean_name(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower()).strip("_")
    return name if name and not name[0].isdigit() else f"t_{name}"


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [clean_name(c) for c in df.columns]
    df = df.drop_duplicates()
    # parse date-like columns so that SQL date functions work
    for col in df.columns:
        if df[col].dtype == "object" and any(k in col for k in ["date", "time", "day", "month"]):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.8:
                df[col] = parsed
    return df


def load_dataframe(df: pd.DataFrame, table_name: str) -> str:
    table_name = clean_name(table_name)
    df = clean_dataframe(df)
    df.to_sql(table_name, engine, if_exists="replace", index=False)
    return table_name


def load_file(path: str) -> list:
    """Load a CSV / Excel / Parquet file into the database and return the table names."""
    path = path.strip().strip('"')
    base, ext = os.path.splitext(os.path.basename(path))
    ext = ext.lower()
    tables = []

    if ext == ".csv":
        tables.append(load_dataframe(pd.read_csv(path), base))
    elif ext in [".xlsx", ".xls"]:
        sheets = pd.read_excel(path, sheet_name=None)      # every sheet becomes a table
        for sheet_name, sheet_df in sheets.items():
            name = base if len(sheets) == 1 else f"{base}_{sheet_name}"
            tables.append(load_dataframe(sheet_df, name))
    elif ext == ".parquet":
        tables.append(load_dataframe(pd.read_parquet(path), base))
    else:
        raise ValueError(f"Unsupported file type: {ext} (use csv, xlsx, xls or parquet)")

    return tables


def list_tables() -> list:
    return inspect(engine).get_table_names()
