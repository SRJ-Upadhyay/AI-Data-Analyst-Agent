#Analyst Tools - SQL, EDA, statistics, anomaly detection, charts and reports

import os
import re
import warnings
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv
load_dotenv()
warnings.filterwarnings("ignore")

# Importing Libraries
import plotly.express as px
import markdown
from scipy import stats
from sklearn.ensemble import IsolationForest
from sqlalchemy import inspect, text
from langchain_core.tools import tool
from data_loader import engine

# ---------- Output folders ----------
CHART_DIR = "outputs/charts"
REPORT_DIR = "outputs/reports"
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Shared history so the UI can show the SQL, tables and charts of the last question
history = {"sql": [], "charts": []}

BLOCKED_WORDS = ["insert", "update", "delete", "drop", "alter", "create", "truncate", "attach", "pragma", "grant"]


# ---------- Helpers ----------
def is_safe_sql(query: str) -> bool:
    q = query.strip().lower().rstrip(";")
    if not (q.startswith("select") or q.startswith("with")):
        return False
    if ";" in q:
        return False
    return not any(re.search(rf"\b{w}\b", q) for w in BLOCKED_WORDS)


def get_table(table_name: str, limit: int = 100000):
    if table_name not in inspect(engine).get_table_names():
        return None
    return pd.read_sql(text(f'SELECT * FROM "{table_name}" LIMIT {limit}'), engine)


# ---------- 🗂️Schema tools ----------
@tool
def list_tables() -> str:
    """List all the tables available in the database."""
    tables = inspect(engine).get_table_names()
    return "Tables: " + ", ".join(tables) if tables else "No tables found. Upload a file first."


@tool
def get_schema(table_name: str) -> str:
    """Get the columns, data types and 3 sample rows of a table."""
    df = get_table(table_name, limit=1000)
    if df is None:
        return f"❌ Table '{table_name}' not found."
    total = pd.read_sql(text(f'SELECT COUNT(*) AS n FROM "{table_name}"'), engine)["n"][0]
    cols = "\n".join([f"- {c} ({t})" for c, t in df.dtypes.astype(str).items()])
    return f"Table: {table_name} ({total} rows)\nColumns:\n{cols}\n\nSample rows:\n{df.head(3).to_string(index=False)}"


# ---------- 🧮SQL tool ----------
@tool
def run_sql(query: str) -> str:
    """Run a single read-only SQL SELECT query and return the result rows."""
    if not is_safe_sql(query):
        return "❌ Only a single read-only SELECT query is allowed."
    try:
        df = pd.read_sql(text(query), engine)
    except Exception as e:
        return f"❌ SQL error: {e}. Check the column names with get_schema and try again."
    history["sql"].append({"query": query, "df": df})
    if df.empty:
        return "Query ran successfully but returned 0 rows."
    return f"Rows returned: {len(df)}\n{df.head(30).to_string(index=False)}"


# ---------- 📊Chart tool ----------
@tool
def plot_chart(query: str, chart_type: str, x: str, y: str, title: str) -> str:
    """Run a SELECT query and draw a bar, line, scatter, pie, hist or box chart saved as HTML."""
    if not is_safe_sql(query):
        return "❌ Only a single read-only SELECT query is allowed."
    try:
        df = pd.read_sql(text(query), engine)
    except Exception as e:
        return f"❌ SQL error: {e}"

    chart_type = chart_type.lower().strip()
    try:
        if chart_type == "bar":
            fig = px.bar(df, x=x, y=y, title=title)
        elif chart_type == "line":
            fig = px.line(df, x=x, y=y, title=title, markers=True)
        elif chart_type == "scatter":
            fig = px.scatter(df, x=x, y=y, title=title)
        elif chart_type == "pie":
            fig = px.pie(df, names=x, values=y, title=title)
        elif chart_type == "hist":
            fig = px.histogram(df, x=x, title=title)
        elif chart_type == "box":
            fig = px.box(df, x=x, y=y, title=title)
        else:
            return "❌ chart_type must be one of: bar, line, scatter, pie, hist, box."
    except Exception as e:
        return f"❌ Could not draw the chart: {e}. Columns available: {list(df.columns)}"

    path = f"{CHART_DIR}/chart_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.html"
    fig.write_html(path, include_plotlyjs="cdn")
    history["charts"].append(path)
    return f"📊 Chart '{title}' saved at {path}"


# ---------- 🔍EDA tool ----------
@tool
def run_eda(table_name: str) -> str:
    """Run automated exploratory data analysis on a table."""
    df = get_table(table_name)
    if df is None:
        return f"❌ Table '{table_name}' not found."

    nulls = df.isna().sum()
    null_text = "\n".join([f"- {c}: {n} ({n / len(df):.1%})" for c, n in nulls.items() if n > 0]) or "- No missing values"
    num = df.select_dtypes("number")
    cat = df.select_dtypes(exclude="number")

    out = f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n"
    out += f"Duplicate rows: {df.duplicated().sum()}\n\nMissing values:\n{null_text}\n"
    if not num.empty:
        out += f"\nNumeric summary:\n{num.describe().T.round(2).to_string()}\n"
    for c in cat.columns[:5]:
        out += f"\nTop values of {c} ({cat[c].nunique()} unique):\n{cat[c].value_counts().head(5).to_string()}\n"
    return out


# ---------- 📈Statistics tool ----------
@tool
def statistical_insights(table_name: str) -> str:
    """Find strong correlations, skewed columns and normality of the numeric columns in a table."""
    df = get_table(table_name)
    if df is None:
        return f"❌ Table '{table_name}' not found."
    num = df.select_dtypes("number")
    if num.shape[1] < 2:
        return "Not enough numeric columns for statistical analysis."

    corr = num.corr().abs().unstack().reset_index()
    corr.columns = ["col_1", "col_2", "corr"]
    corr = corr[corr["col_1"] < corr["col_2"]].sort_values("corr", ascending=False)
    strong = corr[corr["corr"] >= 0.5].head(5)
    strong_text = "\n".join([f"- {r.col_1} vs {r.col_2}: {r['corr']:.2f}" for _, r in strong.iterrows()]) or "- No strong correlations"

    skew_text = ""
    for c in num.columns[:8]:
        s = num[c].dropna()
        if len(s) > 8:
            p = stats.shapiro(s.sample(min(len(s), 500), random_state=42))[1]
            skew_text += f"- {c}: skew={s.skew():.2f}, {'normal' if p > 0.05 else 'not normal'} distribution\n"
    return f"Strong correlations (|r| >= 0.5):\n{strong_text}\n\nDistribution check:\n{skew_text}"


# ---------- 🚨Anomaly tool ----------
@tool
def detect_anomalies(table_name: str, column: str) -> str:
    """Detect unusual values in one numeric column (IQR method) or pass 'all' for multi-column Isolation Forest."""
    df = get_table(table_name)
    if df is None:
        return f"❌ Table '{table_name}' not found."

    if column.lower() == "all":
        num = df.select_dtypes("number").dropna()
        if num.shape[1] < 1 or len(num) < 20:
            return "Not enough numeric data for anomaly detection."
        model = IsolationForest(contamination=0.02, random_state=42)
        flags = model.fit_predict(num)
        odd = df.loc[num.index[flags == -1]]
        return f"Isolation Forest flagged {len(odd)} unusual rows out of {len(num)}.\nExamples:\n{odd.head(5).to_string(index=False)}"

    if column not in df.columns:
        return f"❌ Column '{column}' not found. Columns: {list(df.columns)}"
    s = df[column].dropna()
    if not pd.api.types.is_numeric_dtype(s):
        return f"❌ Column '{column}' is not numeric."
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    odd = df[(df[column] < low) | (df[column] > high)]
    return (f"Column '{column}': normal range {low:.2f} to {high:.2f}\n"
            f"Outliers found: {len(odd)} ({len(odd) / len(df):.1%})\n{odd.head(5).to_string(index=False)}")


# ---------- 📝Report tool ----------
@tool
def save_report(title: str, content: str) -> str:
    """Save the analysis as a downloadable Markdown and HTML report."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = re.sub(r"[^0-9a-zA-Z]+", "_", title.lower()).strip("_") or "report"
    md_path = f"{REPORT_DIR}/{name}_{stamp}.md"
    html_path = f"{REPORT_DIR}/{name}_{stamp}.html"

    full_md = f"# {title}\n\n*Generated on {datetime.now().strftime('%d %b %Y, %H:%M')}*\n\n{content}"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(full_md)
    body = markdown.markdown(full_md, extensions=["tables", "fenced_code"])
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(f"<html><head><meta charset='utf-8'><title>{title}</title></head><body style='font-family:sans-serif;max-width:900px;margin:auto'>{body}</body></html>")
    return f"📝 Report saved: {md_path} and {html_path}"


tools = [list_tables, get_schema, run_sql, plot_chart, run_eda, statistical_insights, detect_anomalies, save_report]
