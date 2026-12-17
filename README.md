# 📊 AI Data Analyst Agent

Upload a CSV / Excel file (or connect a database) and ask questions in plain English.
The agent writes the SQL, runs it, draws charts, finds anomalies and builds downloadable reports.

## 🖼️ Screenshot

![AI Data Analyst Agent UI](assets/app_screenshot.png)

*A question in plain English ("give me top 5 highest scoring anime") is turned into SQL, run on the uploaded CSV, and answered with the result table and a CSV download.*

## 🎯 Demo

Once the sample data is loaded, the agent answers questions like these:

| Question | What the agent does |
|---|---|
| What was the total sales? | Writes a `SUM(sales)` query and reports the total |
| Which category made the most profit? | Groups by category, ranks by profit, explains the winner |
| Show monthly sales trends | Runs a monthly `GROUP BY` and draws a line chart |
| Identify unusual patterns in the dataset | Runs anomaly detection and lists the flagged rows |
| Generate a visualization of the top-performing categories | Builds a bar chart with Plotly |
| Generate a full analysis report | Runs EDA, statistics and anomaly checks, then saves a Markdown and HTML report |

Each answer shows the generated SQL, the result table and a CSV download button, as in the screenshot above.

## ✨ Features
- Natural language to SQL with a read-only safety check
- CSV, Excel and Parquet ingestion
- Automated EDA, correlations, normality checks and anomaly detection (IQR and Isolation Forest)
- Interactive Plotly charts
- Downloadable Markdown and HTML analysis reports
- LangGraph workflow for multi-step report generation

## 🛠️ Tech Stack
Python, LangChain, LangGraph, Google Gemini, pandas, SQLAlchemy, scikit-learn, SciPy, Plotly, Streamlit

## Setup (uv, Windows)
```
uv venv
.venv\Scripts\activate
uv pip install -r requirements.txt
copy .env.example .env      # then add your GOOGLE_API_KEY
```

## Run
```
uv run python agent.py             # console chat agent
uv run streamlit run app.py        # web UI
uv run python report_workflow.py   # automated full report (LangGraph)
```
Try it with `sample_data/sales_data.csv`.

## Files
| File | Purpose |
|---|---|
| data_loader.py | CSV / Excel / Parquet ingestion into SQLite (or any SQLAlchemy DB) |
| tools.py | Agent tools: schema, SQL, charts, EDA, statistics, anomalies, reports |
| agent.py | Tool-calling agent + console app |
| report_workflow.py | LangGraph workflow: EDA + Stats + Anomalies -> Summary -> Report |
| app.py | Streamlit UI |

