#Streamlit UI - AI Data Analyst Agent

import os
import warnings
from dotenv import load_dotenv
load_dotenv()
warnings.filterwarnings("ignore")

# Importing Libraries
import streamlit as st
import streamlit.components.v1 as components
from data_loader import load_file, list_tables
from agent import ask
from report_workflow import generate_report
from tools import history

st.set_page_config(page_title="AI Data Analyst Agent", page_icon="📊", layout="wide")
st.title("📊 AI Data Analyst Agent")
st.caption("Upload a CSV / Excel file and ask questions in plain English")

os.makedirs("data", exist_ok=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "loaded_files" not in st.session_state:
    st.session_state.loaded_files = []

# ---------- 📂Sidebar ----------
with st.sidebar:
    st.header("📂 Data Source")
    uploaded = st.file_uploader("Upload CSV / Excel / Parquet", type=["csv", "xlsx", "xls", "parquet"])
    if uploaded and uploaded.name not in st.session_state.loaded_files:
        path = os.path.join("data", uploaded.name)
        with open(path, "wb") as f:
            f.write(uploaded.getbuffer())
        try:
            tables = load_file(path)
            st.session_state.loaded_files.append(uploaded.name)
            st.success(f"Loaded: {', '.join(tables)}")
        except Exception as e:
            st.error(f"Could not load the file: {e}")

    tables = list_tables()
    st.write("**Tables in database:**")
    for t in tables:
        st.write(f"- {t}")

    if st.button("🧹 Clear chat"):
        st.session_state.messages = []

# ---------- 💬Ask a question ----------
question = st.text_area("Your question", placeholder="Which product generated the highest profit?")

if st.button("Ask", type="primary") and question.strip():
    if not tables:
        st.warning("Please upload a file first.")
    else:
        sql_before, chart_before = len(history["sql"]), len(history["charts"])
        with st.spinner("Analyzing your data..."):
            answer, st.session_state.messages = ask(question, st.session_state.messages)

        st.subheader("🤖 Answer")
        st.markdown(answer)

        for item in history["sql"][sql_before:]:
            st.subheader("🧮 Generated SQL")
            st.code(item["query"], language="sql")
            st.dataframe(item["df"], use_container_width=True)
            st.download_button("⬇️ Download result (CSV)", item["df"].to_csv(index=False), "result.csv", "text/csv", key=f"csv_{id(item)}", on_click="ignore")

        for chart_path in history["charts"][chart_before:]:
            st.subheader("📊 Chart")
            with open(chart_path, "r", encoding="utf-8") as f:
                components.html(f.read(), height=500, scrolling=True)

# ---------- 📝Full report ----------
st.divider()
st.header("📝 Automated Analysis Report")
if tables:
    report_table = st.selectbox("Select a table", tables)
    if st.button("Generate full report"):
        with st.spinner("Running EDA, statistics and anomaly detection..."):
            final_state = generate_report(report_table)
        st.markdown(final_state["summary"])
        paths = final_state["report_path"].split("Report saved: ")[-1].split(" and ")
        for p in paths:
            p = p.strip()
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    st.download_button(f"⬇️ Download {os.path.splitext(p)[1]} report", f.read(), os.path.basename(p), key=p, on_click="ignore")
