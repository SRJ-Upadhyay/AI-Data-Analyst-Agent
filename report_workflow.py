#Automated Report Workflow - LangGraph multi-step analysis (EDA + Stats + Anomalies -> Report)

import os
import warnings
from dotenv import load_dotenv
load_dotenv()
warnings.filterwarnings("ignore")
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"

# Importing Libraries
from typing import TypedDict, Annotated
from rich import print
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from data_loader import list_tables
from tools import run_eda, statistical_insights, detect_anomalies, save_report

# 🧠LLM Setup
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=os.getenv("GOOGLE_API_KEY"))


def get_text(response) -> str:
    return response.text if hasattr(response, "text") else str(response)


def merge_dicts(left: dict, right: dict) -> dict:
    return {**(left or {}), **(right or {})}


# ---------- Step 1: State ----------
class AnalyzerState(TypedDict):
    table_name : str
    sections : Annotated[dict, merge_dicts]
    summary : str
    report_path : str


# ---------- Step 2: Nodes ----------
def eda_node(state: AnalyzerState):
    return {"sections": {"eda": run_eda.invoke({"table_name": state["table_name"]})}}


def stats_node(state: AnalyzerState):
    return {"sections": {"stats": statistical_insights.invoke({"table_name": state["table_name"]})}}


def anomaly_node(state: AnalyzerState):
    return {"sections": {"anomalies": detect_anomalies.invoke({"table_name": state["table_name"], "column": "all"})}}


def summary_node(state: AnalyzerState):
    s = state["sections"]
    prompt = (
        f"You are a senior data analyst. Write an executive summary with key findings and recommendations "
        f"for the table '{state['table_name']}' using the analysis below.\n\n"
        f"EDA:\n{s['eda']}\n\nStatistics:\n{s['stats']}\n\nAnomalies:\n{s['anomalies']}\n\n"
        "Use short markdown bullet points. Give a clear, friendly, and precise answer."
    )
    return {"summary": get_text(llm.invoke(prompt))}


def report_node(state: AnalyzerState):
    s = state["sections"]
    content = (
        f"## Executive Summary\n{state['summary']}\n\n"
        f"## Exploratory Data Analysis\n```\n{s['eda']}\n```\n\n"
        f"## Statistical Insights\n```\n{s['stats']}\n```\n\n"
        f"## Anomaly Detection\n```\n{s['anomalies']}\n```\n"
    )
    result = save_report.invoke({"title": f"Analysis Report - {state['table_name']}", "content": content})
    return {"report_path": result}


# ---------- Step 3: Graph ----------
graph = StateGraph(AnalyzerState)
graph.add_node("eda_node", eda_node)
graph.add_node("stats_node", stats_node)
graph.add_node("anomaly_node", anomaly_node)
graph.add_node("summary_node", summary_node)
graph.add_node("report_node", report_node)

# fan-out from START, fan-in to summary
graph.add_edge(START, "eda_node")
graph.add_edge(START, "stats_node")
graph.add_edge(START, "anomaly_node")
graph.add_edge(["eda_node", "stats_node", "anomaly_node"], "summary_node")
graph.add_edge("summary_node", "report_node")
graph.add_edge("report_node", END)

app = graph.compile()


def generate_report(table_name: str) -> dict:
    return app.invoke({"table_name": table_name, "sections": {}, "summary": "", "report_path": ""})


# ---------- Console App ----------
if __name__ == "__main__":
    tables = list_tables()
    if not tables:
        print("❌ No tables found. Run agent.py first and upload a file.")
        raise SystemExit

    table_map = {str(i + 1): t for i, t in enumerate(tables)}
    print("[bold cyan]📝 Automated Report Generator[/bold cyan]")
    for key, value in table_map.items():
        print(f"{key}. {value}")

    choice = input("Choose a table: ").strip()
    if choice in table_map:
        print("⏳ Running EDA, statistics and anomaly detection...")
        final_state = generate_report(table_map[choice])
        print(f"\n{final_state['summary']}\n")
        print(final_state["report_path"])
    else:
        print("❌ Invalid choice.")
