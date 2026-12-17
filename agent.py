#AI Data Analyst Agent - ask questions about your data in plain English

import os
import warnings
from dotenv import load_dotenv
load_dotenv()
warnings.filterwarnings("ignore")
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"

# Importing Libraries
from rich import print
from rich.markup import escape
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from data_loader import engine, load_file
from tools import tools

# 🧠LLM Setup
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=os.getenv("GOOGLE_API_KEY"))

# 🤖Agent Setup
system_prompt = (
    f"You are an expert AI Data Analyst working with a {engine.dialect.name} database. "
    "Work step by step: first call list_tables and get_schema, never guess table or column names. "
    "Then write a correct SQL SELECT query and run it with run_sql. "
    "Use run_eda for a full data overview, statistical_insights for correlations and distributions, "
    "detect_anomalies for unusual values, and plot_chart whenever a visual makes the answer clearer. "
    "Use save_report only when the user asks for a report. "
    "Always explain the result in simple business language and mention the key numbers. "
    "Give a clear, friendly, and precise answer."
)

agent = create_agent(llm, tools=tools, system_prompt=system_prompt)


def ask(question: str, messages: list = None):
    messages = (messages or []) + [{"role": "user", "content": question}]
    result = agent.invoke({"messages": messages})
    return result["messages"][-1].text, result["messages"]


# ---------- Console App ----------
if __name__ == "__main__":
    menu_map = {"1": "Upload a CSV / Excel file", "2": "Use the tables already in the database"}

    print("[bold cyan]📊 AI Data Analyst Agent[/bold cyan]")
    for key, value in menu_map.items():
        print(f"{key}. {value}")

    choice = input("Choose an option (1/2): ").strip()
    if choice == "1":
        path = input("Enter the file path: ").strip()
        try:
            print(f"✅ Loaded tables: {load_file(path)}")
        except Exception as e:
            print(f"❌ Could not load the file: {escape(str(e))}")
            raise SystemExit

    messages = []
    while True:
        question = input("\nAsk a question (or type 'exit'): ").strip()
        if not question:
            continue
        if question.lower() in ["exit", "quit"]:
            break
        answer, messages = ask(question, messages)
        print(f"\n[bold green]🤖 Analyst:[/bold green] {escape(answer)}")
