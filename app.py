import os
import re
import json
import requests
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# ===============================
# CONFIG
# ===============================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MONDAY_API_KEY = os.getenv("MONDAY_API_KEY")
DEALS_BOARD_ID = os.getenv("DEALS_BOARD_ID")

MONDAY_API_URL = "https://api.monday.com/v2"

if not all([GROQ_API_KEY, MONDAY_API_KEY, DEALS_BOARD_ID]):
    st.error("Missing environment variables.")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)

# ===============================
# MONDAY FETCH
# ===============================

@st.cache_data(ttl=300)
def fetch_board_items(board_id):

    query = """
    query ($board_id: [ID!]) {
      boards(ids: $board_id) {
        items_page(limit: 500) {
          items {
            id
            name
            column_values {
              id
              text
              value
            }
          }
        }
      }
    }
    """

    response = requests.post(
        MONDAY_API_URL,
        json={"query": query, "variables": {"board_id": board_id}},
        headers={
            "Authorization": MONDAY_API_KEY,
            "Content-Type": "application/json"
        }
    )

    data = response.json()
    try:
        return data["data"]["boards"][0]["items_page"]["items"]
    except:
        return []

# ===============================
# DATA CLEANING
# ===============================

def normalize_currency(value):
    if not value:
        return 0
    value = re.sub(r"[^\d.]", "", str(value))
    try:
        return float(value)
    except:
        return 0


def items_to_df(items):

    rows = []
    for item in items:
        row = {"name": item["name"]}
        for col in item["column_values"]:
            row[col["id"]] = col["text"]
        rows.append(row)

    return pd.DataFrame(rows)


def smart_clean_deals(df):

    df = df.fillna("")

    # Detect numeric column
    numeric_candidates = []
    for col in df.columns:
        sample = df[col].astype(str).head(30)
        if sum(bool(re.search(r"\d", v)) for v in sample) > len(sample) * 0.6:
            numeric_candidates.append(col)

    if numeric_candidates:
        df["value_clean"] = df[numeric_candidates[0]].apply(normalize_currency)
    else:
        df["value_clean"] = 0

    # Detect sector column
    text_candidates = []
    for col in df.columns:
        if any(x in col.lower() for x in ["status", "dropdown", "text"]):
            text_candidates.append(col)

    if text_candidates:
        df["sector_clean"] = df[text_candidates[0]].str.lower()
    else:
        df["sector_clean"] = "unknown"

    return df

# ===============================
# INSIGHTS ENGINE
# ===============================

def generate_insights(df):

    insights = []

    total_pipeline = df["value_clean"].sum()
    total_deals = len(df)

    sector_group = df.groupby("sector_clean")["value_clean"].sum().sort_values(ascending=False)

    if len(sector_group) > 0:
        top_sector = sector_group.index[0]
        top_value = sector_group.iloc[0]

        weak_sector = sector_group.index[-1]
        weak_value = sector_group.iloc[-1]

        insights.append(f"🏆 Strongest Sector: {top_sector.title()} (${top_value:,.0f})")
        insights.append(f"⚠️ Weakest Sector: {weak_sector.title()} (${weak_value:,.0f})")

    avg_deal = total_pipeline / total_deals if total_deals else 0
    insights.append(f"📊 Avg Deal Size: ${avg_deal:,.0f}")

    if total_pipeline > 500000:
        health = "🔥 Very Strong"
    elif total_pipeline > 200000:
        health = "✅ Healthy"
    else:
        health = "⚠️ Needs Growth"

    insights.append(f"📈 Pipeline Health: {health}")

    return insights

# ===============================
# HYBRID CLASSIFIER
# ===============================

def interpret_query(user_query):

    q = user_query.lower()

    metric_keywords = ["pipeline", "revenue", "deal", "value", "count", "total"]
    analysis_keywords = ["why", "trend", "compare", "strong", "weak", "summary", "insight", "performance"]

    if any(k in q for k in analysis_keywords):
        return {"type": "analysis_query"}

    if any(k in q for k in metric_keywords):
        return {"type": "metric_query"}

    return {"type": "general_question"}

# ===============================
# LLM ANALYSIS
# ===============================

def llm_analysis_answer(question, df):

    # ===============================
    # SAFE GUARDS
    # ===============================

    if df.empty:
        return "No data available to analyze."

    # ===============================
    # REAL AGGREGATED METRICS
    # ===============================

    total_pipeline = float(df["value_clean"].sum())
    total_deals = int(len(df))

    avg_deal = total_pipeline / total_deals if total_deals else 0

    median_deal = float(df["value_clean"].median())

    max_deal = float(df["value_clean"].max())
    min_deal = float(df["value_clean"].min())

    # ===============================
    # SECTOR DISTRIBUTION
    # ===============================

    sector_summary = (
        df.groupby("sector_clean")["value_clean"]
        .agg(["sum", "count", "mean"])
        .sort_values("sum", ascending=False)
        .reset_index()
    )

    top_sectors = sector_summary.head(5).to_dict(orient="records")

    # ===============================
    # TOP DEALS
    # ===============================

    top_deals = (
        df.sort_values("value_clean", ascending=False)
        [["name", "sector_clean", "value_clean"]]
        .head(5)
        .to_dict(orient="records")
    )

    # ===============================
    # RISK SIGNALS
    # ===============================

    risk_flags = []

    if avg_deal < 20000:
        risk_flags.append("Low average deal size — pipeline quality risk")

    if sector_summary.shape[0] <= 2:
        risk_flags.append("Sector concentration risk")

    if max_deal > total_pipeline * 0.4:
        risk_flags.append("Over dependence on single large deal")

    # ===============================
    # LLM PROMPT — ENTERPRISE LEVEL
    # ===============================

    prompt = f"""
You are a Senior Business Intelligence Analyst.

Your job is to produce executive-level insights.

================ BUSINESS QUESTION ================
{question}

================ COMPANY METRICS ================
Total Pipeline Value: {total_pipeline}
Total Deals: {total_deals}
Average Deal Size: {avg_deal}
Median Deal Size: {median_deal}
Largest Deal: {max_deal}
Smallest Deal: {min_deal}

================ TOP SECTOR PERFORMANCE ================
{json.dumps(top_sectors, indent=2)}

================ TOP DEALS ================
{json.dumps(top_deals, indent=2)}

================ RISK FLAGS ================
{risk_flags if risk_flags else "No major risk detected"}

================ INSTRUCTIONS ================
Give response in this format:

1. Executive Summary
2. Key Strengths
3. Risks / Concerns
4. Opportunities
5. Recommended Action

Be data driven. Do not hallucinate numbers.
"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content


# ===============================
# STREAMLIT UI
# ===============================

st.set_page_config(page_title="Skylark BI Agent", layout="wide")
st.title("📊 Skylark BI Agent — With Insights")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask business question...")

# ===============================
# MAIN LOGIC
# ===============================

if user_input:

    st.session_state.messages.append({"role": "user", "content": user_input})

    items = fetch_board_items(DEALS_BOARD_ID)
    df = items_to_df(items)
    df = smart_clean_deals(df)

    parsed = interpret_query(user_input)
    qtype = parsed.get("type")

    # ================= METRIC =================
    if qtype == "metric_query":

        total = df["value_clean"].sum()
        deals = len(df)

        insights = generate_insights(df)

        response_text = f"""
### 📊 Overall Pipeline

💰 Pipeline Value: ${total:,.2f}  
🤝 Deals: {deals}

---

### 🧠 Auto Insights
{chr(10).join(insights)}
"""

        st.dataframe(df.head(20))

    # ================= ANALYSIS =================
    elif qtype == "analysis_query":

        answer = llm_analysis_answer(user_input, df)
        insights = generate_insights(df)

        response_text = f"""
{answer}

---

### 🧠 Supporting Insights
{chr(10).join(insights)}
"""

    # ================= GENERAL =================
    else:

        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": user_input}]
        )

        response_text = response.choices[0].message.content

    st.session_state.messages.append({"role": "assistant", "content": response_text})

    with st.chat_message("assistant"):
        st.markdown(response_text)
