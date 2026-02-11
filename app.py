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

    if response.status_code != 200:
        st.error("Monday API error")
        st.stop()

    data = response.json()

    try:
        return data["data"]["boards"][0]["items_page"]["items"]
    except:
        return []

# ===============================
# DATA PROCESSING
# ===============================

def normalize_currency(value):
    if not value:
        return 0.0
    value = re.sub(r"[^\d.]", "", str(value))
    try:
        return float(value)
    except:
        return 0.0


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

    # =====================
    # Detect numeric column
    # =====================
    numeric_candidates = []

    for col in df.columns:

        sample = df[col].astype(str).head(30)

        numeric_count = sum(
            bool(re.search(r"\d", val))
            for val in sample
        )

        if numeric_count > len(sample) * 0.6:
            numeric_candidates.append(col)

    if numeric_candidates:
        best_numeric = numeric_candidates[0]
        df["value_clean"] = df[best_numeric].apply(normalize_currency)
    else:
        df["value_clean"] = 0

    # =====================
    # Detect sector column
    # =====================
    text_candidates = []

    for col in df.columns:
        if any(x in col.lower() for x in ["dropdown", "text", "status"]):
            text_candidates.append(col)

    if text_candidates:
        best_sector = text_candidates[0]
        df["sector_clean"] = df[best_sector].str.lower()
    else:
        df["sector_clean"] = ""

    return df

# ===============================
# METRICS
# ===============================

def pipeline_by_sector(df, sector):

    filtered = df[
        df["sector_clean"].str.contains(
            sector.lower(),
            na=False
        )
    ]

    total_value = filtered["value_clean"].sum()
    count = len(filtered)

    return count, total_value, filtered

# ===============================
# LLM INTERPRETER
# ===============================

def interpret_query(user_query):

    prompt = f"""
Extract structured business query data.

Return STRICT JSON only:

{{
"sector": "",
"metric": "",
"timeframe": ""
}}

metric values:
pipeline
revenue
deals_count

If user asks overall company pipeline → sector = "overall"

Query: {user_query}
"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content


def parse_llm_json(text):

    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        return json.loads(text[start:end])
    except:
        return {}

# ===============================
# STREAMLIT UI
# ===============================

st.set_page_config(page_title="Skylark BI Agent", layout="wide")
st.title("📊 Skylark Drones — BI Agent")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask a business question...")

# ===============================
# MAIN LOGIC
# ===============================

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.spinner("Analyzing live Monday data..."):

        items = fetch_board_items(DEALS_BOARD_ID)
        deals_df = items_to_df(items)
        deals_df = smart_clean_deals(deals_df)

        raw_llm = interpret_query(user_input)
        parsed = parse_llm_json(raw_llm)

        sector = parsed.get("sector", "")
        metric = parsed.get("metric", "pipeline")

        # =====================
        # OVERALL PIPELINE
        # =====================
        if sector.lower() == "overall" or sector == "":

            total = deals_df["value_clean"].sum()
            count = len(deals_df)

            response_text = f"""
### 📊 Overall Pipeline

**Pipeline Value:**  
➡️ ${total:,.2f}

**Deals:** {count}
"""

            st.dataframe(deals_df.head(20))

        # =====================
        # SECTOR PIPELINE
        # =====================
        else:

            count, total, filtered = pipeline_by_sector(deals_df, sector)

            if metric == "deals_count":
                display_val = count
                label = "Deals Count"
            else:
                display_val = f"${total:,.2f}"
                label = "Pipeline Value"

            response_text = f"""
### 📊 {sector.title()} Sector

**{label}:**  
➡️ {display_val}

**Deals:** {count}

---

💡 {"Strong pipeline." if total > 100000 else "Needs pipeline growth."}
"""

            st.dataframe(filtered.head(20))

    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text
    })

    with st.chat_message("assistant"):
        st.markdown(response_text)
