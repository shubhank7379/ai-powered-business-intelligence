
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai



# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES AND STREAMLIT SECRETS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load local .env file
load_dotenv(PROJECT_ROOT / ".env")

# First, check local environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# If unavailable, check Streamlit Cloud Secrets
if not GEMINI_API_KEY:
    try:
        import streamlit as st
        GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        GEMINI_API_KEY = None

GEMINI_MODEL = "gemini-3.1-flash-lite"

client = None

if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)



# --------------------------------------------------
# 2. BUSINESS CONTEXT
# --------------------------------------------------

BUSINESS_CONTEXT = """
Project: AI-Powered Business Intelligence &
Customer Analytics Platform

Dataset: UCI Online Retail II

Dataset Information:
- Original records: 1,067,371
- Clean sales transactions: 1,007,913
- Identified customers: 5,878
- Distinct orders: 40,077
- Gross positive-sales revenue: GBP 20,476,260.45
- Average order value: GBP 510.92

Country Performance:
- United Kingdom revenue: GBP 17,410,196.12
- UK revenue contribution: approximately 85.03%

Customer Segmentation:
- Champions: 1,289 customers
- Champions revenue contribution: approximately 68.03%
- Total behavioural segments: 8

Machine Learning:
- KMeans clustering: 4 clusters
- High-value cluster: 1,196 customers
- High-value cluster revenue: GBP 12,834,470.93
- High-value cluster contribution: approximately 73.87%

Important:
Revenue represents gross positive sales, not profit or
return-adjusted net revenue. Currency is GBP.
"""


# --------------------------------------------------
# 3. GEMINI RESPONSE FUNCTION
# --------------------------------------------------

def get_gemini_response(
    question,
    dashboard_context=None,
    conversation_history=None,
    analytics_context=None
):

    if client is None:
        return (
            "Gemini API key was not found. "
            "Please configure GEMINI_API_KEY in your .env file "
             "or Streamlit Cloud Secrets."
        )

    # Convert dashboard data into readable JSON
    dashboard_data = json.dumps(
        dashboard_context or {},
        indent=2,
        default=str
    )

    # Convert Python analytics into readable JSON
    analytics_data = json.dumps(
        analytics_context or {},
        indent=2,
        default=str
    )

    # Prepare previous conversation
    history_text = ""

    if conversation_history:
        for message in conversation_history:
            role = message.get("role", "user")
            content = message.get("content", "")

            history_text += (
                f"\n{role.upper()}: {content}\n"
            )

    # --------------------------------------------------
    # 4. BUILD GEMINI PROMPT
    # --------------------------------------------------

    prompt = f"""
You are an AI-powered Business Intelligence Analyst.

Your responsibility is to analyse business data and explain
findings clearly using the information provided below.

PROJECT BUSINESS CONTEXT:
{BUSINESS_CONTEXT}


CURRENT DASHBOARD CONTEXT:
{dashboard_data}


DYNAMIC PYTHON ANALYTICS RESULTS:
{analytics_data}


PREVIOUS CONVERSATION:
{history_text}


LATEST USER QUESTION:
{question}


INSTRUCTIONS:

1. Use the supplied project data and Python analytics
   results to answer questions.

2. Python-calculated analytics results should be treated
   as the source of truth for the metrics they contain.

3. Prioritise current dashboard data when answering
   questions about the currently selected dashboard filters.

4. Distinguish filtered dashboard sales metrics from
   full historical customer segmentation and clustering.

5. The analytics results contain limited top-ranked
   records, not necessarily the complete dataset.
   Never claim that a top-10 or top-15 list contains
   every country or segment.

6. Never invent figures, counts, percentages, trends,
   customer details, or analytical results.

7. Revenue is not profit.
   Never describe customers, products, countries, or
   clusters as profitable or most profitable unless
   actual profit data is provided.
   Use terms such as high-revenue or revenue-generating.

8. Do not assume customer demographics, business costs,
   profit margins, or logistics information that is
   not available in the dataset.

9. Explain limitations when the requested information
   is unavailable.

10. When comparing repeat customer rates, consider the
    number of customers in each country. Avoid making
    strong conclusions from small sample sizes.

11. Use previous conversation messages to understand
    follow-up questions and references.

12. Separate actual findings from recommendations.
    Clearly identify recommendations as suggestions.

13. Explain technical and business findings in
    straightforward language.

14. Use GBP when discussing revenue.

15. Do not claim that a recommendation has already
    produced an improvement unless supporting data
    is provided.

Answer the latest user question directly.
"""

    # --------------------------------------------------
    # 5. CALL GEMINI API
    # --------------------------------------------------

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        if response.text:
            return response.text

        return "Gemini returned an empty response. Please try again."

    except Exception as error:
        return f"Gemini API error: {error}"
