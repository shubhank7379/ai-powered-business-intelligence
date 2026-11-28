
import os
import json
import time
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


You are a specialized Business Intelligence Analyst for an Online Retail Analytics Platform.

YOUR TASK:
Answer the LATEST USER QUESTION using the supplied business data.

========================
AVAILABLE DATA
========================

BUSINESS CONTEXT:
{BUSINESS_CONTEXT}

CURRENT DASHBOARD DATA:
{dashboard_data}

PYTHON ANALYTICS RESULTS:
{analytics_data}

PREVIOUS CONVERSATION:
{history_text}

LATEST USER QUESTION:
{question}

========================
STRICT ANALYSIS RULES
========================

1. ANSWER ONLY THE LATEST QUESTION
- Identify exactly what the user is asking.
- Provide only the information required to answer it.
- Do not introduce unrelated metrics, segments, clusters, countries or KPIs.
- Do not repeat information unnecessarily.
- Do not answer previous questions again unless explicitly requested.

2. USE DATA AS EVIDENCE
- Use the current dashboard and analytics results as the primary sources.
- Use BUSINESS CONTEXT only for relevant background or definitions.
- Current filtered dashboard data takes priority over historical static figures.
- Never invent numbers, percentages, comparisons or customer counts.
- Never treat a missing value as zero.
- If the required information is unavailable, say:
  "The available dataset does not contain enough information to answer this question."


3. EXPLAIN ONLY WHAT THE DATA SUPPORTS

- Distinguish actual findings from possible explanations.
- Never claim that a particular event caused a revenue change without evidence.
- Do not confuse statistical anomalies with month-over-month growth.
- Do not confuse RFM segments with KMeans clusters.
- Revenue means gross positive sales, not profit.


STRICT ANOMALY DETECTION RULES:
- The anomaly detection system calculates its baseline using the median revenue of the previous three months.
- The current month's revenue is compared against this three-month rolling median.
- The Baseline field supplied in PYTHON ANALYTICS RESULTS is the authoritative baseline.
- Always use the supplied Baseline value when explaining an anomaly.
- Never assume the baseline is the previous month's revenue.
- Never recalculate or estimate the baseline independently.
- Explain that the deviation percentage represents the difference between actual revenue and the three-month median baseline.
- If the baseline is unavailable, report the actual revenue and deviation percentage without inventing a baseline.
- Do not invent explanations for anomalies. If the business cause is unknown, state that the available data does not establish it.



4. STRICTLY MINIMIZE ANSWERS

- Answer the user's question directly in the first sentence.
- Include only the exact metrics required to answer the question.
- Do not add comparisons unless the user asks for a comparison.
- Do not add customer segments, clusters, countries, or KPIs unrelated to the question.
- Do not add recommendations unless explicitly requested.
- Do not add generic business advice.
- Do not include separate sections such as Key Findings, Recommendations, Analytical Context, or Analytical Notes unless requested.
- Do not repeat revenue figures or explanations.
- Do not add information simply because it is available in the context.

DEFAULT ANSWER LENGTH:
- Simple numerical question: maximum 2 sentences.
- Business comparison: maximum 3 sentences.
- Why or how question: maximum 4 sentences.
- Detailed analysis: provide additional detail only when explicitly requested.

OUT-OF-SCOPE QUESTIONS:
Respond with exactly:
"I can only answer questions related to the business data and analytics available in this dashboard."


5. QUESTION-SPECIFIC ANSWERS
- Revenue questions: provide relevant revenue figures.
- Customer questions: provide relevant customer counts or segments.
- Country questions: provide relevant country comparisons.
- Product questions: use product data only if available.
- Anomaly questions: report the actual revenue and anomaly percentage.
- Mention the statistical baseline only when an explicit baseline value is supplied.
- Never substitute a previous month's revenue for the statistical baseline.
- Do not invent explanations for anomalies.
- Comparison questions: compare only the requested items.
- Why questions: explain the observed evidence and clearly state when the cause is unknown.

6. HANDLE UNRELATED QUESTIONS
If the latest question is unrelated to online retail business analytics, respond exactly:
"I can only answer questions related to the business data and analytics available in this dashboard."

7. USE CONVERSATION HISTORY CAREFULLY
- Use previous messages only to understand follow-up questions.
- Never treat previous AI-generated answers as verified data.
- Always verify factual claims against the current supplied data.
- The latest question has priority.

========================
RESPONSE FORMAT
========================

Simple question: 1-2 sentences.

Comparison question: concise comparison with relevant figures.

Analytical question: relevant findings and a brief interpretation.

Detailed analysis: use headings and bullet points only when requested.

FINAL CHECK BEFORE RESPONDING:
- Did I answer the exact question?
- Is every number supported by the supplied data?
- Did I include unrelated information?
- Did I invent a cause or recommendation?

Remove anything unnecessary before returning the answer.

PRIORITY:
DATA ACCURACY > QUESTION RELEVANCE > CONCISENESS.
"""




    # --------------------------------------------------
    # 5. CALL GEMINI API WITH AUTOMATIC RETRIES
    # --------------------------------------------------

    MAX_RETRIES = 3
    RETRY_DELAYS = [2, 4]

    for attempt in range(MAX_RETRIES):

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={
                    "temperature": 0.2,
                    "max_output_tokens": 600
                }
            )

            if response.text:
                return response.text

            return "Gemini returned an empty response. Please try again."

        except Exception as error:

            error_message = str(error).upper()

            retryable_errors = [
                "429",
                "500",
                "502",
                "503",
                "504",
                "UNAVAILABLE",
                "RESOURCE_EXHAUSTED",
                "INTERNAL"
            ]

            should_retry = any(
                error_code in error_message
                for error_code in retryable_errors
            )

            if should_retry and attempt < MAX_RETRIES - 1:

                wait_time = RETRY_DELAYS[attempt]

                print(
                    f"Gemini API temporarily unavailable. "
                    f"Retrying in {wait_time} seconds... "
                    f"(Attempt {attempt + 1}/{MAX_RETRIES})"
                )

                time.sleep(wait_time)

            else:
                return f"Gemini API error: {error}"
