
from app.ai_assistant import get_gemini_response

question = """
Our Champions segment has 1,289 customers and contributes
68.03% of identified-customer revenue.

Explain what this tells us about the business.
What actions should the business take to retain these customers?
"""

answer = get_gemini_response(question)

print("\n===== AI BUSINESS ANALYST =====\n")
print(answer)
