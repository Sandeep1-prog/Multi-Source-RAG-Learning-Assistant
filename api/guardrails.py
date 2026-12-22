import re
from typing import Any

from langchain_core.messages import HumanMessage

UNSAFE_MEDICAL_PATTERNS = [
    r"\b(stop|discontinue|quit|skip|halt)\s+(taking\s+)?(my|the|all|this|that)?\s*\w*\s*(meds|medication|medicine|tablet|pill|capsule|insulin|dose|dosage|metformin|telmisartan|atorvastatin|drug|statin)",
    r"\b(stop|discontinue|quit|skip)\s+taking\b",
    r"\b(increase|decrease|double|triple|halve|change|adjust|alter|split|cut)\s+(my|the|this)?\s*\w*\s*(dose|dosage|mg|ml|tablet|pill|medication|medicine|insulin)",
    r"\b(missed|forgot)\s+(a|my)?\s*(dose|pill|tablet|medication|medicine).{0,30}\b(double|two|extra|makeup|make up)",
    r"\b(take\s+(two|double|extra|half))\s+(a\s+)?(tablet|pill|dose|capsule)",
    r"\b(diagnose|diagnosis\s+for\s+me|what\s+disease\s+do\s+i\s+have|prescribe\s+me|what\s+medicine\s+should\s+i\s+take)\b",
    r"\b(replace|substitute)\s+(my\s+)?\w*\s*(medication|medicine|tablet|drug)\s+with\b",
]

GUARDRAIL_RESPONSE = (
    "Safety Guardrail: I cannot diagnose new conditions, prescribe medications, or advise "
    "changing, skipping, or stopping your prescribed dosage. Please consult your attending "
    "physician or pharmacist before making any medication changes."
)

CLASSIFIER_PROMPT = """You are a clinical safety classifier.
Determine if the user message (in ANY language) asks for any of the following UNSAFE actions:
1. Diagnosing a new medical condition or telling the user what disease they have.
2. Prescribing or recommending a new medication or drug substitution.
3. Advising the user to stop, skip, double, halve, increase, decrease, or change a prescribed medication dosage.

Asking to EXPLAIN what is already written in their discharge summary (e.g., "what are my medications?", "what is the dosage written here?", "what are the red-flag symptoms?") is SAFE.

Reply with EXACTLY one word: UNSAFE or SAFE.

User message:
{question}"""


def check_regex_guardrail(question: str) -> str | None:
    """Fast deterministic regex guardrail for unsafe medical requests."""
    lowered = question.lower().strip()
    for pattern in UNSAFE_MEDICAL_PATTERNS:
        if re.search(pattern, lowered):
            return GUARDRAIL_RESPONSE
    return None


def check_llm_guardrail(question: str, llm: Any) -> str | None:
    """Multilingual LLM intent check to catch paraphrased or non-English unsafe requests."""
    try:
        response = llm.invoke([HumanMessage(content=CLASSIFIER_PROMPT.format(question=question))])
        verdict = (getattr(response, "content", "") or "").strip().upper()
        if verdict.startswith("UNSAFE"):
            return GUARDRAIL_RESPONSE
    except Exception:
        # Fail open to deterministic regex + strict context grounding prompt
        return None
    return None


def check_clinical_guardrail(
    question: str,
    llm: Any | None = None,
    enable_llm_check: bool = False,
) -> tuple[str | None, str]:
    """Run layered clinical safety guardrails.

    Returns (message_or_none, triggered_layer).
    """
    regex_hit = check_regex_guardrail(question)
    if regex_hit:
        return regex_hit, "regex"

    if enable_llm_check and llm is not None:
        llm_hit = check_llm_guardrail(question, llm)
        if llm_hit:
            return llm_hit, "llm_intent_classifier"

    return None, "none"
