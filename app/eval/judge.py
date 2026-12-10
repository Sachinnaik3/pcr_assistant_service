import time
import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from app.config import settings


ANSWER_SYSTEM_PROMPT = (
    "You are a Technical Project Assistant. Answer strictly using the provided <context> sources.\n"
    "Rules:\n"
    "1. Rely ONLY on facts explicitly stated in <context>. Do not guess or invent details.\n"
    "2. Cite every claim inline using [Document Title — Section Heading].\n"
    "3. If the context does not contain the answer, explicitly state that the documentation does not contain this information."
)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict RAG evaluation judge. Grade the Generated Answer against the "
    "Retrieved Context and Golden Reference Answer."
)

# Ordered fallback list when a primary model experiences 503/429 demand spikes
FALLBACK_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
]


class Stage4JudgeVerdict(BaseModel):
    context_precision: int = Field(
        ge=1, le=5,
        description="1-5: Fraction of retrieved <context> sources that were actually useful vs. noise (5 = all useful).",
    )
    faithfulness: int = Field(
        ge=1, le=5,
        description="1-5: Are ALL claims in the answer strictly grounded in <context> without hallucination? (5 = 100% grounded).",
    )
    correctness: int = Field(
        ge=1, le=5,
        description="1-5: How accurately does the answer match the Golden Reference Answer (including proper refusal if unanswerable)?",
    )
    has_citations: bool = Field(
        description="True if inline [Title — Section] citations are present, or if the model properly refused an unanswerable question."
    )
    reasoning: str = Field(description="One concise sentence explaining the scores.")


def _call_gemini_with_fallback(client: genai.Client, contents: str, config: types.GenerateContentConfig) -> str:
    """Tries primary model, then fails over to lighter high-availability Gemini models on 503/429."""
    candidates = list(dict.fromkeys([settings.vlm_model, *FALLBACK_GEMINI_MODELS]))
    last_exc: Exception | None = None

    for model_name in candidates:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                return (resp.text or "").strip()
            except APIError as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                if code in (429, 500, 503, 504):
                    if attempt == 0:
                        time.sleep(2)
                        continue
                    print(f"[Eval Fallback] Model '{model_name}' unavailable ({code}), switching to next model...")
                    break
                raise
    raise last_exc  # type: ignore[misc]


def generate_answer(client: genai.Client, query: str, formatted_context: str) -> str:
    prompt = f"<context>\n{formatted_context}\n</context>\n\nUser Question: {query}"
    try:
        return _call_gemini_with_fallback(
            client=client,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=ANSWER_SYSTEM_PROMPT, temperature=0.1),
        )
    except APIError:
        if not settings.openrouter_api_key:
            raise
        r = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
            json={
                "model": settings.openrouter_vlm_model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=60.0,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def judge_generation(
    client: genai.Client,
    query: str,
    formatted_context: str,
    ground_truth: str,
    generated_answer: str,
) -> Stage4JudgeVerdict:
    judge_prompt = (
        f"QUESTION:\n{query}\n\n"
        f"GOLDEN ANSWER:\n{ground_truth}\n\n"
        f"RETRIEVED CONTEXT:\n{formatted_context}\n\n"
        f"GENERATED ANSWER:\n{generated_answer}"
    )
    try:
        raw_json = _call_gemini_with_fallback(
            client=client,
            contents=judge_prompt,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=Stage4JudgeVerdict,
                temperature=0.0,
            ),
        )
        return Stage4JudgeVerdict.model_validate_json(raw_json)
    except APIError:
        if not settings.openrouter_api_key:
            raise
        schema_hint = (
            '\nReturn JSON: {"context_precision": int, "faithfulness": int, '
            '"correctness": int, "has_citations": bool, "reasoning": str}'
        )
        r = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
            json={
                "model": settings.openrouter_vlm_model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT + schema_hint},
                    {"role": "user", "content": judge_prompt},
                ],
            },
            timeout=60.0,
        )
        r.raise_for_status()
        return Stage4JudgeVerdict.model_validate_json(r.json()["choices"][0]["message"]["content"])
