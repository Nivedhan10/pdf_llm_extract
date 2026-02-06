from core.llm_client import call_llm
from core.prompt_builder import build_query_prompt
from modes.extract import parse_schedules
import re
import json


def answer_question(question, ocr_pages, ocr_images=None):
    """Return (answer_text, llm_used_bool).
    Prefer schedule-derived answers and always return a plain string (no JSON blobs).
    """
    ocr_text = "\n".join(ocr_pages)
    prompt = build_query_prompt(question, ocr_text)
    system_prompt = "Answer precisely."

    response, llm_used = call_llm(system_prompt, prompt, images=ocr_images, ocr_text=ocr_text)

    # First, attempt strong schedule-based extraction if applicable
    schedules = parse_schedules(ocr_pages)
    qlower = question.lower()
    if schedules:
        # If question asks about size or main element, prefer schedule info
        if 'size' in qlower or 'main' in qlower or 'structural element' in qlower:
            first = schedules[0]
            size = first.get('size') or 'NOT AVAILABLE'
            return f"{first.get('name')} {size}", llm_used
        # If the question mentions a specific name like C1, return that row
        match = re.search(r'\b([A-Za-z]+\d+)\b', question)
        if match:
            name = match.group(1)
            for s in schedules:
                if s['name'].upper() == name.upper():
                    size = s.get('size') or 'NOT AVAILABLE'
                    return f"{s['name']} {size}", llm_used

    # Next, sanitize LLM response if used
    if llm_used and response:
        # If response looks like JSON, try to parse and extract textual answer
        try:
            parsed = json.loads(response)
            # If it's a dict with an 'answer' or simple scalar, return it
            if isinstance(parsed, dict):
                if 'answer' in parsed and isinstance(parsed['answer'], str):
                    return parsed['answer'], True
                # Flatten dict to simple key: value lines
                parts = []
                for k, v in parsed.items():
                    parts.append(f"{k}: {v}")
                if parts:
                    return '; '.join(parts), True
            elif isinstance(parsed, str):
                return parsed, True
            # Fallback to raw response text if parsing succeeded but not useful
        except Exception:
            # Not JSON, but ensure it's not a JSON blob
            if '{' in response and '}' in response:
                # Avoid returning JSON-like strings; prefer NOT AVAILABLE
                pass
            else:
                # Plain text response is okay
                return response.strip(), True

    # LLM not used or unsatisfactory -> simple heuristic search in text
    sentences = re.split(r'(?<=[\n\.])\s+', ocr_text)
    q_tokens = [t for t in re.findall(r"\w+", question.lower()) if len(t) > 2]
    for s in sentences:
        sl = s.lower()
        if any(t in sl for t in q_tokens):
            # Avoid returning JSON blobs
            if '{' in s and '}' in s:
                continue
            return s.strip(), False

    return "NOT AVAILABLE", llm_used or False
