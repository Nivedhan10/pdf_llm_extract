import requests
import json
import base64
from config import DEMO_MODE, GEMINI_API_KEY, GEMINI_ENDPOINT, CLAUDE_API_KEY, CLAUDE_ENDPOINT, LLM_PREFERENCE

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3:8b"


def _extract_from_event(obj):
    # Extract the textual payload from a single event object
    if not isinstance(obj, dict):
        return None, obj
    if "response" in obj and isinstance(obj["response"], str):
        return obj.get("done", False), obj["response"]
    if "text" in obj and isinstance(obj["text"], str):
        return obj.get("done", False), obj["text"]
    if "content" in obj and isinstance(obj["content"], str):
        return obj.get("done", False), obj["content"]
    # choices / results handling
    if "results" in obj and isinstance(obj["results"], list) and obj["results"]:
        r = obj["results"][0]
        if isinstance(r, dict):
            return obj.get("done", False), r.get("content") or r.get("text")
        elif isinstance(r, str):
            return obj.get("done", False), r
    if "choices" in obj and isinstance(obj["choices"], list) and obj["choices"]:
        c = obj["choices"][0]
        if isinstance(c, dict):
            return obj.get("done", False), c.get("text") or c.get("message")
        elif isinstance(c, str):
            return obj.get("done", False), c
    # Gemini-style responses
    if "candidates" in obj and isinstance(obj["candidates"], list) and obj["candidates"]:
        cand = obj["candidates"][0]
        if isinstance(cand, dict):
            return obj.get("done", False), cand.get("content") or cand.get("output") or cand.get("text")
    return obj.get("done", False), None


def _call_gemini_vision(final_prompt, images, ocr_text):
    """Fixed Gemini 3 Vision implementation for 2026."""
    import re
    
    if not GEMINI_API_KEY:
        raise RuntimeError("Gemini API key not present")

    # 1. USE GEMINI 3 AND V1BETA ENDPOINT
    MODEL_NAME = "gemini-3-pro-preview" 
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_NAME}:generateContent?key={GEMINI_API_KEY}"
    
    # 2. SEPARATE SYSTEM INSTRUCTION FROM USER CONTENT
    system_instruction = {
        "parts": [{"text": "You are an expert structural engineering assistant. You MUST respond with STRICT valid JSON only. Never infer values; use null if missing."}]
    }

    # 3. BUILD MULTIMODAL USER CONTENT
    user_parts = []
    
    # Add Text Prompt first
    user_parts.append({"text": f"{final_prompt}\n\nOCR Context:\n{ocr_text or 'No OCR text available'}"})
    
    # Add Images as inline data
    if images:
        for b in images:
            if b:
                user_parts.append({
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": base64.b64encode(b).decode('utf-8')
                    }
                })

    # 4. CONSTRUCT FINAL PAYLOAD WITH JSON MODE
    payload = {
        "contents": [{"role": "user", "parts": user_parts}],
        "systemInstruction": system_instruction,
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json"  # Native JSON enforcement
        }
    }

    resp = requests.post(url, json=payload, timeout=120)
    
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API Error {resp.status_code}: {resp.text}")
    
    data = resp.json()
    print(f"[DEBUG] Gemini response: {json.dumps(data, indent=2)[:1000]}")
    
    # Extract text from the new response format
    try:
        text = data['candidates'][0]['content']['parts'][0]['text']
        print(f"[DEBUG] Gemini raw text: {text[:500]}")
        return text.strip()
    except (KeyError, IndexError):
        return json.dumps(data)


def _call_claude_vision(final_prompt, images, ocr_text):
    """Attempt to call Anthropic Claude multimodal endpoint (best-effort implementation).
    Requires CLAUDE_API_KEY and CLAUDE_ENDPOINT.
    """
    if not CLAUDE_API_KEY or not CLAUDE_ENDPOINT:
        raise RuntimeError("Claude configuration not present")

    url = CLAUDE_ENDPOINT.rstrip('/') + '/v1/complete'
    headers = {
        'x-api-key': CLAUDE_API_KEY,
        'Content-Type': 'application/json'
    }

    # Send prompt and include OCR text; images are embedded as base64 strings in the user message
    img_parts = []
    if images:
        for i, b in enumerate(images):
            if not b:
                continue
            img_parts.append(f"[Image_{i} (base64)]: {base64.b64encode(b).decode('ascii')}")

    full_user = final_prompt + "\nOCR_TEXT:\n" + (ocr_text or "") + "\n" + ("\n".join(img_parts) if img_parts else "")

    payload = {
        'model': 'claude-3.5-sonnet',
        'prompt': full_user,
        'max_tokens_to_sample': 2000,
        'temperature': 0
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"Claude error {resp.status_code}: {resp.text}")
    data = resp.json()
    # Attempt to extract text
    if isinstance(data, dict):
        # Look for top-level 'completion' or 'output' keys
        if 'completion' in data:
            return data['completion']
        if 'output' in data:
            return data['output']
    return json.dumps(data)


def call_llm(system_prompt, user_prompt, images=None, ocr_text=None):
    """
    Unified LLM call.

    - If images are provided and a configured vision LLM is available, prefer it (Gemini -> Claude).
    - Otherwise fall back to local Ollama text-only client (existing behavior).
    - Preserves DEMO_MODE behavior.
    - Enforces strict JSON-only by prepending explicit instruction to the prompt.

    Returns (response_text, llm_used_bool)
    """
    if DEMO_MODE:
        return (None, False)

    enforce_json = (
        "You are an assistant that MUST respond with STRICT valid JSON only."
        " Do not include any explanations, annotations, or markdown. Return only JSON."
        " If a field is missing, use null or the string \"unknown\" as appropriate."
    )

    final_prompt = f"{enforce_json}\n\nSYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}"

    # If images present, try vision LLMs according to preference
    if images:
        print(f"[DEBUG] Images provided: {len(images)} pages")
        print(f"[DEBUG] LLM_PREFERENCE: {LLM_PREFERENCE}")
        print(f"[DEBUG] GEMINI_API_KEY present: {bool(GEMINI_API_KEY)}")
        # Prefer Gemini if configured (GEMINI_API_KEY is enough - we derive the endpoint)
        try:
            if LLM_PREFERENCE in ('auto', 'gemini') and GEMINI_API_KEY:
                print("[DEBUG] Attempting Gemini Vision...")
                text = _call_gemini_vision(final_prompt, images, ocr_text)
                return (text, True)
        except Exception as e:
            print(f"[DEBUG] Gemini error: {e}")
            # fall through and try Claude
            pass
        try:
            if LLM_PREFERENCE in ('auto', 'claude') and CLAUDE_API_KEY and CLAUDE_ENDPOINT:
                text = _call_claude_vision(final_prompt, images, ocr_text)
                return (text, True)
        except Exception as e:
            pass
        # If no vision model available, fall back to text-only path

    # Text-only fallback: use local Ollama as before
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": final_prompt + ("\n\nOCR_TEXT:\n" + (ocr_text or "") if ocr_text else ""),
        "max_tokens": 2048,
        "temperature": 0,
        "stream": True
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=60)
        if resp.status_code != 200:
            # Non-OK response
            return (f"LLM_ERROR: status {resp.status_code} - {resp.text}", False)

        assembled = []
        done = False

        # Try to iterate over lines (NDJSON / streaming events)
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            # Some servers return lines that are plain JSON objects
            try:
                obj = json.loads(raw_line)
            except Exception:
                # Not JSON per-line; may be a large JSON at the end
                # Try to parse the whole body as JSON and extract
                try:
                    data = resp.json()
                    # Extract textual content from known keys
                    done_flag, text_piece = _extract_from_event(data)
                    if text_piece:
                        assembled.append(text_piece)
                    if done_flag:
                        done = True
                    break
                except Exception:
                    # Fallback: append raw_line text
                    assembled.append(raw_line)
                    continue

            # If we have a JSON object, extract text
            done_flag, piece = _extract_from_event(obj)
            if piece:
                assembled.append(piece)
            if done_flag:
                done = True
                break

        # If nothing was collected, fall back to reading entire body
        if not assembled:
            try:
                data = resp.json()
                done_flag, text_piece = _extract_from_event(data)
                if text_piece:
                    assembled.append(text_piece)
            except Exception:
                assembled.append(resp.text)

        text = "".join(assembled)
        return (text, True)

    except Exception as e:
        return (f"LLM_ERROR: {str(e)}", False)
