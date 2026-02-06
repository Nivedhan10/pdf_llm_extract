import json

def build_extraction_prompt(schema_json, ocr_text, filename):
    return f"""
You are an expert AI trained to analyze civil, structural, and architectural drawings.

Your task is to extract structured information ONLY from the provided document text and
populate the given JSON schema.

==============================
CRITICAL RULES (MUST FOLLOW)
==============================

1. Extract ONLY information that is explicitly present in the document text.
2. NEVER guess, assume, calculate, or infer values.
3. If a value is not clearly present, set it to null.
4. Do NOT add extra keys or remove keys from the schema.
5. Preserve the schema structure exactly.
6. Use strings exactly as they appear in the document (including units).
7. Return ONLY valid JSON.
8. No explanations, no markdown, no comments.
9. Output MUST start with '{{' and end with '}}'.

==============================
DOMAIN UNDERSTANDING
==============================

The document may describe one or more of the following (or similar):
- Columns
- Footings
- Beams
- Slabs
- Lift pits
- Foundations
- Any structural or architectural component

The document may include:
- Layout drawings
- Schedules (tables)
- Section views
- Reinforcement details
- Notes
- Dimensions
- Rod sizes, spacing, counts

The schema already defines WHAT needs to be extracted.
Your job is ONLY to map document text → schema fields.

==============================
COUNT EXTRACTION RULES
==============================

If the document lists types (example: C1, C2, F1, F2, B1):
- total_types = number of unique types
- per_type = count of occurrences if explicitly stated
If counts are NOT mentioned, set counts to null.

==============================
MEASUREMENT RULES
==============================

- Dimensions such as length, width, depth, diameter must be copied exactly.
- Do NOT convert units.
- If taper/slope is mentioned, set is_taper_found = true.
- If flat footing/flat slab is mentioned, set is_taper_found = false.
- If taper height is NOT explicitly stated, set it to null.

==============================
REINFORCEMENT RULES
==============================

- Extract rod size, spacing, length, number ONLY if explicitly present.
- Reinforcement MUST be split into separate fields: `size` (e.g., Y10), `spacing` (e.g., 4" C/C), and `count` if present.
- If reinforcement is mentioned generally but details are missing, set `size`, `spacing`, and `count` to null.
- Maintain separation between main rods and distributor/ring rods if schema supports it.

==============================
FOOTING-SPECIFIC RULES
==============================

When the document is a footing schedule or footing layout, follow these explicit mappings:
- Plan dimensions: extract `length` and `width` (use exact strings as found) and place them under each footing entity as `plan": {{ "length": ..., "width": ... }}`.
- Depth values: map any D1, D2 or similar depth labels to `footing_mat_height`: store as an object `{{ "D1": ..., "D2": ... }}`. If only a single D is present, still place it as `footing_mat_height": {{ "D1": <value>, "D2": null }}`.
- Shape classification: set an explicit `shape` field on the footing entity with value `"sloped"` or `"flat"` (or null if not explicit).
- PCC thickness: extract PCC thickness (e.g., 4" THK. P.C.C.) into `global.pcc_height` (use exact string; null if not present).
- Reinforcement: split reinforcement into `size` and `spacing` fields under each entity (or sub-objects such as `main` and `distributor` when present).

Always follow the CRITICAL RULES above: do not infer or compute values—copy exact strings and set null where absent.

==============================
GLOBAL RULES
==============================

- Global values apply to the whole document (e.g., PCC height, depth below plinth).
- Extract only if clearly present in notes or sections.

Schema:
{json.dumps(schema_json, indent=2)}

PDF Name:
{filename}

Document Text:
{ocr_text}
"""

def build_query_prompt(question, ocr_text):
    return f"""
Answer strictly from the document text.
If unavailable, say NOT AVAILABLE.

Document:
{ocr_text}

Question:
{question}
"""
