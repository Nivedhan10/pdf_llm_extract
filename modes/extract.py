import json
import re
from core.llm_client import call_llm
from core.prompt_builder import build_extraction_prompt


# Schema utilities: create skeletons and apply defaults (no heuristics or parsing here)

def _create_skeleton(node):
    """Create a skeleton matching `node` shape: dict->keys, list->[], scalar->None."""
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if isinstance(v, dict):
                out[k] = _create_skeleton(v)
            elif isinstance(v, list):
                out[k] = []
            else:
                out[k] = None
        return out
    elif isinstance(node, list):
        return []
    else:
        return None


def _apply_schema_defaults(schema_node, parsed_node):
    """Ensure parsed_node has the same top-level keys/types as schema_node. Mutates parsed_node."""
    if not isinstance(schema_node, dict):
        return parsed_node
    if parsed_node is None or not isinstance(parsed_node, dict):
        return _create_skeleton(schema_node)
    for k, v in schema_node.items():
        if k not in parsed_node:
            if isinstance(v, dict):
                parsed_node[k] = _create_skeleton(v)
            elif isinstance(v, list):
                parsed_node[k] = []
            else:
                parsed_node[k] = None
        else:
            if isinstance(v, dict):
                if not isinstance(parsed_node[k], dict):
                    parsed_node[k] = _create_skeleton(v)
                else:
                    _apply_schema_defaults(v, parsed_node[k])
            elif isinstance(v, list):
                if not isinstance(parsed_node[k], list):
                    parsed_node[k] = []
            else:
                if parsed_node[k] == "" or parsed_node[k] is None:
                    parsed_node[k] = None
    return parsed_node


def parse_schedules(ocr_pages):
    """Parse schedule tables from OCR pages. Returns list of entries [{'name':..., 'size':..., 'row':..., 'line_idx': idx}, ...]"""
    lines = []
    for p in ocr_pages:
        lines.extend([l.rstrip() for l in p.splitlines()])

    schedules = []

    # Find indices with SCHEDULE keyword
    idxs = [i for i, l in enumerate(lines) if l and 'SCHEDULE' in l.upper()]
    # Also consider 'COLUMN SCHEDULE' or generic schedules.
    for idx in idxs:
        # Look ahead for header lines containing NAME and SIZE or S.NO
        header_idx = None
        for j in range(idx, min(idx + 6, len(lines))):
            h = (lines[j] or '').upper()
            if ('NAME' in h and 'SIZE' in h) or 'S.NO' in h or ('NAME' in h and 'S' in h):
                header_idx = j
                break
        # If header found, parse the block intelligently by grouping related lines
        start = header_idx + 1 if header_idx is not None else idx + 1
        if header_idx is not None:
            k = start
            size_pat = re.compile(r"(\d+\s*'\s*\d+\"\s*X\s*\d+\s*'\s*\d+\"|\d+\s*'\s*\d+\"\s*X\s*\d+\s*'\s*\d+\"|\d+\s*'\s*\d+\"|\d+\"|\d+\.?\d*\s*(?:mm|cm|m)\b)", flags=re.IGNORECASE)
            blocks = []
            while k < len(lines):
                ln = (lines[k] or '').strip()
                if not ln:
                    break
                if ln.upper().startswith(('NOTE', 'REFER', 'LAYOUT', 'SECTION', 'TOTAL', 'PLAN')):
                    break

                # If this line is a serial+name row, start a new block
                m_name = re.match(r'^\s*(\d+)\.?\s*([A-Za-z]+\d+[A-Za-z0-9\-]*)\b\s*(.*)$', ln)
                if m_name:
                    schedule_no = m_name.group(1).strip()
                    name = m_name.group(2)
                    details = [ln]
                    j = k + 1
                    while j < len(lines):
                        nxt = (lines[j] or '').strip()
                        if not nxt:
                            break
                        # stop if next serial found or new section
                        if re.match(r'^\s*(\d+)\.?\s*([A-Za-z]+\d+)\b', nxt):
                            break
                        if nxt.upper().startswith(('NOTE', 'REFER', 'LAYOUT', 'SECTION', 'TOTAL', 'PLAN')):
                            break
                        details.append(nxt)
                        j += 1
                    # find size in nearby lines (prefer before k or within details)
                    size = None
                    for back in range(1, 4):
                        if k - back >= 0:
                            msize = size_pat.search(lines[k - back] or '')
                            if msize:
                                size = msize.group(0).strip()
                                break
                    if not size:
                        # check details
                        for d in details:
                            msize = size_pat.search(d)
                            if msize:
                                size = msize.group(0).strip()
                                break
                    # reinforcement: find Y patterns in details
                    reinfs = []
                    for d in details:
                        for m in re.findall(r"\b[Yy]\s*\d+\b(?:\s*@\s*\d+\"?)?", d):
                            reinfs.append(m.strip())
                    blocks.append({'name': name, 'schedule_no': schedule_no, 'size': size, 'row': ln, 'line_idx': k, 'reinforcement': reinfs or None})
                    k = j
                    continue

                # If line contains size and next line has name, handle pairing
                m_size = size_pat.search(ln)
                next_line = lines[k + 1] if k + 1 < len(lines) else ''
                m_next = re.match(r'^\s*(\d+)\.?\s*([A-Za-z]+\d+[A-Za-z0-9\-]*)\b\s*(.*)$', next_line or '')
                if m_size and m_next:
                    schedule_no = m_next.group(1).strip() if m_next.group(1) else None
                    name = m_next.group(2)
                    size = m_size.group(0).strip()
                    # find reinfs in current and next line
                    reinfs = re.findall(r"\b[Yy]\s*\d+\b(?:\s*@\s*\d+\"?)?", ln + ' ' + next_line)
                    blocks.append({'name': name, 'schedule_no': schedule_no, 'size': size, 'row': next_line.strip(), 'line_idx': k + 1, 'reinforcement': reinfs or None})
                    k += 2
                    continue

                k += 1

            # convert blocks to schedules entries
            for b in blocks:
                schedules.append({
                    'name': b['name'],
                    'size': b.get('size'),
                    'row': b['row'],
                    'line_idx': b.get('line_idx'),
                    'schedule_no': b.get('schedule_no'),
                    'reinforcement': b.get('reinforcement')
                })
        else:
            # No header - fallback loose scan
            for k, ln in enumerate(lines):
                if not ln or ln.strip() == '':
                    continue
                # Case A: size on this line, name on next line (common in some OCR outputs)
                size_pat = re.compile(r"(\d+\s*'\s*\d+\"\s*X\s*\d+\s*'\s*\d+\"|\d+\s*'\s*\d+\"\s*X\s*\d+\s*'\s*\d+\"|\d+\s*'\s*\d+\"|\d+\"|\d+\.?\d*\s*(?:mm|cm|m)\b)", flags=re.IGNORECASE)
                m_size = size_pat.search(ln)
                next_line = lines[k+1] if k+1 < len(lines) else ''
                m_next = re.match(r'^\s*(\d+\.?\s*)?([A-Za-z]+\d+[A-Za-z0-9\-]*)\b\s*(.*)$', next_line or '')
                if m_size and m_next:
                    name = m_next.group(2)
                    size = m_size.group(0).strip()
                    row = next_line.strip()
                    schedules.append({
                        'name': name,
                        'size': size,
                        'row': row,
                        'line_idx': k+1
                    })
                    continue

                # Case B: name and size on same line
                m = re.match(r'^\s*(\d+\.?\s*)?([A-Za-z]+\d+[A-Za-z0-9\-]*)\b\s*(.*)$', ln)
                if m:
                    name = m.group(2)
                    rest = m.group(3).strip()
                    size = None
                    if rest:
                        size_match = re.search(r"(\d+\s*'\s*\d+\"|\d+\s*X\s*\d+\s*'\s*\d+\"|\d+\"|\d+\.?\d*\s*(?:mm|cm|m)\b)", rest, flags=re.IGNORECASE)
                        if size_match:
                            size = size_match.group(0).strip()
                    # Only accept if a size was explicitly found
                    if size:
                        schedules.append({
                            'name': name,
                            'size': size,
                            'row': ln.strip(),
                            'line_idx': k
                        })

    # Fallback: if no schedules found via headers, attempt a loose scan for lines that look like rows
    if not schedules:
        size_pat = re.compile(r"(\d+\s*'\s*\d+\"\s*X\s*\d+\s*'\s*\d+\"|\d+\s*'\s*\d+\"\s*X\s*\d+\s*'\s*\d+\"|\d+\s*'\s*\d+\"|\d+\"|\d+\.?\d*\s*(?:mm|cm|m)\b)", flags=re.IGNORECASE)
        for k, ln in enumerate(lines):
            if not ln or ln.strip() == '':
                continue

            # Case A: size on this line, name on next line (common in some OCR outputs)
            m_size = size_pat.search(ln)
            next_line = lines[k+1] if k+1 < len(lines) else ''
            m_next = re.match(r'^\s*(\d+\.?\s*)?([A-Za-z]+\d+[A-Za-z0-9\-]*)\b\s*(.*)$', next_line or '')
            if m_size and m_next:
                name = m_next.group(2)
                size = m_size.group(0).strip()
                row = next_line.strip()
                schedules.append({
                    'name': name,
                    'size': size,
                    'row': row,
                    'line_idx': k+1
                })
                continue

            # Case B: name and size on same line
            m = re.match(r'^\s*(\d+\.?\s*)?([A-Za-z]+\d+)\b\s*(.*)$', ln)
            if m:
                name = m.group(2)
                rest = m.group(3).strip()
                size = None
                if rest:
                    size_match = size_pat.search(rest)
                    if size_match:
                        size = size_match.group(0).strip()
                # Only accept if a size was explicitly found
                if size:
                    schedules.append({
                        'name': name,
                        'size': size,
                        'row': ln.strip(),
                        'line_idx': k
                    })

    # Deduplicate by name and pick the best row when there are multiple candidates
    dedup = {}
    for s in schedules:
        name = s['name']
        size = s.get('size') or ''
        score = 0
        if size:
            lower = size.lower()
            if 'x' in lower or 'dia' in lower or 'x' in size:
                score += 3
            score += len(size)
        # prefer earlier appearance (lower line_idx)
        line_idx = s.get('line_idx', 99999)
        entry = {'s': s, 'score': score, 'line_idx': line_idx}
        if name not in dedup:
            dedup[name] = entry
        else:
            cur = dedup[name]
            if entry['score'] > cur['score'] or (entry['score'] == cur['score'] and entry['line_idx'] < cur['line_idx']):
                dedup[name] = entry

    final = [v['s'] for k, v in dedup.items()]

    # Remove obvious reinforcement-only names like Y10 when better schedule names exist
    y_names = [n for n in dedup.keys() if re.match(r'^[Yy]\d+$', n)]
    non_y_exists = any(not re.match(r'^[Yy]\d+$', n) for n in dedup.keys())
    if non_y_exists and y_names:
        final = [s for s in final if not re.match(r'^[Yy]\d+$', s['name'])]

    # Refine sizes by looking in a nearby window for more informative size strings
    size_pat = re.compile(r"(\d+\s*'\s*\d+\"\s*X\s*\d+\s*'\s*\d+\"|\d+\s*'\s*\d+\"\s*X\s*\d+\s*'\s*\d+\"|\d+\s*'\s*\d+\"|\d+\"|\d+\.?\d*\s*(?:mm|cm|m)\b)", flags=re.IGNORECASE)
    for s in final:
        idx = s.get('line_idx', None)
        best = None
        best_score = -999999
        if idx is None:
            continue
        # First prefer candidates inside the schedule block (within -2..+2)
        for off in range(-2, 3):
            i = idx + off
            if i < 0 or i >= len(lines):
                continue
            ln = (lines[i] or '')
            m = size_pat.search(ln)
            if m:
                candidate = m.group(0).strip()
                score = 0
                cl = candidate.lower()
                # Strong preference for compound sizes
                if 'x' in cl:
                    score += 50
                if 'dia' in cl or '\bdiameter\b' in cl:
                    score += 30
                # penalize likely reinforcement marks (Y10 @ 3")
                if re.search(r"\b[yY]\s*\d+\b", ln):
                    score -= 40
                # prefer longer/more informative strings
                score += len(candidate)
                if score > best_score:
                    best = candidate
                    best_score = score
        # If none found inside block, widen search (-5..+5) with lighter weights
        if best is None:
            for off in range(-5, 6):
                i = idx + off
                if i < 0 or i >= len(lines):
                    continue
                ln = (lines[i] or '')
                m = size_pat.search(ln)
                if m:
                    candidate = m.group(0).strip()
                    score = 0
                    cl = candidate.lower()
                    if 'x' in cl:
                        score += 40
                    if 'dia' in cl or '\bdiameter\b' in cl:
                        score += 20
                    if re.search(r"\b[yY]\s*\d+\b", ln):
                        score -= 30
                    score += len(candidate)
                    if score > best_score:
                        best = candidate
                        best_score = score
        if best:
            s['size'] = best

    return final


def detect_entity_type(ocr_pages):
    """Detect entity type from explicit headings in OCR pages.
    Prefers explicit schedule or layout headings over generic mentions.
    If ambiguous (multiple top-level types present), return None to avoid guessing.
    """
    text = '\n'.join(ocr_pages).upper()
    mapping = {
        'COLUMN': ['COLUMN SCHEDULE', 'LAYOUT OF COLUMN', 'C.S. OF COLUMN', 'COLUMN', 'COLUMNS'],
        'BEAM': ['BEAM SCHEDULE', 'BEAM', 'BEAMS'],
        'FOOTING': ['FOOTING SCHEDULE', 'FOOTINGS SCHEDULE', 'FOOTING', 'FOOTINGS'],
        'SLAB': ['SLAB SCHEDULE', 'SLAB', 'SLABS'],
        'LIFT': ['LIFT PIT SCHEDULE', 'LIFT SCHEDULE', 'LIFT PIT', 'LIFT']
    }

    # First look for strong indicators (contain 'SCHEDULE' or 'LAYOUT')
    for key, keywords in mapping.items():
        for k in keywords:
            if ('SCHEDULE' in k or 'LAYOUT' in k) and k in text:
                return key

    # Otherwise collect all matches and ensure uniqueness
    found = []
    for key, keywords in mapping.items():
        for k in keywords:
            if k in text:
                found.append(key)
                break

    if not found:
        return None

    found_unique = list(dict.fromkeys(found))
    if len(found_unique) == 1:
        return found_unique[0]

    # Ambiguous (multiple component types mentioned) - do not guess
    return None


def parse_size(size_str):
    """Parse a size string into structured dimensions without converting units.
    Returns dict like { 'raw': ..., 'diameter': ..., 'width': ..., 'depth': ... }
    """
    if not size_str:
        return {'raw': None}
    s = size_str.strip()
    out = {'raw': s}

    # Diameter pattern e.g., 1'-3" DIA
    m_dia = re.search(r"(\d+\s*'\s*\d+\"|\d+\"|\d+\.?\d*)\s*(DIA|\bD\b)\b", s, flags=re.IGNORECASE)
    if m_dia:
        out['diameter'] = m_dia.group(1).strip()

    # Width x depth patterns (x or X)
    if 'x' in s.lower():
        parts = re.split(r'\s*[xX]\s*', s)
        if len(parts) >= 2:
            out['width'] = parts[0].strip()
            out['depth'] = parts[1].strip()

    # If only a single measurement (feet/inch) exists, capture as 'dimension'
    if 'dimension' not in out and 'width' not in out and 'diameter' not in out:
        m_single = re.search(r"(\d+\s*'\s*\d+\"|\d+\"|\d+\.?\d*\s*(?:mm|cm|m)\b|\d+\s*'\s*\d+\")", s)
        if m_single:
            out['dimension'] = m_single.group(0).strip()

    return out


def extract_reinforcement(ocr_pages, schedules):
    """Extract reinforcement mentions and map them to schedule items when possible.
    Returns dict mapping name -> list of reinforcement dicts, and global list under '_global'.
    """
    lines = []
    for p in ocr_pages:
        lines.extend([l.rstrip() for l in p.splitlines()])

    reinf_global = []
    reinf_by_name = {s['name']: [] for s in schedules}

    # Regex patterns
    pat_count_size = re.compile(r"(\d+)\s*[-xX]?\s*[Yy]\s*(\d+)")
    pat_size_only = re.compile(r"\b[Yy]\s*(\d+)\b")

    for idx, ln in enumerate(lines):
        if not ln:
            continue
        # find count-size matches
        for m in pat_count_size.findall(ln):
            try:
                cnt = int(m[0])
            except Exception:
                cnt = None
            size = f"Y{m[1]}"
            entry = {'count': cnt, 'size': size, 'raw': ln.strip()}
            # Try to associate with nearby schedule name
            associated = False
            for s in schedules:
                if s['name'] in ln or (s.get('row') and s['row'] in ln):
                    reinf_by_name[s['name']].append(entry)
                    associated = True
            if not associated:
                # try lookback/lookahead a few lines to find name
                window = ' '.join([lines[i] for i in range(max(0, idx-3), min(len(lines), idx+4)) if lines[i]])
                for s in schedules:
                    if s['name'] in window:
                        reinf_by_name[s['name']].append(entry)
                        associated = True
                        break
            if not associated:
                reinf_global.append(entry)
        # size only without count
        for m in pat_size_only.findall(ln):
            entry = {'count': None, 'size': f"Y{m}", 'raw': ln.strip()}
            associated = False
            for s in schedules:
                if s['name'] in ln:
                    reinf_by_name[s['name']].append(entry)
                    associated = True
            if not associated:
                window = ' '.join([lines[i] for i in range(max(0, idx-3), min(len(lines), idx+4)) if lines[i]])
                for s in schedules:
                    if s['name'] in window:
                        reinf_by_name[s['name']].append(entry)
                        associated = True
                        break
            if not associated:
                reinf_global.append(entry)

    return reinf_by_name, reinf_global


def extract_json(schema_path, ocr_pages, filename, ocr_images=None):
    """
    Returns (extracted_dict, llm_used_bool)

    This function is intentionally LLM-driven and conservative:
    - Calls the LLM with a strict prompt (schema + rules) to produce JSON.
    - Parses the JSON result and validates it against the provided schema shape.
    - Sets missing scalar values to null, ensures dict/list keys exist, and DOES NOT attempt any heuristic parsing.
    """
    with open(schema_path) as f:
        schema = json.load(f)

    ocr_text = "\n".join(ocr_pages)
    prompt = build_extraction_prompt(schema, ocr_text, filename)
    system_prompt = "You generate valid JSON only."

    # Pass page images + OCR text to the LLM client; images may be None or a list of bytes
    response, llm_used = call_llm(system_prompt, prompt, images=ocr_images, ocr_text=ocr_text)

    parsed = None
    if llm_used:
        try:
            parsed = json.loads(response)
            if not isinstance(parsed, dict):
                parsed = None
        except Exception:
            parsed = None

    if parsed is None:
        # LLM disabled or invalid JSON response -> return schema-shaped skeleton with nulls
        parsed = _create_skeleton(schema)
        llm_used = False

    # Ensure top-level schema compliance and fill missing values with nulls
    parsed = _apply_schema_defaults(schema, parsed)

    # Ensure meta.source_pdf
    if isinstance(parsed, dict) and 'meta' in parsed and isinstance(parsed['meta'], dict):
        parsed['meta']['source_pdf'] = filename

    return parsed, llm_used


def best_effort_extract(schema, ocr_pages, filename):
    """Heuristics removed: this function now returns a schema-shaped skeleton with nulls.

    The pipeline is LLM-driven by design. When the LLM is disabled or returns invalid JSON,
    we produce a skeleton (same keys as `schema`) with scalar fields set to null and
    containers (dict/list) preserved, rather than attempting any ad-hoc parsing.
    """
    return _create_skeleton(schema)