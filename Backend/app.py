import json
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import os
import pandas as pd
import re
import requests

app = Flask(__name__)
app.secret_key= os.environ.get ("chartgpt_secure_session_key_2026")
app.secret_key = os.environ.get("SECRET_KEY", "chartgpt_secure_session_key_2026")

app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get("DATABASE_URL", 'postgresql://postgres:Allahisgreat1@localhost:5432/chartgpt_db')
base_dir      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(base_dir, 'uploads')
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

project_root        = os.path.dirname(base_dir)
app.template_folder = os.path.join(project_root, 'Frontend')
app.static_folder   = os.path.join(project_root, 'Frontend')
file_path           = os.path.join(UPLOAD_FOLDER, "active_data.csv")

app.config['SQLALCHEMY_DATABASE_URI']        = 'postgresql://postgres:Allahisgreat1@localhost:5432/chartgpt_db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class User(db.Model):
    id       = db.Column(db.Integer, primary_key=True)
    fname    = db.Column(db.String(50))
    lname    = db.Column(db.String(50))
    email    = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)

class QueryHistory(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    query_text = db.Column(db.Text, nullable=False)
    user_id    = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp  = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()


# ================================================================
#  LLM HELPER — OpenRouter API (free, ~1-2s per call)
# ================================================================

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL   = "openrouter/auto"

def get_ai_response(prompt: str, max_tokens: int = 400) -> str:
    url     = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization" : f"Bearer {GROQ_API_KEY}",
        "Content-Type"  : "application/json",
        "HTTP-Referer"  : "http://localhost:5000",
        "X-Title"       : "ChartGPT",
    }
    payload = {
        "model"      : GROQ_MODEL,
        "messages"   : [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens" : max_tokens,
    }
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=20)
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        if not raw:
            print("[LLM] Warning: empty response from OpenRouter.")
        return raw
    except requests.exceptions.ConnectionError:
        print("[LLM] No internet — OpenRouter unreachable. Regex engine will handle query.")
    except requests.exceptions.Timeout:
        print("[LLM] OpenRouter timed out (20s). Regex engine will handle query.")
    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response else "?"
        body = e.response.text[:200] if e.response else ""
        if code == 401:
            print("[LLM] Invalid API key. Check GROQ_API_KEY in app.py.")
        elif code == 429:
            print("[LLM] Rate limit hit. Wait a moment and retry.")
        elif code == 404:
            print(f"[LLM] Model not found ({body}). Try changing GROQ_MODEL in app.py.")
        else:
            print(f"[LLM] HTTP {code}: {body}")
    except Exception as e:
        print(f"[LLM] Error: {e}")
    return ""


def get_samples(df: pd.DataFrame, n: int = 10) -> dict:
    return {col: df[col].dropna().unique()[:n].tolist() for col in df.columns}


def extract_json(text: str):
    text = re.sub(r"```json|```", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return None



def normalize_col_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    _num_unit = re.compile(
        r'^\s*[£$€₹Rs.]*\s*(\d[\d,]*\.?\d*)\s*\w*\s*$', re.IGNORECASE
    )
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        sample = df[col].dropna().astype(str)
        if len(sample) == 0:
            continue
        if sample.str.match(_num_unit).all():
            extracted = sample.str.extract(r'(\d[\d,]*\.?\d*)')[0].str.replace(',', '', regex=False)
            try:
                df[col] = pd.to_numeric(extracted, errors='raise')
                print(f"[Normalizer] '{col}' → numeric (e.g. '{sample.iloc[0]}' → {df[col].iloc[0]})")
            except Exception:
                pass
    return df


# ================================================================
#  COLUMN TYPE DETECTION
# ================================================================

def detect_col_types(df: pd.DataFrame) -> dict:
    types = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            types[col] = "quantitative"
            continue
        sample = df[col].dropna().astype(str).head(5).tolist()
        is_date = False
        for s in sample:
            try:
                pd.to_datetime(s)
                is_date = True
            except Exception:
                is_date = False
                break
        types[col] = "temporal" if is_date else "nominal"
    return types


# ================================================================
#  COLUMN FUZZY MATCHING
# ================================================================

def _fix_col(name: str, columns: list):
    if not name:
        return None
    if name in columns:
        return name
    col_lower = {c.lower().strip(): c for c in columns}
    fixed = col_lower.get(name.lower().strip())
    if fixed:
        return fixed
    for actual in columns:
        if name.lower() in actual.lower() or actual.lower() in name.lower():
            return actual
    return None


def validate_columns(parsed: dict, columns: list) -> dict:
    new_filters = []
    for f in parsed.get("filters", []):
        col = _fix_col(f.get("column"), columns)
        if col:
            f["column"] = col
            new_filters.append(f)
        else:
            print(f"[Engine] Dropping filter — unknown column: {f.get('column')}")
    parsed["filters"] = new_filters
    for key in ("agg_column", "group_by", "sort_by", "x_field", "y_field"):
        if parsed.get(key):
            parsed[key] = _fix_col(parsed[key], columns)
    return parsed


def get_used_columns(parsed: dict) -> list:
    used = set()
    for f in parsed.get("filters", []):
        if f.get("column"):
            used.add(f["column"])
    for key in ("agg_column", "group_by", "sort_by", "x_field", "y_field"):
        if parsed.get(key):
            used.add(parsed[key])
    return [c for c in used if c]


# ================================================================
#  OPERATOR MAP
# ================================================================

OPS = {
    "gt"      : lambda s, v: s > float(v),
    "lt"      : lambda s, v: s < float(v),
    "gte"     : lambda s, v: s >= float(v),
    "lte"     : lambda s, v: s <= float(v),
    "eq"      : lambda s, v: s.astype(str).str.strip().str.lower() == str(v).strip().lower(),
    "neq"     : lambda s, v: s.astype(str).str.strip().str.lower() != str(v).strip().lower(),
    "contains": lambda s, v: s.astype(str).str.lower().str.contains(str(v).lower(), na=False),
    "between" : lambda s, v: s.between(float(v[0]), float(v[1])),
}


# ================================================================
#  ENGINE — FIX: aggregation now always produces correct grouped sums
# ================================================================

def run_engine(df: pd.DataFrame, parsed: dict) -> pd.DataFrame:
    out = df.copy()

    # ── Apply row filters ─────────────────────────────────────────
    for f in parsed.get("filters", []):
        col, op, val = f.get("column"), f.get("operator"), f.get("value")
        if col not in out.columns or op not in OPS:
            continue
        try:
            mask = OPS[op](out[col], val)
            out  = out[mask]
            print(f"[Engine] Filter '{col} {op} {val}' → {len(out)} rows remain")
        except Exception as e:
            print(f"[Engine] Filter error on '{col}': {e}")

    # ── Aggregation ───────────────────────────────────────────────
    agg      = parsed.get("aggregate")
    agg_col  = parsed.get("agg_column")
    group_by = parsed.get("group_by")

    if agg and agg_col and agg_col in out.columns:
        # Make sure agg_col is numeric for sum/mean/max/min
        if agg in ("sum", "mean", "max", "min"):
            try:
                out[agg_col] = pd.to_numeric(out[agg_col], errors='coerce')
            except Exception:
                pass

        try:
            if group_by and group_by in out.columns:
                # KEY FIX: use named aggregation so the result column keeps
                # the same name as agg_col — frontend axes stay correct.
                agg_map = {
                    "sum"  : "sum",
                    "mean" : "mean",
                    "count": "count",
                    "max"  : "max",
                    "min"  : "min",
                }
                fn = agg_map.get(agg, "sum")
                grouped = out.groupby(group_by, as_index=False)[agg_col].agg(fn)
                # Round floats to 2dp for cleaner display
                if pd.api.types.is_float_dtype(grouped[agg_col]):
                    grouped[agg_col] = grouped[agg_col].round(2)
                out = grouped
                print(f"[Engine] Grouped {agg}({agg_col}) by {group_by} → {len(out)} groups")
            else:
                # No group_by → scalar aggregation
                val = getattr(out[agg_col], agg)()
                out = pd.DataFrame({group_by or agg_col: ["Total"], agg_col: [round(val, 2) if isinstance(val, float) else val]})
        except Exception as e:
            print(f"[Engine] Aggregation error: {e}")

    # ── Sort ──────────────────────────────────────────────────────
    sort_by = parsed.get("sort_by")
    if sort_by and sort_by in out.columns:
        try:
            out = out.sort_values(sort_by, ascending=(parsed.get("sort_order", "asc") == "asc"))
        except Exception as e:
            print(f"[Engine] Sort error: {e}")

    # ── Limit ─────────────────────────────────────────────────────
    if parsed.get("limit"):
        try:
            out = out.head(int(parsed["limit"]))
        except Exception:
            pass

    return out


# ================================================================
#  QUERY NORMALIZER
# ================================================================

_TYPO_MAP = [
    (r'\bgreater\s+then\b', 'greater than'),
    (r'\bless\s+then\b',    'less than'),
    (r'\bhigher\s+then\b',  'higher than'),
    (r'\blower\s+then\b',   'lower than'),
    (r'\bmore\s+then\b',    'more than'),
    (r'\bgreater\s+that\b', 'greater than'),
    (r'\bless\s+that\b',    'less than'),
    (r'\bgrater\s+than\b',  'greater than'),
    (r'\bgreater\s+the\b',  'greater than'),
    (r'\bless\s+the\b',     'less than'),
    (r'\babove\s+to\b',     'above'),
    (r'\bbelow\s+to\b',     'below'),
    (r'\b>=\b',             'at least'),
    (r'\b<=\b',             'at most'),
    (r'\b>\b',              'greater than'),
    (r'\b<\b',              'less than'),
]

def normalize_query(query: str) -> str:
    q = query.lower().strip()
    for pattern, replacement in _TYPO_MAP:
        q = re.sub(pattern, replacement, q)
    return q


# ================================================================
#  REGEX FALLBACK
# ================================================================

def _apply_regex_filter_guard(query: str, columns: list, existing_filters: list) -> list:
    q   = normalize_query(query)
    GT  = ["greater than", "more than", "above", "over", "exceeding", "higher than"]
    LT  = ["less than", "below", "under", "lower than", "fewer than"]
    GTE = ["at least", "minimum", "greater than or equal"]
    LTE = ["at most", "maximum", "less than or equal"]

    def _op(seg):
        for w in GTE:
            if w in seg: return "gte"
        for w in LTE:
            if w in seg: return "lte"
        for w in GT:
            if w in seg: return "gt"
        for w in LT:
            if w in seg: return "lt"
        return None

    already = {f["column"] for f in existing_filters}
    rescued = []

    for nm in re.finditer(r'(\d+(?:\.\d+)?)', q):
        number  = float(nm.group(1))
        pos     = nm.start()
        context = q[max(0, pos - 100): pos]
        op      = _op(context)
        if not op:
            continue
        best_pos, target_col = -1, None
        for col in columns:
            for cw in re.findall(r'[a-z]+', col.lower()):
                if len(cw) < 3:
                    continue
                for m2 in re.finditer(re.escape(cw), context):
                    if m2.start() > best_pos:
                        best_pos, target_col = m2.start(), col
        if target_col and target_col not in already:
            rescued.append({"column": target_col, "operator": op, "value": number})
            already.add(target_col)

    # Gender guard
    gender_col = next((c for c in columns if "gender" in c.lower() or "sex" in c.lower()), None)
    if gender_col and gender_col not in already:
        if re.search(r'\bfemale\b|\bgirl\b|\bwomen\b', q):
            rescued.append({"column": gender_col, "operator": "eq", "value": "Female"})
        elif re.search(r'\bmale\b|\bboy\b|\bmen\b', q):
            rescued.append({"column": gender_col, "operator": "eq", "value": "Male"})

    if rescued:
        print(f"[RegexGuard] Rescued {len(rescued)} filter(s): {rescued}")
    return existing_filters + rescued


def _apply_categorical_filter_guard(query: str, columns: list,
                                     sample_values: dict,
                                     existing_filters: list) -> list:
    q      = query.lower()
    already = {f["column"] for f in existing_filters}
    rescued = []

    for col, vals in sample_values.items():
        if col in already:
            continue
        for val in vals:
            val_str = str(val).strip()
            if not val_str or len(val_str) < 2:
                continue
            try:
                float(val_str)
                continue
            except ValueError:
                pass
            pattern = r'\b' + re.escape(val_str.lower()) + r'\b'
            if re.search(pattern, q):
                rescued.append({"column": col, "operator": "eq", "value": val_str})
                already.add(col)
                print(f"[CatGuard] Matched '{val_str}' → {col} = '{val_str}'")
                break

    return existing_filters + rescued


def regex_fallback(user_query: str, columns: list, sample_values: dict) -> dict:
    q = normalize_query(user_query)

    filters = _apply_regex_filter_guard(user_query, columns, [])
    filters = _apply_categorical_filter_guard(user_query, columns, sample_values, filters)

    limit = sort_by = sort_order = None

    tm = re.search(r'top\s+(\d+)', q)
    bm = re.search(r'(?:bottom|lowest|worst)\s+(\d+)', q)

    # Identify numeric columns intelligently — look at actual columns
    num_col_candidates = [col for col in columns if any(w in col.lower() for w in
        ["salary","revenue","price","cost","mark","score","grade","amount","qty",
         "pay","wage","sales","profit","total","fee","budget","attendance","age",
         "experience","exp","year","cgpa","gpa","percent","percentage"])]
    sort_col = num_col_candidates[0] if num_col_candidates else None

    if tm:
        limit, sort_by, sort_order = int(tm.group(1)), sort_col, "desc"
    elif bm:
        limit, sort_by, sort_order = int(bm.group(1)), sort_col, "asc"

    most_m = re.search(r'\b(?:most|highest|maximum|largest|best)\s+(\w+)', q)
    if most_m:
        word = most_m.group(1)
        candidate = _fix_col(word, columns)
        if candidate:
            sort_by, sort_order, limit = candidate, "desc", 1

    chart_type = "bar"
    if any(w in q for w in ["pie", "proportion", "percentage", "share"]):
        chart_type = "pie"
    elif any(w in q for w in ["line", "trend", "over time", "progress"]):
        chart_type = "line"
    elif any(w in q for w in ["scatter", "correlation", "vs "]):
        chart_type = "scatter"

    agg = agg_col = group_by = None

    # ── FIX: robust aggregation detection in regex fallback ──────
    # Detect the numeric column being aggregated
    _num_cols = [c for c in columns if sample_values.get(c) and
                 all(_is_numeric(v) for v in sample_values[c] if v != '' and v is not None)]

    def find_group_col():
        """Find the best categorical column for grouping."""
        group_keywords = ["department","dept","gender","sex","subject","category",
                          "region","city","branch","team","class","type","status",
                          "division","section","faculty","course","grade"]
        for kw in group_keywords:
            for col in columns:
                if kw in col.lower():
                    return col
        # Fallback: any nominal column
        for col in columns:
            sv = sample_values.get(col, [])
            if sv and not all(_is_numeric(v) for v in sv if v != '' and v is not None):
                if col not in (_num_cols or []):
                    return col
        return None

    def find_agg_col_from_query():
        """Find the numeric column the query is asking to aggregate."""
        # Try matching words in query against column names
        q_words = re.findall(r'[a-z]+', q)
        for w in q_words:
            c = _fix_col(w, columns)
            if c and c in (_num_cols or []):
                return c
        return _num_cols[0] if _num_cols else (sort_col or (columns[-1] if columns else None))

    if any(w in q for w in ["average", "avg", "mean"]):
        agg     = "mean"
        agg_col = find_agg_col_from_query()
        group_by = find_group_col()
    elif any(w in q for w in ["count", "how many", "number of"]):
        agg     = "count"
        agg_col = columns[0]
        group_by = find_group_col()
    elif any(w in q for w in ["total", "sum", "combined", "sum of", "total of"]):
        agg     = "sum"
        agg_col = find_agg_col_from_query()
        group_by = find_group_col()
    elif any(w in q for w in ["maximum", "highest", "max of"]):
        agg     = "max"
        agg_col = find_agg_col_from_query()
        group_by = find_group_col()
    elif any(w in q for w in ["minimum", "lowest", "min of"]):
        agg     = "min"
        agg_col = find_agg_col_from_query()
        group_by = find_group_col()

    # If group_by keyword found in query, enable grouping even without explicit agg word
    if not agg:
        per_match = re.search(r'\b(?:per|by|for each|each|group by|grouped by)\s+(\w+)', q)
        if per_match:
            gw = per_match.group(1)
            gc = _fix_col(gw, columns)
            if gc:
                group_by = gc
                agg      = "sum"
                agg_col  = find_agg_col_from_query()

    type_variants = {
        "bar" : ["bar","line","point"], "pie":["arc","bar","point"],
        "line": ["line","bar","point"], "scatter":["point","line","bar"]
    }
    return {
        "filters"         : filters,
        "aggregate"       : agg,
        "agg_column"      : agg_col,
        "group_by"        : group_by,
        "sort_by"         : sort_by,
        "sort_order"      : sort_order,
        "limit"           : limit,
        "chart_type"      : chart_type,
        "suggested_charts": type_variants.get(chart_type, ["bar","line","point"]),
        "x_field"         : None,
        "y_field"         : None,
    }


def _is_numeric(v) -> bool:
    try:
        float(str(v))
        return True
    except Exception:
        return False


# ================================================================
#  9-STEP CHAIN-OF-THOUGHT PIPELINE
# ================================================================

def _ctx(columns, col_types, samples, query, prev: dict) -> str:
    return (
        f"CSV columns  : {columns}\n"
        f"Column types : {col_types}\n"
        f"Sample values: {samples}\n"
        f"User query   : \"{query}\"\n"
        f"Previous answers: {json.dumps(prev)}\n"
    )


def step0_interpret_query(columns, col_types, samples, query) -> dict:
    prompt = f"""You are a data analyst. Rephrase this user query in ONE clear plain English sentence
that describes exactly what data operation will be performed, mentioning actual column names.

CSV columns: {columns}
Sample values: {samples}
User query: "{query}"

Reply with ONLY this JSON:
{{"interpretation": "<one plain English sentence>"}}
"""
    raw    = get_ai_response(prompt, max_tokens=120)
    parsed = extract_json(raw) if raw else None
    if parsed and parsed.get("interpretation"):
        return {"interpretation": parsed["interpretation"].strip()}
    return {"interpretation": f'Analysing: "{query}"'}


def step1_select_columns(columns, col_types, samples, query) -> dict:
    prompt = f"""You are a data analyst. Decide which columns are needed to answer this query.

{_ctx(columns, col_types, samples, query, {})}

RULES:
- If query says "all details"/"everything"/"all columns" → return ALL columns
- Always include columns directly mentioned in the query
- Always include columns needed for filtering (even if not displayed)
- Always include columns needed for grouping or aggregation
- Implied: "earn most" → revenue/salary col, "recently" → date col, "veterans" → experience col

Reply with ONLY this JSON:
{{"selected_columns": ["<exact col name>", ...]}}
"""
    raw    = get_ai_response(prompt, max_tokens=150)
    parsed = extract_json(raw) if raw else None
    if parsed and isinstance(parsed.get("selected_columns"), list):
        q_low = query.lower()
        if any(p in q_low for p in ["all details","all columns","everything","complete details","full details"]):
            return {"selected_columns": columns}
        fixed  = [_fix_col(c, columns) for c in parsed["selected_columns"]]
        result = [c for c in fixed if c]
        for col in columns:
            for cw in re.findall(r'[a-z]+', col.lower()):
                if len(cw) >= 3 and cw in q_low and col not in result:
                    result.append(col)
        return {"selected_columns": result if result else columns}
    return {"selected_columns": columns}


def step2_add_filter(columns, col_types, samples, query, prev) -> dict:
    prompt = f"""You are a data analyst. Identify ALL filter conditions this query needs.

{_ctx(columns, col_types, samples, query, prev)}

FILTER RULES:
- Explicit: "salary above 70000" → gt 70000
- Explicit: "experience more than 4" → gt 4
- Explicit: "north region" / "sold in north" → eq "North"
- Implicit: "recently joined" → date column >= 2022
- Implicit: "veterans"/"senior" → experience >= 8
- Implicit: "junior"/"new employees" → experience <= 2
- Gender: "female"/"women" → eq "Female", "male"/"men" → eq "Male"
- If the query is about aggregation/totals/averages per group with NO filter condition → return []
- Return [] if no filter needed

Operators: eq, gt, lt, gte, lte, neq, contains, between
Numeric values must be NUMBERS not strings.

Reply with ONLY this JSON:
{{"filters": [{{"column":"<exact col>","operator":"<op>","value":<val>}}]}}
"""
    raw    = get_ai_response(prompt, max_tokens=250)
    parsed = extract_json(raw) if raw else None
    if parsed and isinstance(parsed.get("filters"), list):
        valid = []
        for f in parsed["filters"]:
            col = _fix_col(f.get("column"), columns)
            if col and f.get("operator") in OPS:
                f["column"] = col
                valid.append(f)
        valid = _apply_regex_filter_guard(query, columns, valid)
        valid = _apply_categorical_filter_guard(query, columns, samples, valid)
        return {"filters": valid}
    filters = _apply_regex_filter_guard(query, columns, [])
    filters = _apply_categorical_filter_guard(query, columns, samples, filters)
    return {"filters": filters}


def step3_add_aggregation(columns, col_types, samples, query, prev) -> dict:
    """
    Step 3 — Aggregation.
    KEY FIX: improved prompt with explicit examples covering
    'sum X by Y' / 'total X per Y' / 'average X for each Y' patterns.
    """
    num_cols = [c for c, t in col_types.items() if t == "quantitative"]
    cat_cols = [c for c, t in col_types.items() if t == "nominal"]

    prompt = f"""You are a data analyst. Decide if this query needs aggregation.

{_ctx(columns, col_types, samples, query, prev)}

Numeric columns (can be aggregated): {num_cols}
Categorical columns (can be grouped by): {cat_cols}

AGGREGATION RULES — read every rule carefully:
- "how many","count of","number of" → aggregate=count, agg_column=first categorical col
- "average","mean","typical" → aggregate=mean, agg_column=a NUMERIC column
- "total","sum","combined","sum of","add up" → aggregate=sum, agg_column=a NUMERIC column
- "maximum","most","highest" (as aggregate) → aggregate=max, agg_column=a NUMERIC column
- "minimum","lowest","least" (as aggregate) → aggregate=min, agg_column=a NUMERIC column

GROUPING RULES — "per","by","for each","each","group by","grouped by" signals group_by:
- "sum salary by department" → aggregate=sum, agg_column=Salary, group_by=Department
- "total revenue per region" → aggregate=sum, agg_column=Revenue, group_by=Region
- "average marks for each student" → aggregate=mean, agg_column=Marks, group_by=Student
- "count employees by gender" → aggregate=count, agg_column=first col, group_by=Gender
- "show employee salary of each dept" → aggregate=sum, agg_column=Salary, group_by=Department

CRITICAL: agg_column MUST be a NUMERIC column. group_by MUST be a CATEGORICAL column.
If the query clearly groups data but doesn't say "sum/average", default to aggregate=sum.

No aggregation needed → return null for all three fields.

Reply with ONLY this JSON:
{{"aggregate":"<mean|sum|count|max|min|null>","agg_column":"<col or null>","group_by":"<col or null>"}}
"""
    raw    = get_ai_response(prompt, max_tokens=150)
    parsed = extract_json(raw) if raw else None
    if parsed:
        for key in ("agg_column", "group_by"):
            if parsed.get(key):
                parsed[key] = _fix_col(parsed[key], columns)
        for key in ("aggregate", "agg_column", "group_by"):
            if str(parsed.get(key, "")).lower() in ("null", "none", ""):
                parsed[key] = None

        # SAFETY: if agg_column is categorical, swap with first numeric col
        if parsed.get("agg_column") and parsed.get("aggregate") in ("sum","mean","max","min"):
            if col_types.get(parsed["agg_column"]) != "quantitative":
                fallback_num = next((c for c in columns if col_types.get(c) == "quantitative"), None)
                if fallback_num:
                    print(f"[Step3] agg_column '{parsed['agg_column']}' is not numeric → using '{fallback_num}'")
                    parsed["agg_column"] = fallback_num

        # SAFETY: if group_by is numeric, swap with first categorical col
        if parsed.get("group_by") and col_types.get(parsed["group_by"]) == "quantitative":
            fallback_cat = next((c for c in columns if col_types.get(c) == "nominal"), None)
            if fallback_cat:
                print(f"[Step3] group_by '{parsed['group_by']}' is numeric → using '{fallback_cat}'")
                parsed["group_by"] = fallback_cat

        return parsed
    return {"aggregate": None, "agg_column": None, "group_by": None}


def step4_select_chart_type(columns, col_types, samples, query, prev) -> dict:
    prompt = f"""You are a data visualization expert. Choose the best chart type.

{_ctx(columns, col_types, samples, query, prev)}

CHART RULES:
- Comparison / filtered list / ranking / grouped aggregation → bar
- Trend over time / date on X axis → line
- Proportion / percentage / share → arc (pie)
- Correlation / relationship between 2 numeric cols → point (scatter)
- Top N / Bottom N → bar (sorted)

Also suggest 2 alternatives from [bar, line, arc, point].

Reply with ONLY this JSON:
{{"chart_type":"<bar|line|arc|point>","suggested_charts":["<type1>","<type2>","<type3>"]}}
"""
    raw    = get_ai_response(prompt, max_tokens=100)
    parsed = extract_json(raw) if raw else None
    if parsed and parsed.get("chart_type"):
        if not parsed.get("suggested_charts"):
            parsed["suggested_charts"] = ["bar","line","point"]
        return parsed
    return {"chart_type":"bar","suggested_charts":["bar","line","point"]}


def step5_choose_encoding(columns, col_types, samples, query, prev) -> dict:
    """
    Step 5 — Axis encoding.
    FIX: when aggregation is present, always use group_by on X and agg_column on Y.
    """
    agg      = prev.get("aggregate")
    agg_col  = prev.get("agg_column")
    group_by = prev.get("group_by")

    # If we have a clear groupby+agg, axes are unambiguous — skip LLM
    if agg and agg_col and group_by:
        print(f"[Step5] Agg detected → X={group_by}, Y={agg_col}")
        return {"x_field": group_by, "y_field": agg_col}

    selected = prev.get("selected_columns", columns[:2])
    prompt = f"""You are a data visualization expert. Assign columns to X and Y axes.

{_ctx(columns, col_types, samples, query, prev)}

Selected columns for this chart: {selected}
Aggregation: {agg} on {agg_col}, grouped by {group_by}

ENCODING RULES:
- X axis: categorical (nominal) or temporal (date) column — the "what" or "when"
- Y axis: numeric (quantitative) column — the "how much" or "how many"
- If grouped aggregation: group_by column → X, aggregated column → Y
- If temporal column present: it goes on X
- If both axes need to be numeric (scatter): first numeric → X, second numeric → Y

Reply with ONLY this JSON:
{{"x_field":"<exact col name>","y_field":"<exact col name>"}}
"""
    raw    = get_ai_response(prompt, max_tokens=80)
    parsed = extract_json(raw) if raw else None
    if parsed and parsed.get("x_field") and parsed.get("y_field"):
        parsed["x_field"] = _fix_col(parsed["x_field"], columns)
        parsed["y_field"] = _fix_col(parsed["y_field"], columns)
        if parsed["x_field"] and parsed["y_field"]:
            return parsed

    # Auto-assign fallback
    num = [c for c in selected if col_types.get(c) == "quantitative"]
    cat = [c for c in selected if col_types.get(c) != "quantitative"]
    return {
        "x_field": cat[0] if cat else (selected[0] if selected else columns[0]),
        "y_field": num[0] if num else (selected[-1] if len(selected)>1 else columns[-1]),
    }


def step6_add_sort(columns, col_types, samples, query, prev) -> dict:
    prompt = f"""You are a data analyst. Decide if the results need sorting or limiting.

{_ctx(columns, col_types, samples, query, prev)}

SORT RULES:
- "most [col]"/"highest [col]"/"car with most capacity" → sort_by=that col, sort_order=desc, limit=1
- "top N [col]" → sort_by=that col, sort_order=desc, limit=N
- "bottom N"/"lowest N" → sort_by=relevant col, sort_order=asc, limit=N
- "best/richest/highest paid" → sort desc by relevant numeric col
- "worst/lowest/cheapest" → sort asc by relevant numeric col
- Pure aggregation queries ("sum salary by dept") → no sorting needed → null for all
- No sorting needed → null for all fields

Reply with ONLY this JSON:
{{"sort_by":"<col or null>","sort_order":"<asc|desc|null>","limit":<integer or null>}}
"""
    raw    = get_ai_response(prompt, max_tokens=80)
    parsed = extract_json(raw) if raw else None
    if parsed:
        if parsed.get("sort_by"):
            parsed["sort_by"] = _fix_col(parsed["sort_by"], columns)
        for key in ("sort_order","limit"):
            if str(parsed.get(key,"")).lower() in ("null","none",""):
                parsed[key] = None
        return parsed
    return {"sort_by": None, "sort_order": None, "limit": None}


def step7_self_verify(columns, col_types, query, parsed) -> dict:
    """
    Step 7 — Self-verification with special focus on aggregation correctness.
    """
    prompt = f"""Quality check: does this analysis plan correctly answer the user query?

Query   : "{query}"
Columns : {columns}
Plan:
  Filters   : {json.dumps(parsed.get('filters',[]))}
  Aggregate : {parsed.get('aggregate')} on {parsed.get('agg_column')}
  Group by  : {parsed.get('group_by')}
  Sort by   : {parsed.get('sort_by')} {parsed.get('sort_order')}
  Limit     : {parsed.get('limit')}
  Chart     : {parsed.get('chart_type')}
  X / Y     : {parsed.get('x_field')} / {parsed.get('y_field')}

CHECK THESE SPECIFICALLY:
1. If query says "sum/total/average X by/per/for each Y" → aggregate must not be null,
   agg_column must be the NUMERIC column X, group_by must be the CATEGORICAL column Y.
2. If group_by is set, X axis must equal group_by column.
3. If agg_column is set, Y axis must equal agg_column.

If CORRECT → {{"verified":true,"issues":[]}}
If WRONG   → {{"verified":false,"issues":["<what is wrong>"],
  "fix":{{"filters":[...],"sort_by":"<col or null>","sort_order":"<asc|desc|null>",
          "limit":<int or null>,"aggregate":"<or null>","agg_column":"<or null>",
          "group_by":"<or null>","chart_type":"<type>","x_field":"<col>","y_field":"<col>"}}}}

Reply with ONLY valid JSON.
"""
    raw    = get_ai_response(prompt, max_tokens=350)
    result = extract_json(raw) if raw else None
    if not result or result.get("verified", True):
        return {"verified": True, "issues": []}

    issues = result.get("issues", [])
    fix    = result.get("fix", {})
    print(f"[Step7] Issues found: {issues} — auto-correcting.")

    if fix.get("filters") is not None:
        valid = []
        for f in fix["filters"]:
            col = _fix_col(f.get("column"), columns)
            if col and f.get("operator") in OPS:
                f["column"] = col; valid.append(f)
        parsed["filters"] = valid

    for key in ("aggregate","agg_column","group_by","sort_by","sort_order","limit","chart_type","x_field","y_field"):
        if key in fix and str(fix[key]).lower() not in ("null","none",""):
            val = fix[key]
            if key in ("agg_column","group_by","sort_by","x_field","y_field"):
                val = _fix_col(val, columns)
            if val:
                parsed[key] = val

    return {"verified": False, "issues": issues}


# ================================================================
#  MAIN PARSER — Full 9-step pipeline
# ================================================================

def parse_query(user_query: str, columns: list, col_types: dict, sample_values: dict) -> tuple:
    query = normalize_query(user_query)

    mismatch, concept, fix_msg = check_concept_column_mismatch(user_query, columns)
    regex_result = regex_fallback(query, columns, sample_values)
    regex_result = validate_columns(regex_result, columns)

    if mismatch and not regex_result.get("filters"):
        return {
            "query_not_feasible": True,
            "interpretation"    : f'Analysing: "{user_query}"',
            "missing_concept"   : concept,
            "missing_fix"       : fix_msg,
            "available_columns" : columns,
        }, []

    print("[Parser] Running 9-step pipeline via API...")
    prev  = {}
    steps = []

    s0 = step0_interpret_query(columns, col_types, sample_values, query)
    steps.append({"step":0,"title":"Query understood as","result":s0})
    print(f"  Step 0 → {s0}")

    s1 = step1_select_columns(columns, col_types, sample_values, query)
    prev.update(s1)
    steps.append({"step":1,"title":"Columns selected","result":s1})
    print(f"  Step 1 → {s1}")

    s2 = step2_add_filter(columns, col_types, sample_values, query, prev)
    prev.update(s2)
    steps.append({"step":2,"title":"Filters identified","result":s2})
    print(f"  Step 2 → {s2}")

    s3 = step3_add_aggregation(columns, col_types, sample_values, query, prev)
    prev.update(s3)
    steps.append({"step":3,"title":"Aggregation decided","result":s3})
    print(f"  Step 3 → {s3}")

    s4 = step4_select_chart_type(columns, col_types, sample_values, query, prev)
    prev.update(s4)
    steps.append({"step":4,"title":"Chart type chosen","result":s4})
    print(f"  Step 4 → {s4}")

    s5 = step5_choose_encoding(columns, col_types, sample_values, query, prev)
    prev.update(s5)
    steps.append({"step":5,"title":"Axes assigned","result":s5})
    print(f"  Step 5 → {s5}")

    s6 = step6_add_sort(columns, col_types, sample_values, query, prev)
    prev.update(s6)
    steps.append({"step":6,"title":"Sort & limit set","result":s6})
    print(f"  Step 6 → {s6}")

    # ── Merge all steps ───────────────────────────────────────────
    llm_filters   = s2.get("filters", [])
    final_filters = llm_filters if llm_filters else regex_result.get("filters", [])

    # For aggregation: prefer LLM result; fall back to regex only if LLM missed it
    llm_agg     = s3.get("aggregate")
    llm_agg_col = s3.get("agg_column")
    llm_grp     = s3.get("group_by")
    reg_agg     = regex_result.get("aggregate")
    reg_agg_col = regex_result.get("agg_column")
    reg_grp     = regex_result.get("group_by")

    final_agg     = llm_agg     or reg_agg
    final_agg_col = llm_agg_col or reg_agg_col
    final_grp     = llm_grp     or reg_grp

    # If group_by found but LLM agg_column is wrong type, fix it
    if final_agg and final_agg_col and col_types.get(final_agg_col) != "quantitative":
        num_fallback = next((c for c in columns if col_types.get(c) == "quantitative"), None)
        if num_fallback:
            print(f"[Parser] agg_column type mismatch — correcting to '{num_fallback}'")
            final_agg_col = num_fallback

    # When aggregation is grouped, X must be group_by, Y must be agg_col
    if final_agg and final_agg_col and final_grp:
        x_field = final_grp
        y_field = final_agg_col
    else:
        x_field = s5.get("x_field")
        y_field = s5.get("y_field")

    parsed = {
        "filters"         : final_filters,
        "aggregate"       : final_agg,
        "agg_column"      : final_agg_col,
        "group_by"        : final_grp,
        "x_field"         : x_field,
        "y_field"         : y_field,
        "sort_by"         : s6.get("sort_by") or regex_result.get("sort_by"),
        "sort_order"      : s6.get("sort_order") or regex_result.get("sort_order"),
        "limit"           : s6.get("limit") or regex_result.get("limit"),
        "chart_type"      : s4.get("chart_type","bar"),
        "suggested_charts": s4.get("suggested_charts",["bar","line","point"]),
        "interpretation"  : s0.get("interpretation",""),
    }
    parsed = validate_columns(parsed, columns)

    verify = step7_self_verify(columns, col_types, query, parsed)
    steps.append({"step":7,"title":"Self-verification","result":{
        "verified": verify.get("verified",True),
        "issues"  : verify.get("issues",[])
    }})
    print(f"  Step 7 → verified={verify.get('verified',True)}")

    if not parsed.get("filters") and regex_result.get("filters"):
        parsed["filters"] = regex_result["filters"]
        print("[Parser] LLM missed filters — restored from regex.")

    print(f"[Parser] Final → {parsed}")
    return parsed, steps


def _build_fallback_steps(result: dict) -> list:
    return [
        {"step":0,"title":"Query understood as",  "result":{"interpretation": result.get("interpretation","")}},
        {"step":1,"title":"Columns selected",     "result":{"selected_columns":[f['column'] for f in result.get('filters',[])]}},
        {"step":2,"title":"Filters identified",   "result":{"filters":result.get("filters",[])}},
        {"step":3,"title":"Aggregation decided",  "result":{"aggregate":result.get("aggregate"),"agg_column":result.get("agg_column"),"group_by":result.get("group_by")}},
        {"step":4,"title":"Chart type chosen",    "result":{"chart_type":result.get("chart_type","bar"),"suggested_charts":result.get("suggested_charts",["bar","line","point"])}},
        {"step":5,"title":"Axes assigned",        "result":{"x_field":result.get("x_field"),"y_field":result.get("y_field")}},
        {"step":6,"title":"Sort & limit set",     "result":{"sort_by":result.get("sort_by"),"sort_order":result.get("sort_order"),"limit":result.get("limit")}},
        {"step":7,"title":"Self-verification",    "result":{"verified":True,"issues":[]}},
    ]


# ================================================================
#  CONCEPT-COLUMN MISMATCH DETECTOR
# ================================================================

_CONCEPT_CHECKS = [
    (
        ['female','male','women','men','girl','boy','ladies','gents','gender'],
        ['gender','sex'],
        'gender (Male / Female)',
        'Add a "Gender" column to your table with values like Male or Female for each row.'
    ),
    (
        ['age','years old','older','younger','oldest','youngest'],
        ['age','birth','dob','born'],
        'age',
        'Add an "Age" column with numeric age values.'
    ),
    (
        ['married','single','divorced','marital','unmarried','widow'],
        ['marital','married','status','relationship'],
        'marital status',
        'Add a "Marital Status" column (e.g. Married, Single, Divorced).'
    ),
    (
        ['religion','muslim','christian','hindu','sikh','buddhist'],
        ['religion','faith','belief'],
        'religion',
        'Add a "Religion" column to your table.'
    ),
    (
        ['blood group','blood type'],
        ['blood','medical'],
        'blood group',
        'Add a "Blood Group" column (e.g. A+, B-, O+).'
    ),
    (
        ['nationality','citizen','foreign','immigrant'],
        ['nationality','country','citizen','origin'],
        'nationality',
        'Add a "Nationality" column to your table.'
    ),
    (
        ['cgpa','gpa'],
        ['cgpa','gpa','grade','mark','score','percent','result'],
        'CGPA / GPA',
        'Add a "CGPA" or "GPA" column with numeric values.'
    ),
]


def check_concept_column_mismatch(query: str, columns: list) -> tuple:
    q         = query.lower()
    col_lower = ' '.join(columns).lower()
    for trigger_words, col_keywords, concept, fix in _CONCEPT_CHECKS:
        query_mentions = any(w in q for w in trigger_words)
        if not query_mentions:
            continue
        col_exists = any(kw in col_lower for kw in col_keywords)
        if col_exists:
            continue
        return True, concept, fix
    return False, '', ''


# ================================================================
#  QUERY INTENT VALIDATOR
# ================================================================

_INTENT_KEYWORDS = {
    "show","display","give","find","list","get","fetch","tell",
    "filter","where","with","who","which","what","how",
    "above","below","over","under","greater","less","more","fewer",
    "between","equal","exactly","at least","at most","minimum","maximum",
    "top","bottom","highest","lowest","best","worst","rank","most","least",
    "average","avg","mean","sum","total","count","number","how many",
    "group","grouped","per","by","each","category","region","department",
    "trend","over time","percentage","proportion","share","compare","vs",
    "sort","order","ascending","descending","recent","new","old","senior","junior",
}

def validate_query_intent(query: str, columns: list) -> tuple:
    q      = query.lower().strip()
    words  = re.findall(r'[a-z]+', q)
    col_words = [w for col in columns for w in re.findall(r'[a-z]+', col.lower())]
    for w in words:
        if len(w) >= 3 and w in col_words:
            return True, ""
    for kw in _INTENT_KEYWORDS:
        if kw in q:
            return True, ""
    if re.search(r'\d+', q):
        return True, ""
    return False, (
        f'Your query "{query}" doesn\'t seem related to the dataset '
        f'(columns: {", ".join(columns)}). '
        f'Try: "show {columns[0]} where {columns[-1]} is above 100".'
    )


# ================================================================
#  ROUTES
# ================================================================

@app.route('/')
def root():
    return redirect(url_for('dashboard')) if 'user_id' in session else redirect(url_for('login'))


@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    history = (QueryHistory.query
               .filter_by(user_id=session['user_id'])
               .order_by(QueryHistory.timestamp.desc()).all())
    return render_template('index.html', user_name=session.get('user_name'), history=history)


@app.route('/upload', methods=['POST'])
def upload_file():
    file = request.files.get('file')
    if file and file.filename.endswith('.csv'):
        file.save(file_path)
        return jsonify({"message": "Success"})
    return jsonify({"error": "Invalid file — CSV required."}), 400


@app.route('/generate', methods=['POST'])
def generate():
    if 'user_id' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    if not os.path.exists(file_path):
        return jsonify({"error": "Upload a CSV file first."}), 400

    user_query = request.json.get('query', '').strip()
    if not user_query:
        return jsonify({"error": "Query cannot be empty."}), 400

    df        = pd.read_csv(file_path)
    df_norm   = normalize_col_values(df)
    columns   = list(df.columns)
    col_types = detect_col_types(df_norm)
    samples   = get_samples(df, n=10)

    is_valid, reason = validate_query_intent(user_query, columns)
    if not is_valid:
        return jsonify({"error": reason, "query_invalid": True}), 200

    parsed, reasoning_steps = parse_query(user_query, columns, col_types, samples)
    print(f"[Route] Final parsed → {parsed}")

    if parsed.get("query_not_feasible"):
        return jsonify({
            "query_not_feasible": True,
            "interpretation"    : parsed.get("interpretation", ""),
            "missing_concept"   : parsed.get("missing_concept", ""),
            "missing_fix"       : parsed.get("missing_fix", ""),
            "available_columns" : parsed.get("available_columns", columns),
        }), 200

    # Run engine on normalised df
    filtered_norm = run_engine(df_norm, parsed)

    # For grouped aggregation results, filtered_norm already has the
    # correct column names — use it directly for display too.
    agg_was_applied = parsed.get("aggregate") and parsed.get("agg_column")
    if agg_was_applied:
        filtered_df = filtered_norm  # aggregated result — show as-is
    else:
        # Use original df rows aligned by index for display
        filtered_df = df.loc[filtered_norm.index] if not filtered_norm.empty else filtered_norm

    if filtered_df.empty:
        return jsonify({
            "error"          : "No records match your query. Try adjusting your conditions.",
            "specs"          : [],
            "used_columns"   : get_used_columns(parsed),
            "filtered_count" : 0,
            "filtered_rows"  : [],
            "ai_insight"     : "No matching records found.",
            "reasoning_steps": reasoning_steps,
            "interpretation" : parsed.get("interpretation", ""),
        }), 200

    # ── Axes — after aggregation the columns may be different ─────
    # For grouped aggregation: columns are [group_by, agg_col]
    result_columns  = list(filtered_df.columns)
    filtered_types  = detect_col_types(filtered_df)

    x_field = parsed.get("x_field")
    y_field = parsed.get("y_field")

    # Validate axes against actual result columns
    if not x_field or x_field not in result_columns:
        cat_cols = [c for c in result_columns if filtered_types.get(c) != "quantitative"]
        num_cols = [c for c in result_columns if filtered_types.get(c) == "quantitative"]
        x_field  = cat_cols[0] if cat_cols else (num_cols[0] if num_cols else result_columns[0])
    if not y_field or y_field not in result_columns:
        num_cols = [c for c in result_columns if filtered_types.get(c) == "quantitative"]
        y_field  = num_cols[0] if num_cols else x_field

    chart_types = parsed.get("suggested_charts", ["bar","line","point"])
    seen = set(); unique_types = []
    for ct in chart_types:
        if ct not in seen: seen.add(ct); unique_types.append(ct)
    chart_types = unique_types[:3]

    color   = request.json.get('color', '#00f2fe')
    records = filtered_df.to_dict(orient='records')

    row_count   = len(filtered_df)
    label_angle = 0 if row_count <= 6 else -40
    x_vl_type   = filtered_types.get(x_field, "nominal")
    y_vl_type   = filtered_types.get(y_field, "quantitative")

    x_axis_cfg = {
        "labelColor":"#94a3b8","titleColor":"#94a3b8",
        "labelAngle":label_angle,"labelLimit":120,"labelPadding":6,
        "tickColor":"#1e293b","domainColor":"#1e293b","titlePadding":10,
        "labelFontSize":13,"titleFontSize":13,
    }
    y_axis_cfg = {
        "labelColor":"#94a3b8","titleColor":"#94a3b8",
        "gridColor":"#1e293b","tickColor":"#1e293b","domainColor":"#1e293b",
        "labelFontSize":13,"titleFontSize":13,
    }

    specs = []
    for ct in chart_types:
        encoding = {
            "x": {"field":x_field,"type":x_vl_type,"axis":x_axis_cfg,"sort":None},
            "y": {"field":y_field,"type":y_vl_type,"axis":y_axis_cfg},
            "tooltip": [
                {"field":x_field,"type":x_vl_type,"title":x_field},
                {"field":y_field,"type":y_vl_type,"title":y_field,
                 "format":"," if y_vl_type=="quantitative" else None},
            ],
        }
        if ct == "arc":
            encoding = {
                "theta"  : {"field":y_field,"type":"quantitative"},
                "color"  : {"field":x_field,"type":"nominal"},
                "tooltip": [
                    {"field":x_field,"type":"nominal","title":x_field},
                    {"field":y_field,"type":"quantitative","title":y_field,"format":","},
                ],
            }
        if ct == "point":
            encoding["size"] = {"value":80}

        specs.append({
            "$schema"   : "https://vega.github.io/schema/vega-lite/v5.json",
            "background": "transparent",
            "padding"   : {"left":14,"right":22,"top":12,"bottom":12},
            "width"     : "container",
            "height"    : 300,
            "data"      : {"values":records},
            "mark"      : {
                "type":ct,"tooltip":True,"color":color,
                "cornerRadiusTopLeft" :4 if ct=="bar" else 0,
                "cornerRadiusTopRight":4 if ct=="bar" else 0,
            },
            "encoding"  : encoding,
            "config"    : {
                "view":{"stroke":"transparent"},
                "axis":{"labelFontSize":13,"titleFontSize":13},
                "legend":{"labelFontSize":12,"titleFontSize":12},
                "tooltipConfig":{"cornerRadius":6,"fillOpacity":0.97,"strokeWidth":1},
            },
        })

    db.session.add(QueryHistory(query_text=user_query, user_id=session['user_id']))
    db.session.commit()

    used = get_used_columns(parsed)
    return jsonify({
        "specs"           : specs,
        "used_columns"    : used,
        "filtered_count"  : len(filtered_df),
        "filtered_rows"   : records[:50],
        "reasoning_steps" : reasoning_steps,
        "fallback_warning": parsed.get("fallback_warning"),
        "interpretation"  : parsed.get("interpretation", ""),
        "ai_insight"      : (
            f"Found {len(filtered_df)} of {len(df)} records  |  "
            f"Chart: {chart_types[0]}  |  "
            f"Active columns: {', '.join(used) or 'none'}"
        ),
    })


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        user = User.query.filter_by(email=email).first()

        if not user:
            return render_template('login.html', error='Email not registered. Please sign up first.')
        
        if user.password != request.form['password']:  # use hashed check if applicable
            return render_template('login.html', error='Incorrect password.')

        session['user_id'] = user.id
        return redirect(url_for('dashboard'))

    return render_template('login.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        new_u = User(
            fname=request.form['fname'], lname=request.form['lname'],
            email=request.form['email'], password=request.form['password'],
        )
        db.session.add(new_u)
        db.session.commit()
        return redirect(url_for('login'))
    return render_template('signup.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


if __name__ == '__main__':
    app.run(debug=True)