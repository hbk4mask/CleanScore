# app.py — Address Normalizer (rules a–k) with professional UI, per-field rule indicators,
# and optional semantic-loss check (heuristic + optional LLM review).
#
# Fix kept: b.1 will NOT blank numeric single/repeats for addressLine1/2/addressNumber
# (prevents unwanted L2→L1 merges).

import re
import os
import json
from dataclasses import dataclass, asdict, field
from typing import Dict, Tuple, List, Optional  # <- Optional used for Python 3.9+

import streamlit as st
import pandas as pd

# --- Session defaults (so results persist across reruns) ---
for key, default in [
    ("parsed_before", None),
    ("parsed_result", None),
    ("parsed_trace", []),
    ("quick_before", None),
    ("quick_result", None),
    ("quick_trace", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ======================
# Rule Engine (a–k)
# ======================

DEFAULT_SUFFIX_LOOKUP = {
    "STREET": "ST", "AVENUE": "AVE", "ROAD": "RD", "DRIVE": "DR", "LANE": "LN",
    "COURT": "CT", "BOULEVARD": "BLVD", "HIGHWAY": "HWY", "PARKWAY": "PKWY",
    "PLACE": "PL", "SQUARE": "SQ", "TERRACE": "TER", "TRAIL": "TRL",
    "CIRCLE": "CIR", "WAY": "WAY"
}

# j) directional pair fusion
DIRECTION_PAIRS = [
    ("N", "W", "NW"),
    ("N", "E", "NE"),
    ("S", "E", "SE"),
    ("S", "W", "SW"),
    ("C", "R", "CR"),
    ("S", "R", "SR"),
]

# f) allowed characters — keep A–Z 0–9 space / # -
ALLOWED_CHARS_RE = r"[^A-Z0-9 /#-]"

RULE_TITLES = {
    "a": "Uppercase",
    "b.1": "Blank single/repeating char",
    "b.4": "Merge L2→L1 if L1 empty/1-char",
    "c": "Comma/period/underscore → space",
    "d": "Multi-star (**) → space",
    "e": "Single star (*) → blank",
    "f": "Remove invalid chars (keep A–Z 0–9 / # - & space)",
    "g": "Collapse repeats (space/-///#)",
    "h": "Trim edges (spaces & leading/trailing - / #)",
    "i": "Collapse repeats (same as g)",
    "j": "Directional pair fusion (NW/NE/SE/SW/CR/SR)",
    "k": "Street suffix lookup → streetTypeCode",
}

@dataclass
class AddressRecord:
    addressLine1: str = ""
    addressLine2: str = ""
    streetName: str = ""
    addressNumber: str = ""
    predirectionalCode: str = ""
    postdirectionalCode: str = ""
    streetTypeCode: str = ""
    unitNumber: str = ""
    unitTypeCode: str = ""
    cityName: str = ""
    stateCode: str = ""
    zipCode: str = ""
    zipExtentionCode: str = ""
    _audit: Dict[str, str] = field(default_factory=dict, repr=False)

# ---------- trace helper ----------
def _trace(log: List[Dict], field: str, step: str, before: str, after: str, detail: str = "", count: Optional[int] = None):
    if before != after:
        entry = {"field": field, "rule": step, "title": RULE_TITLES.get(step, step),
                 "detail": detail, "before": before, "after": after}
        if count is not None:
            entry["count"] = count
        log.append(entry)

# ---------- low-level transforms WITH TRACE ----------
def _upper_trace(field: str, s: str, log: List[Dict]) -> str:
    before, after = s, s.upper() if s else s
    _trace(log, field, "a", before, after, "Uppercase")
    return after

def _replace_commas_periods_underscores_with_space_trace(field: str, s: str, log: List[Dict]) -> str:
    before = s
    after, n = re.subn(r"[,_\.]", " ", s)
    _trace(log, field, "c", before, after, "Replace , . _ with space", n)
    return after

def _replace_multi_star_to_space_single_star_to_blank_trace(field: str, s: str, log: List[Dict]) -> str:
    before = s
    s1, n_multi = re.subn(r"\*{2,}", " ", s)
    _trace(log, field, "d", before, s1, "Multi-star (** or more) → space", n_multi)
    before2 = s1
    s2, n_single = re.subn(r"\*", "", s1)
    _trace(log, field, "e", before2, s2, "Single star (*) → blank", n_single)
    return s2

def _retain_only_allowed_trace(field: str, s: str, log: List[Dict]) -> str:
    before = s
    removed = re.findall(ALLOWED_CHARS_RE, s)
    after, n = re.subn(ALLOWED_CHARS_RE, "", s)
    detail = f"Removed: {''.join(sorted(set(removed)))}" if removed else "No invalid chars"
    _trace(log, field, "f", before, after, detail, n)
    return after

def _collapse_repeats_trace(field: str, s: str, log: List[Dict]) -> str:
    before = s
    s1, n_space = re.subn(r"[ ]{2,}", " ", s)
    s2, n_dash  = re.subn(r"-{2,}", "-", s1)
    s3, n_slash = re.subn(r"/{2,}", "/", s2)
    s4, n_hash  = re.subn(r"#{2,}", "#", s3)
    total = n_space + n_dash + n_slash + n_hash
    _trace(log, field, "g", before, s4, f"Collapsed repeats (space:{n_space}, -:{n_dash}, /:{n_slash}, #:{n_hash})", total)
    return s4

def _strip_edges_trace(field: str, s: str, log: List[Dict]) -> str:
    before = s
    lead_spaces = len(before) - len(before.lstrip(" "))
    trail_spaces = len(before) - len(before.rstrip(" "))
    s1 = s.strip()
    s2, n_lead = re.subn(r"^[-/#]+", "", s1)
    s3, n_trail = re.subn(r"[-/#]+$", "", s2)
    total = lead_spaces + trail_spaces + n_lead + n_trail
    _trace(log, field, "h", before, s3, f"Trim spaces ({lead_spaces + trail_spaces}) & edge -/# ({n_lead + n_trail})", total)
    return s3

def _normalize_direction_pairs_trace(field: str, s: str, log: List[Dict]) -> str:
    before = s
    total = 0
    after = s
    for a, b, fused in DIRECTION_PAIRS:
        pat = fr"\b{a}\s*{b}\b"
        after, n = re.subn(pat, fused, after)
        total += n
    _trace(log, field, "j", before, after, "Directional pair fusion", total)
    return after

def _derive_street_type(street_name: str, suffix_lookup: Dict[str, str]) -> str:
    if not street_name:
        return ""
    tokens = street_name.split()
    if not tokens:
        return ""
    last = tokens[-1]
    if len(last) > 4:
        return suffix_lookup.get(last, "")
    return ""

def _clean_field_with_trace(field: str, s: str, log: List[Dict]) -> str:
    s = _upper_trace(field, s, log)                # a
    s = _replace_commas_periods_underscores_with_space_trace(field, s, log)  # c
    s = _replace_multi_star_to_space_single_star_to_blank_trace(field, s, log)  # d/e
    s = _retain_only_allowed_trace(field, s, log)  # f
    s = _collapse_repeats_trace(field, s, log)     # g/i
    s = _strip_edges_trace(field, s, log)          # h
    return s

# ---------- b.1 helper with guards ----------
def _is_single_or_repeating_single_char(field: str, s: str) -> bool:
    """
    True  -> treat as noise and blank it (b.1)
    False -> keep it
    Rules:
      • If the content (ignoring spaces) is a single char or same char repeated,
        we blank it EXCEPT when that char is a digit and the field is one of
        addressLine1/addressLine2/addressNumber. This keeps house numbers like '7', '77'.
    """
    if not s:
        return False

    non_space = s.replace(" ", "")
    if not non_space:
        return True  # only spaces -> blank

    # All same character?
    if len(set(non_space)) == 1:
        ch = non_space[0]
        if ch.isdigit() and field in {"addressLine1", "addressLine2", "addressNumber"}:
            return False  # keep numeric repeats like '77'
        return True       # otherwise blank (e.g., 'AAAA', '////', '#')

    # Exactly one character after trimming spaces?
    if len(non_space) == 1:
        ch = non_space[0]
        if ch.isdigit() and field in {"addressLine1", "addressLine2", "addressNumber"}:
            return False  # keep single digit like '7'
        return True       # blank lone non-digit marker/letter

    return False

def _apply_b_rules_with_trace(line1: str, line2: str, street: str, log: List[Dict]) -> Tuple[str, str, str]:
    # b.1 — blank noise strings
    if _is_single_or_repeating_single_char("addressLine1", line1):
        before = line1; line1 = ""
        _trace(log, "addressLine1", "b.1", before, line1, "Blank single/repeating char")
    if _is_single_or_repeating_single_char("addressLine2", line2):
        before = line2; line2 = ""
        _trace(log, "addressLine2", "b.1", before, line2, "Blank single/repeating char")
    if _is_single_or_repeating_single_char("streetName", street):
        before = street; street = ""
        _trace(log, "streetName", "b.1", before, street, "Blank single/repeating char")

    # b.4 — merge L2→L1 when L1 is empty/1-char and L2 has more than 1 char
    if len(line1.strip()) <= 1 and len(line2.strip()) > 1:
        before1, before2 = line1, line2
        merged = f"{line1.strip()} {line2.strip()}".strip()
        line1, line2 = merged, ""
        _trace(log, "addressLine1/addressLine2", "b.4", f"{before1} | {before2}", f"{line1} | {line2}", "Merged L2 into L1")
    return line1, line2, street

def normalize_record(rec_in: Dict[str, str], suffix_lookup: Dict[str, str] | None = None) -> Dict[str, str]:
    trace: List[Dict] = []
    suffix_lookup = suffix_lookup or DEFAULT_SUFFIX_LOOKUP
    rec = AddressRecord(**{k: (v or "") for k, v in rec_in.items()})
    out = asdict(rec)

    targets = [
        "addressLine1", "addressLine2", "streetName",
        "addressNumber", "predirectionalCode", "postdirectionalCode",
        "streetTypeCode", "unitNumber", "unitTypeCode",
        "cityName", "stateCode", "zipCode", "zipExtentionCode"
    ]
    for key in targets:
        if key in out and isinstance(out[key], str):
            out[key] = _clean_field_with_trace(key, out[key], trace)

    # extra passes for lines/street: j + g + h
    for key in ("addressLine1", "addressLine2", "streetName"):
        if key in out:
            s = _normalize_direction_pairs_trace(key, out[key], trace)
            s = _collapse_repeats_trace(key, s, trace)
            s = _strip_edges_trace(key, s, trace)
            out[key] = s

    # b.1 / b.4
    l1, l2, sn = _apply_b_rules_with_trace(out.get("addressLine1", ""), out.get("addressLine2", ""), out.get("streetName", ""), trace)
    out["addressLine1"], out["addressLine2"], out["streetName"] = l1, l2, sn

    # k) street suffix → streetTypeCode
    before_stc = out.get("streetTypeCode", "")
    derived = _derive_street_type(out.get("streetName", ""), suffix_lookup) or ""
    out["streetTypeCode"] = derived
    _trace(trace, "streetTypeCode", "k", before_stc, out["streetTypeCode"], "Street suffix lookup")

    # final tidy
    for key in ("addressLine1", "addressLine2", "streetName"):
        out[key] = _collapse_repeats_trace(key, out[key], trace)
        out[key] = _strip_edges_trace(key, out[key], trace)

    out["__trace"] = trace
    return out

# ======================
# Semantic-loss (heuristic + optional LLM)
# ======================

FRACTION_MAP = {
    "¼": "1/4", "½": "1/2", "¾": "3/4",
    "⅓": "1/3", "⅔": "2/3",
    "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8",
}
ORDINALS = "ºª"

def _heuristic_loss_scan(before: Dict[str, str], after: Dict[str, str]) -> List[Dict]:
    """Flag if non-allowed or special chars existed before but vanished after."""
    fields = ["addressLine1", "addressLine2", "streetName"]
    suspects: List[Dict] = []
    for f in fields:
        b = (before.get(f) or "")
        a = (after.get(f) or "")
        if not b:
            continue
        # chars that disappeared
        lost = [ch for ch in b if ch not in a]
        lost_special = []
        for ch in lost:
            # flag if it is a known fraction / ordinal OR not part of allowed char set after upper
            if ch in FRACTION_MAP or ch in ORDINALS or re.match(ALLOWED_CHARS_RE, ch.upper() if ch.isalpha() else ch):
                lost_special.append(ch)
        if lost_special:
            suspects.append({"field": f, "removed": "".join(sorted(set(lost_special))), "before": b, "after": a})
    return suspects

def _llm_loss_check(
    before: Dict[str, str],
    after: Dict[str, str],
    api_key: str,
    model: str = "gpt-4o-mini",
) -> Optional[Dict]:
    """
    Ask an LLM if important characters were removed. Returns a dict or None on error.
    Response schema expected:
    {
      "important_removed": true/false,
      "items": [{"field": "...", "reason": "...", "suggestion": "..."}],
      "suggested_normalized": {"addressLine1":"...", "addressLine2":"...", "streetName":"..."}
    }
    """
    try:
        from openai import OpenAI  # pip install openai
        client = OpenAI(api_key=api_key)

        sys = (
            "You are verifying postal-address normalization. "
            "Given BEFORE and AFTER values for addressLine1, addressLine2, and streetName, "
            "decide if AFTER lost semantically important characters (e.g., fractions like ½, "
            "ordinals º/ª, diacritics that change meaning, apartment/unit indicators). "
            "If so, propose a normalized fix using only uppercase ASCII letters/digits/space and the "
            "characters '/', '#', '-' (e.g., map '½' → '1/2'). Return strict JSON."
        )
        usr = {
            "before": {k: (before.get(k) or "") for k in ["addressLine1", "addressLine2", "streetName"]},
            "after":  {k: (after.get(k)  or "") for k in ["addressLine1", "addressLine2", "streetName"]},
            "allowed_chars": "A-Z 0-9 space / # -"
        }

        resp = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": json.dumps(usr, ensure_ascii=False)},
            ],
            temperature=0.0,
        )
        content = resp.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        # bubble an explanation up to UI, but don't crash
        st.warning(f"LLM check could not run: {e}")
        return None

# ======================
# UI — Professional Look + per-field indicators
# ======================

st.set_page_config(page_title="Address Normalizer", page_icon="🏠", layout="wide")

# CSS: boxed result, pill labels (theme-aware), chips
st.markdown("""
<style>
section.main > div {max-width: 1200px;}
.app-title { font-size: 2.0rem; font-weight: 800; letter-spacing: .2px; margin-bottom: .25rem; }
.app-sub { color: var(--secondary-text-color); margin-bottom: 1rem; }

.result-box { padding: 18px; border: 1px solid rgba(128,128,128,.25);
              border-radius: 16px; background: rgba(255,255,255,.04); margin-top: .5rem; }

.field-card {padding: 10px 12px; border-radius: 12px; border:1px solid rgba(128,128,128,.25);
             margin-bottom:8px; background: rgba(0,0,0,.05);}
.field-label {font-size:.85rem; display:inline-block; padding:4px 10px; border-radius:10px;
              border:1px solid rgba(0,0,0,.12); background: rgba(255,255,255,.75); color:#111; margin-bottom:6px;}
.field-value input {background:#111318 !important;}

@media (prefers-color-scheme: dark){
  .field-card { background: rgba(255,255,255,.06); }
  .field-label{ border-color: rgba(255,255,255,.18); background: rgba(255,255,255,.08); color:#fff; }
}

.rule-chip {display:inline-block; padding:6px 10px; margin:6px 6px 0 0; border-radius:999px; font-size:.85rem;
           border:1px solid rgba(128,128,128,.25); background:#f5f7fa;}
.rule-chip b {color:#111;}
.chip-ok { background:#ecfdf5; border-color:#10b98140; color:#065f46; }
.chip-none { background:#fef2f2; border-color:#ef444440; color:#7f1d1d; }

.btnrow button {margin-right: 8px;}
.block-container .stDataFrame { margin-top: .25rem; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="app-title">🏠 Address Normalizer</div>', unsafe_allow_html=True)
st.markdown('<div class="app-sub">Rule-driven normalization (a–k) with per-field rule indicators, full trace, and semantic-loss checking.</div>',
            unsafe_allow_html=True)

# Sidebar
st.sidebar.header("⚙️ Options")
with st.sidebar.expander("Street Suffix Lookup (k) — edit as JSON", expanded=False):
    default_json = json.dumps(DEFAULT_SUFFIX_LOOKUP, indent=2)
    suffix_json = st.text_area("SUFFIX_LOOKUP", value=default_json, height=220, label_visibility="collapsed")
    try:
        custom_lookup = json.loads(suffix_json)
        if not isinstance(custom_lookup, dict):
            raise ValueError
        suffix_lookup = {k.strip().upper(): str(v).strip().upper() for k, v in custom_lookup.items()}
        st.success("Using custom lookup.")
    except Exception:
        st.warning("Invalid JSON; falling back to default lookup.")
        suffix_lookup = DEFAULT_SUFFIX_LOOKUP

st.sidebar.markdown("---")
st.sidebar.caption("Allowed (f): `A–Z 0–9 space / # -`")
st.sidebar.caption("Pairs (j): " + ", ".join([f"{a}{b}" for a,b,_ in DIRECTION_PAIRS]))

st.sidebar.markdown("---")
st.sidebar.subheader("🔎 LLM Loss Check (optional)")
api_key_default = os.getenv("OPENAI_API_KEY", "")
api_key = st.sidebar.text_input("OpenAI API Key", value=api_key_default, type="password", help="Needed only for the LLM review step.")
llm_model = st.sidebar.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)

# ---------- helpers ----------
def rule_summary(trace: List[Dict]) -> List[str]:
    seen = []
    for t in trace:
        code = t["rule"]
        if code not in seen:
            seen.append(code)
    return seen

def collect_rules_by_field(trace: List[Dict], known_fields: List[str]) -> Dict[str, List[str]]:
    per_field: Dict[str, List[str]] = {f: [] for f in known_fields}
    for t in trace:
        fld = str(t.get("field", ""))
        codestr = t.get("rule", "")
        targets = [x.strip() for x in fld.split("/") if x.strip()] if "/" in fld else [fld]
        for f in targets:
            if f in per_field and codestr and codestr not in per_field[f]:
                per_field[f].append(codestr)
    return per_field

def chips_for_field(value: str, codes: List[str]) -> str:
    """Return HTML chips. Hide completely if the field is empty AND no rules fired."""
    if not value.strip() and not codes:
        return ""
    if not codes:
        return '<span class="rule-chip chip-none"><b>No rules</b></span>'
    return " ".join([f'<span class="rule-chip chip-ok"><b>{c}</b> {RULE_TITLES.get(c,c)}</span>' for c in codes])

def trim(x: str, n=80) -> str:
    return x if len(x) <= n else x[:n] + "…"

# ---------- Tabs ----------
t1, t2 = st.tabs(["🔤 Quick Test (Unparsed)", "🧱 Parsed Fields"])

# ---------- Tab 1 ----------
with t1:
    st.markdown("#### Input")
    c1, c2, c3 = st.columns([1.2,1.2,1])
    with c1:
        line1 = st.text_input("Address Line 1", placeholder="e.g., 456%Elm Apt**#5")
    with c2:
        line2 = st.text_input("Address Line 2 (optional)", placeholder="e.g., N W")
    with c3:
        street_name = st.text_input("Street Name (optional)", placeholder="e.g., Baker Avenue")

    st.caption("Quick examples")
    ex_col1, ex_col2, ex_col3, ex_col4 = st.columns(4)
    if ex_col1.button("456%Elm Apt**#5"):
        line1, line2, street_name = "456%Elm Apt**#5", "", "Elm Street"; st.rerun()
    if ex_col2.button("N W MAIN_ST"):
        line1, line2, street_name = "N W MAIN_ST", "", "N W MAIN_ST"; st.rerun()
    if ex_col3.button("#5  123 MAIN ST"):
        line1, line2, street_name = "#5  123 MAIN ST", "", ""; st.rerun()
    if ex_col4.button("Baker Avenue"):
        line1, line2, street_name = "", "", "Baker Avenue"; st.rerun()

    st.markdown('<div class="btnrow">', unsafe_allow_html=True)
    cbtn1, cbtn2 = st.columns([0.12, 0.12])
    with cbtn1:
        run = st.button("Normalize", type="primary")
    with cbtn2:
        clear = st.button("Clear")
    st.markdown('</div>', unsafe_allow_html=True)

    if clear:
        st.rerun()

    if run:
        before_obj = {"addressLine1": line1, "addressLine2": line2, "streetName": street_name}
        result = normalize_record(before_obj, suffix_lookup=suffix_lookup)
        trace = result.pop("__trace", [])
        fields_show = ["addressLine1", "addressLine2", "streetName", "streetTypeCode"]
        rules_by_field = collect_rules_by_field(trace, fields_show)

        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown("### Result")

        ca, cb, cc, cd = st.columns([1.3, 1.3, 1, 0.8])

        def render_field(col, field_key, label):
            val = result.get(field_key, "")
            col.markdown('<div class="field-card">', unsafe_allow_html=True)
            col.markdown(f'<div class="field-label">{label}</div>', unsafe_allow_html=True)
            col.text_input("", value=val, key=f"res_{field_key}", disabled=True, label_visibility="collapsed")
            chips_html = chips_for_field(val, rules_by_field.get(field_key, []))
            if chips_html:
                col.markdown(chips_html, unsafe_allow_html=True)
            col.markdown('</div>', unsafe_allow_html=True)

        render_field(ca, "addressLine1", "addressLine1")
        render_field(cb, "addressLine2", "addressLine2")
        render_field(cc, "streetName", "streetName")
        render_field(cd, "streetTypeCode", "streetTypeCode")

        st.markdown("#### Before → After")
        df_compare = pd.DataFrame(
            [
                ["addressLine1", line1, result.get("addressLine1","")],
                ["addressLine2", line2, result.get("addressLine2","")],
                ["streetName",   street_name, result.get("streetName","")],
                ["streetTypeCode", "", result.get("streetTypeCode","")],
            ],
            columns=["Field", "Input", "Output"]
        )
        st.dataframe(df_compare, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)  # end result-box

        # Overall rules
        codes_all = rule_summary(trace)
        st.markdown("#### Rules Invoked (Overall)")
        if codes_all:
            chips_all = " ".join([f'<span class="rule-chip"><b>{c}</b> {RULE_TITLES.get(c,c)}</span>' for c in codes_all])
            st.markdown(chips_all, unsafe_allow_html=True)
        else:
            st.info("No rule changed the input.")

        with st.expander("🔎 Semantic-loss check"):
            suspects = _heuristic_loss_scan(before_obj, result)
            if not suspects:
                st.success("Heuristic: no suspicious removals detected.")
            else:
                st.warning("Heuristic: possible important characters removed.")
                st.table(pd.DataFrame(suspects))

                # Fraction folding suggestion (purely local)
                def fold_fractions(s: str) -> str:
                    if not s:
                        return s
                    for k, v in FRACTION_MAP.items():
                        s = s.replace(k, f" {v} ").replace("  ", " ")
                    return re.sub(r"\s+", " ", s).strip()

                sug = {
                    "addressLine1": fold_fractions(before_obj.get("addressLine1")),
                    "addressLine2": fold_fractions(before_obj.get("addressLine2")),
                    "streetName":   fold_fractions(before_obj.get("streetName")),
                }
                st.caption("Suggestion (local): convert Unicode fractions to ASCII before normalization.")
                st.json(sug)

            col_llm1, col_llm2 = st.columns([0.25, 0.75])
            with col_llm1:
                run_llm = st.button("Run LLM check")
            with col_llm2:
                st.caption("Requires an OpenAI API key (set in the sidebar). The model analyzes BEFORE vs AFTER and suggests fixes.")

            if run_llm:
                if not api_key:
                    st.info("Provide an OpenAI API key in the sidebar to run the LLM review.")
                else:
                    llm_res = _llm_loss_check(before_obj, result, api_key=api_key, model=llm_model)
                    if llm_res:
                        if llm_res.get("important_removed"):
                            st.error("LLM: Important characters likely removed.")
                        else:
                            st.success("LLM: No important characters appear to be lost.")
                        st.json(llm_res)
                    else:
                        st.warning("No LLM response available.")

        with st.expander("Full Rule Trace", expanded=False):
            trace_rows = [{
                "Field": t["field"], "Rule": t["rule"], "Title": t["title"],
                "Detail": t.get("detail",""), "Count": t.get("count",""),
                "Before": trim(str(t.get("before",""))), "After": trim(str(t.get("after","")))
            } for t in trace]
            st.dataframe(pd.DataFrame(trace_rows), use_container_width=True)

        st.download_button("📥 Download JSON", data=json.dumps(result, indent=2),
                           file_name="normalized_unparsed.json", mime="application/json")

# ---------- Tab 2 ----------
# ---------- TAB 2: Parsed Fields (drop-in replacement) ----------
with t2:
    st.markdown("#### Input")

    # Use a form so changing inputs doesn't rerun until you click "Normalize Parsed"
    with st.form("parsed_form", clear_on_submit=False):
        colA, colB, colC = st.columns(3)

        # Persist inputs across reruns
        def _sv(k, default=""):
            return st.session_state.get(k, default)

        with colA:
            addressNumber   = st.text_input("addressNumber",       value=_sv("p_addressNumber"))
            predir          = st.text_input("predirectionalCode",  value=_sv("p_predir"))
            postdir         = st.text_input("postdirectionalCode", value=_sv("p_postdir"))
            unitTypeCode    = st.text_input("unitTypeCode",        value=_sv("p_unitTypeCode"))
        with colB:
            unitNumber      = st.text_input("unitNumber",          value=_sv("p_unitNumber"))
            streetTypeCode  = st.text_input("streetTypeCode",      value=_sv("p_streetTypeCode"))
            cityName        = st.text_input("cityName",            value=_sv("p_cityName"))
            stateCode       = st.text_input("stateCode",           value=_sv("p_stateCode"))
        with colC:
            zipCode         = st.text_input("zipCode",             value=_sv("p_zipCode"))
            zipExt          = st.text_input("zipExtentionCode",    value=_sv("p_zipExt"))
            p_line1         = st.text_input("addressLine1 (optional)", value=_sv("p_line1"))
            p_line2         = st.text_input("addressLine2 (optional)", value=_sv("p_line2"))
            p_street        = st.text_input("streetName (optional)",   value=_sv("p_street"))

        cA, cB = st.columns([0.18, 0.18])
        with cA:
            submitted = st.form_submit_button("Normalize Parsed", type="primary")
        with cB:
            clear2 = st.form_submit_button("Clear Inputs")

    # Clear everything (inputs + outputs) and rerun once
    if clear2:
        for k in (
            "p_addressNumber","p_predir","p_postdir","p_unitTypeCode",
            "p_unitNumber","p_streetTypeCode","p_cityName","p_stateCode",
            "p_zipCode","p_zipExt","p_line1","p_line2","p_street",
            "parsed_before","parsed_result","parsed_trace"
        ):
            st.session_state[k] = "" if k.startswith("p_") else (None if k != "parsed_trace" else [])
        st.experimental_rerun()

    # Compute normalization on submit and store in session (so LLM button doesn't "lose" results)
    if submitted:
        # Save inputs for persistence
        st.session_state.update({
            "p_addressNumber": addressNumber, "p_predir": predir, "p_postdir": postdir,
            "p_unitTypeCode": unitTypeCode, "p_unitNumber": unitNumber, "p_streetTypeCode": streetTypeCode,
            "p_cityName": cityName, "p_stateCode": stateCode, "p_zipCode": zipCode, "p_zipExt": zipExt,
            "p_line1": p_line1, "p_line2": p_line2, "p_street": p_street,
        })

        record = {
            "addressNumber": addressNumber, "predirectionalCode": predir, "postdirectionalCode": postdir,
            "streetTypeCode": streetTypeCode, "unitNumber": unitNumber, "unitTypeCode": unitTypeCode,
            "cityName": cityName, "stateCode": stateCode, "zipCode": zipCode, "zipExtentionCode": zipExt,
            "addressLine1": p_line1, "addressLine2": p_line2, "streetName": p_street,
        }
        before_obj = {
            "addressLine1": p_line1 or "", "addressLine2": p_line2 or "", "streetName": p_street or ""
        }

        result = normalize_record(record, suffix_lookup=suffix_lookup)
        trace = result.pop("__trace", [])

        st.session_state.parsed_before = before_obj
        st.session_state.parsed_result = result
        st.session_state.parsed_trace = trace

    # Render last normalization result from session (if any)
    if st.session_state.parsed_result is not None:
        result = st.session_state.parsed_result
        trace  = st.session_state.parsed_trace
        before_obj = st.session_state.parsed_before or {"addressLine1":"", "addressLine2":"", "streetName":""}

        # Per-field rule summary
        fields_all = [
            "addressNumber","predirectionalCode","postdirectionalCode","unitTypeCode",
            "unitNumber","streetTypeCode","cityName","stateCode","zipCode","zipExtentionCode",
            "addressLine1","addressLine2","streetName"
        ]
        rules_by_field = collect_rules_by_field(trace, fields_all)

        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown("### Result")

        rows = []
        for f in fields_all:
            val = result.get(f, "")
            rows.append({
                "Field": f,
                "Value": val,
                "Rules": chips_for_field(val, rules_by_field.get(f, []))
            })
        df = pd.DataFrame(rows, columns=["Field", "Value", "Rules"])
        # Render HTML so the chips show up
        st.write(pd.DataFrame.to_html(df, escape=False, index=False), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # A BIG, OBVIOUS LLM BUTTON directly under the result (persists state, so no data loss)
        llm_parsed_under = st.button("🔍 Run LLM check (parsed)", key="llm_parsed_under", type="secondary")
        if llm_parsed_under:
            if not api_key:
                st.info("Provide an OpenAI API key in the sidebar to run the LLM review.")
            else:
                llm_res = _llm_loss_check(before_obj, result, api_key=api_key, model=llm_model)
                if llm_res:
                    if llm_res.get("important_removed"):
                        st.error("LLM: Important characters likely removed.")
                    else:
                        st.success("LLM: No important characters appear to be lost.")
                    st.json(llm_res)
                else:
                    st.warning("No LLM response available.")

        # Heuristic semantic-loss check (always available)
        with st.expander("🔎 Semantic-loss check", expanded=False):
            suspects = _heuristic_loss_scan(before_obj, result)
            if not suspects:
                st.success("Heuristic: no suspicious removals detected.")
            else:
                st.warning("Heuristic: possible important characters removed.")
                st.table(pd.DataFrame(suspects))

        # Overall rule list
        codes_all = rule_summary(trace)
        st.markdown("#### Rules Invoked (Overall)")
        if codes_all:
            chips_all = " ".join([f'<span class="rule-chip"><b>{c}</b> {RULE_TITLES.get(c,c)}</span>' for c in codes_all])
            st.markdown(chips_all, unsafe_allow_html=True)
        else:
            st.info("No rule changed the input.")

        # Full trace
        with st.expander("Full Rule Trace", expanded=False):
            trace_rows = [{
                "Field": t["field"], "Rule": t["rule"], "Title": t["title"],
                "Detail": t.get("detail",""), "Count": t.get("count",""),
                "Before": (str(t.get("before",""))[:80] + "…") if len(str(t.get("before",""))) > 80 else str(t.get("before","")),
                "After":  (str(t.get("after",""))[:80]  + "…") if len(str(t.get("after","")))  > 80 else str(t.get("after",""))
            } for t in trace]
            st.dataframe(pd.DataFrame(trace_rows), use_container_width=True)

        st.download_button("📥 Download JSON", data=json.dumps(result, indent=2),
                           file_name="normalized_parsed.json", mime="application/json")

    else:
        st.info("Enter values and click **Normalize Parsed** to see results here.")
# ---------- END TAB 2 ----------


# Footer
st.markdown("---")
st.caption("Green chip = rules applied for that field • Red chip = field had content but bypassed all rules • Chips hidden for empty fields • Optional LLM check flags semantic loss (e.g., ½ → 1/2).")
