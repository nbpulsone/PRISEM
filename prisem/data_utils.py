import re
from dataclasses import dataclass, field
from typing import Dict, List

# ----------------------------- DITTO data utils ------------------------------
_LANG_TAG = re.compile(r"@[a-z]{2,3}\b", re.IGNORECASE)
_COL_VAL_RE = re.compile(
    r"COL\s+([^\s]+)\s+VAL\s+(.*?)(?=\s+COL\s+\S+\s+VAL\s+|$)",
    re.IGNORECASE | re.DOTALL,
)
_WS = re.compile(r"\s+")

@dataclass
class ValidationData:
    rf_correct: int = 0
    plm_correct: int = 0
    llm_correct: int = 0

@dataclass
class PairExample:
    left: str
    right: str
    label: int
    index: int
    cc: int = 0
    validation_data: ValidationData = field(default_factory=ValidationData)

def read_ditto_file(path: str, limit: int = 0, corner_case: bool = False) -> List[PairExample]:
    corner_case = corner_case or "_cc_" in path
    examples: List[PairExample] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            try:
                label = int(parts[-2] if corner_case else parts[-1])
                cc = int(parts[-1]) if corner_case else 0
            except ValueError as e:
                continue
            examples.append(PairExample(parts[0], parts[1], label, i, cc, ValidationData()))
            if limit and len(examples) >= limit:
                break
    return examples


def parse_ditto_kv(s: str) -> Dict[str, str]:
    kv: Dict[str, str] = {}
    for m in _COL_VAL_RE.finditer(s):
        attr = m.group(1).strip().replace("_", " ").lower()
        val = m.group(2).strip()
        val = _LANG_TAG.sub("", val).strip()
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = val[1:-1]
        q = re.match(r'^"([^"]*)"', val)
        if q:
            val = q.group(1)
        val = _WS.sub(" ", val).strip()
        if val.lower() in {"none", "nan", "null"}:
            val = ""
        kv[attr] = val
    return kv


def serialize_for_llm(s: str, multiline: bool = False) -> str:
    kv = parse_ditto_kv(s)
    if not kv:
        return s.strip()
    items = [(k, v if v else "N/A") for k, v in kv.items()]
    if multiline:
        return "\n".join(f"- {k}: {v}" for k, v in items)
    return ", ".join(f"{k}: {v}" for k, v in items)


def token_set(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = token_set(a), token_set(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def rf_features(left: str, right: str) -> Dict[str, float]:
    """Magellan-style attribute comparison features for DITTO strings."""
    lkv, rkv = parse_ditto_kv(left), parse_ditto_kv(right)
    attrs = sorted(set(lkv) | set(rkv))
    feats: Dict[str, float] = {}
    feats["record_jaccard"] = jaccard(" ".join(lkv.values()) or left, " ".join(rkv.values()) or right)
    feats["num_attrs_left"] = float(len(lkv))
    feats["num_attrs_right"] = float(len(rkv))
    feats["num_attrs_overlap"] = float(len(set(lkv) & set(rkv)))
    for attr in attrs:
        lv, rv = lkv.get(attr, ""), rkv.get(attr, "")
        feats[f"{attr}__both_present"] = float(bool(lv) and bool(rv))
        feats[f"{attr}__exact"] = float(bool(lv) and bool(rv) and lv.lower() == rv.lower())
        feats[f"{attr}__jaccard"] = jaccard(lv, rv)
        feats[f"{attr}__len_ratio"] = min(len(lv), len(rv)) / max(len(lv), len(rv), 1)
    return feats
