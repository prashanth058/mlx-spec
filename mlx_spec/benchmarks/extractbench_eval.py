"""Deterministic ExtractBench field-level accuracy evaluator (Unified Value F1 + Non-Null F1).

Implements ExtractBench's field_rules comparators (case_insensitive, exact, enum,
boolean, number, currency, date, address, name, phone), OR-acceptable evidence values,
and keyless Hungarian alignment for unordered arrays of records.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import math
import re
from typing import Any


_ADDR_ABBREV = {
    "street": "st",
    "avenue": "ave",
    "road": "rd",
    "boulevard": "blvd",
    "drive": "dr",
    "lane": "ln",
    "court": "ct",
    "suite": "ste",
    "apartment": "apt",
    "building": "bldg",
    "floor": "fl",
    "north": "n",
    "south": "s",
    "east": "e",
    "west": "w",
    "parkway": "pkwy",
    "highway": "hwy",
    "place": "pl",
    "circle": "cir",
    "terrace": "ter",
}

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%m/%d/%y",
    "%m-%d-%y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%d %B %Y",
    "%d %b %Y",
    "%d-%b-%Y",
    "%d-%b-%y",
    "%Y%m%d",
)


@dataclass
class DocEvalScore:
    valid_json: bool
    unified_precision: float
    unified_recall: float
    unified_f1: float
    non_null_precision: float
    non_null_recall: float
    non_null_f1: float
    tp: int
    pred_cells: int
    gt_cells: int
    nn_tp: int
    nn_pred_cells: int
    nn_gt_cells: int


def parse_json_output(text: str) -> tuple[Any | None, bool]:
    """Parse model JSON output, stripping optional markdown code fences."""
    t = text.strip()
    if not t:
        return None, False
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            t = "\n".join(lines[1:-1]).strip()
        else:
            t = t.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(t), True
    except Exception:
        pass
    # Fallback: check if wrapped in prose with a single top-level {...}
    start = t.find("{")
    end = t.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(t[start : end + 1]), True
        except Exception:
            return None, False
    return None, False


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def _parse_number(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else None
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    s = re.sub(r"[$€£¥,\s%]", "", s)
    if not s:
        return None
    try:
        num = float(s)
        if not math.isfinite(num):
            return None
        return -num if neg else num
    except ValueError:
        return None


def _parse_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0"):
            return False
    return None


def _parse_date(val: Any) -> tuple[int, int, int] | None:
    if not isinstance(val, str):
        return None
    s = _norm_ws(val)
    # Strip ISO timestamp suffix if present
    if "T" in s and len(s) >= 10:
        s = s.split("T", 1)[0]
    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(s, fmt)
            return (dt.year, dt.month, dt.day)
        except ValueError:
            continue
    return None


def _norm_address(s: str) -> str:
    s = re.sub(r"[.,#;:]", " ", s.lower())
    tokens = [_ADDR_ABBREV.get(tok, tok) for tok in s.split()]
    return " ".join(tokens)


def _norm_phone(s: str) -> str:
    digits = re.sub(r"\D", "", s)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits


def _norm_name(s: str) -> str:
    s = re.sub(r"[.,]", " ", s.lower())
    return _norm_ws(s)


def compare_scalar(pred: Any, expected: Any, comparator: str = "case_insensitive") -> bool:
    """Compare a single scalar cell using an ExtractBench comparator."""
    if pred is None and expected is None:
        return True
    if pred is None or expected is None:
        return False

    comp = comparator if isinstance(comparator, str) else "case_insensitive"

    if comp == "boolean":
        pb, eb = _parse_bool(pred), _parse_bool(expected)
        return pb is not None and eb is not None and pb == eb

    if comp in ("number", "currency"):
        pn, en = _parse_number(pred), _parse_number(expected)
        if pn is not None and en is not None:
            tol = max(1e-4, 1e-3 * max(abs(pn), abs(en)))
            if comp == "currency":
                tol = max(0.015, tol)
            return abs(pn - en) <= tol
        return _norm_ws(str(pred)).lower() == _norm_ws(str(expected)).lower()

    if comp == "date":
        pd, ed = _parse_date(pred), _parse_date(expected)
        if pd is not None and ed is not None:
            return pd == ed
        return _norm_ws(str(pred)).lower() == _norm_ws(str(expected)).lower()

    if comp == "phone":
        return _norm_phone(str(pred)) == _norm_phone(str(expected))

    if comp == "address":
        return _norm_address(str(pred)) == _norm_address(str(expected))

    if comp == "name":
        return _norm_name(str(pred)) == _norm_name(str(expected))

    if comp == "exact":
        return _norm_ws(str(pred)) == _norm_ws(str(expected))

    # Default: case_insensitive / enum
    return _norm_ws(str(pred)).lower() == _norm_ws(str(expected)).lower()


def _count_leaf_cells(obj: Any) -> tuple[int, int]:
    """Return (total_leaf_cells, non_null_leaf_cells) in a JSON value."""
    if isinstance(obj, dict):
        tot = 0
        nn = 0
        for v in obj.values():
            t, n = _count_leaf_cells(v)
            tot += t
            nn += n
        return tot, nn
    if isinstance(obj, list):
        if not obj:
            return 1, 0
        tot = 0
        nn = 0
        for item in obj:
            t, n = _count_leaf_cells(item)
            tot += t
            nn += n
        return tot, nn
    return 1, (0 if obj is None else 1)


def _extract_rule_info(field_rules: dict[str, Any] | None, key: str) -> tuple[Any, list[Any]]:
    if not isinstance(field_rules, dict):
        return "case_insensitive", []
    rule = field_rules.get(key)
    if not isinstance(rule, dict):
        return "case_insensitive", []
    comp = rule.get("comparator", "case_insensitive")
    alts: list[Any] = []
    for ev in rule.get("evidence") or []:
        if isinstance(ev, dict) and "value" in ev:
            alts.append(ev["value"])
    return comp, alts


def _scalar_matches_any(pred: Any, expected: Any, comp: str, alts: list[Any]) -> bool:
    if compare_scalar(pred, expected, comp):
        return True
    for alt in alts:
        if compare_scalar(pred, alt, comp):
            return True
    return False


def _align_rows(scores: list[list[int]]) -> list[tuple[int, int]]:
    """Find optimal 1-to-1 row pairing maximizing total cell matches."""
    n_gt = len(scores)
    n_pred = len(scores[0]) if n_gt else 0
    if n_gt == 0 or n_pred == 0:
        return []

    if n_gt * n_pred <= 40_000:
        try:
            from scipy.optimize import linear_sum_assignment  # type: ignore

            cost = [[-s for s in row] for row in scores]
            row_ind, col_ind = linear_sum_assignment(cost)
            return [(int(r), int(c)) for r, c in zip(row_ind, col_ind) if scores[int(r)][int(c)] > 0]
        except Exception:
            pass

    # Deterministic greedy fallback for huge arrays or when scipy is absent
    pairs: list[tuple[int, int, int]] = []
    for i in range(n_gt):
        row = scores[i]
        for j in range(n_pred):
            if row[j] > 0:
                pairs.append((row[j], i, j))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_r: set[int] = set()
    used_c: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _, i, j in pairs:
        if i not in used_r and j not in used_c:
            used_r.add(i)
            used_c.add(j)
            matched.append((i, j))
    return matched


class _Counters:
    __slots__ = ("tp", "pred", "gt", "nn_tp", "nn_pred", "nn_gt")

    def __init__(self) -> None:
        self.tp = 0
        self.pred = 0
        self.gt = 0
        self.nn_tp = 0
        self.nn_pred = 0
        self.nn_gt = 0

    def add(self, other: _Counters) -> None:
        self.tp += other.tp
        self.pred += other.pred
        self.gt += other.gt
        self.nn_tp += other.nn_tp
        self.nn_pred += other.nn_pred
        self.nn_gt += other.nn_gt


def _score_values(
    pred: Any,
    expected: Any,
    comp: Any = "case_insensitive",
    alts: list[Any] | None = None,
    field_rules: dict[str, Any] | None = None,
) -> _Counters:
    c = _Counters()
    alts = alts or []

    # 1. Dict vs Dict
    if isinstance(expected, dict):
        if not isinstance(pred, dict):
            gt_t, gt_nn = _count_leaf_cells(expected)
            c.gt += gt_t
            c.nn_gt += gt_nn
            if pred is not None:
                p_t, p_nn = _count_leaf_cells(pred)
                c.pred += p_t
                c.nn_pred += p_nn
            return c

        sub_comp_map = comp if isinstance(comp, dict) else {}
        all_keys = list(expected.keys()) + [k for k in pred.keys() if k not in expected]
        for k in all_keys:
            in_exp = k in expected
            in_pred = k in pred
            if in_exp and in_pred:
                if field_rules is not None and k in field_rules:
                    k_comp, k_alts = _extract_rule_info(field_rules, k)
                else:
                    k_comp = sub_comp_map.get(k, "case_insensitive")
                    k_alts = []
                c.add(_score_values(pred[k], expected[k], comp=k_comp, alts=k_alts, field_rules=None))
            elif in_exp:
                gt_t, gt_nn = _count_leaf_cells(expected[k])
                c.gt += gt_t
                c.nn_gt += gt_nn
            else:
                # Extra key predicted that is not in expected
                if pred[k] is not None:
                    p_t, p_nn = _count_leaf_cells(pred[k])
                    c.pred += p_t
                    c.nn_pred += p_nn
        return c

    # 2. List vs List
    if isinstance(expected, list):
        if not isinstance(pred, list):
            gt_t, gt_nn = _count_leaf_cells(expected)
            c.gt += gt_t
            c.nn_gt += gt_nn
            if pred is not None:
                p_t, p_nn = _count_leaf_cells(pred)
                c.pred += p_t
                c.nn_pred += p_nn
            return c

        if not expected and not pred:
            c.tp += 1
            c.pred += 1
            c.gt += 1
            return c
        if not expected:
            p_t, p_nn = _count_leaf_cells(pred)
            c.pred += p_t
            c.nn_pred += p_nn
            c.gt += 1
            return c
        if not pred:
            gt_t, gt_nn = _count_leaf_cells(expected)
            c.gt += gt_t
            c.nn_gt += gt_nn
            c.pred += 1
            return c

        # Array of records (dicts) -> Hungarian row matching
        if any(isinstance(x, dict) for x in expected):
            # Fast heuristic pre-score matrix for large arrays (>120 rows)
            n_gt, n_pred = len(expected), len(pred)
            if n_gt * n_pred <= 25_000:
                score_mat: list[list[int]] = []
                cell_cache: dict[tuple[int, int], _Counters] = {}
                for i, e_row in enumerate(expected):
                    row_scores: list[int] = []
                    for j, p_row in enumerate(pred):
                        sc = _score_values(p_row, e_row, comp=comp)
                        cell_cache[(i, j)] = sc
                        # Prioritize non-null matches heavily, break ties with total matches
                        row_scores.append(sc.nn_tp * 100 + sc.tp)
                    score_mat.append(row_scores)
                matched = _align_rows(score_mat)
                matched_gt = {i for i, _ in matched}
                matched_pred = {j for _, j in matched}
                for i, j in matched:
                    c.add(cell_cache[(i, j)])
            else:
                # For very large tables (e.g. 500-row 13F), match by first non-null string key greedily
                matched_gt = set()
                matched_pred = set()
                pred_by_sig: dict[str, list[int]] = {}
                for j, p_row in enumerate(pred):
                    if isinstance(p_row, dict):
                        vals = [str(v).strip().lower() for v in p_row.values() if isinstance(v, str) and v.strip()]
                        sig = vals[0] if vals else ""
                    else:
                        sig = str(p_row).strip().lower()
                    pred_by_sig.setdefault(sig, []).append(j)
                for i, e_row in enumerate(expected):
                    if isinstance(e_row, dict):
                        vals = [str(v).strip().lower() for v in e_row.values() if isinstance(v, str) and v.strip()]
                        sig = vals[0] if vals else ""
                    else:
                        sig = str(e_row).strip().lower()
                    cand = [j for j in pred_by_sig.get(sig, []) if j not in matched_pred]
                    if cand:
                        best_j = max(cand[:8], key=lambda j: _score_values(pred[j], e_row, comp=comp).tp)
                        matched_gt.add(i)
                        matched_pred.add(best_j)
                        c.add(_score_values(pred[best_j], e_row, comp=comp))

            for i, e_row in enumerate(expected):
                if i not in matched_gt:
                    gt_t, gt_nn = _count_leaf_cells(e_row)
                    c.gt += gt_t
                    c.nn_gt += gt_nn
            for j, p_row in enumerate(pred):
                if j not in matched_pred:
                    p_t, p_nn = _count_leaf_cells(p_row)
                    c.pred += p_t
                    c.nn_pred += p_nn
            return c

        # Scalar list -> unordered multiset matching
        str_comp = comp if isinstance(comp, str) else "case_insensitive"
        used: set[int] = set()
        for e_item in expected:
            c.gt += 1
            if e_item is not None:
                c.nn_gt += 1
            found = -1
            for j, p_item in enumerate(pred):
                if j not in used and compare_scalar(p_item, e_item, str_comp):
                    found = j
                    break
            if found != -1:
                used.add(found)
                c.tp += 1
                if e_item is not None:
                    c.nn_tp += 1
        for p_item in pred:
            c.pred += 1
            if p_item is not None:
                c.nn_pred += 1
        return c

    # 3. Leaf scalar
    str_comp = comp if isinstance(comp, str) else "case_insensitive"
    c.gt += 1
    c.pred += 1
    if expected is not None:
        c.nn_gt += 1
    if pred is not None:
        c.nn_pred += 1

    if _scalar_matches_any(pred, expected, str_comp, alts):
        c.tp += 1
        if expected is not None and pred is not None:
            c.nn_tp += 1
    return c


def _prf(tp: int, pred: int, gt: int) -> tuple[float, float, float]:
    p = tp / pred if pred > 0 else (1.0 if gt == 0 else 0.0)
    r = tp / gt if gt > 0 else (1.0 if pred == 0 else 0.0)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


def score_extractbench_doc(
    pred_text: str,
    expected_obj: Any,
    field_rules: dict[str, Any] | None = None,
) -> DocEvalScore:
    """Score one predicted JSON string against ExtractBench ground truth."""
    pred_obj, valid = parse_json_output(pred_text)
    if not valid or pred_obj is None:
        gt_t, gt_nn = _count_leaf_cells(expected_obj)
        return DocEvalScore(
            valid_json=False,
            unified_precision=0.0,
            unified_recall=0.0,
            unified_f1=0.0,
            non_null_precision=0.0,
            non_null_recall=0.0,
            non_null_f1=0.0,
            tp=0,
            pred_cells=0,
            gt_cells=gt_t,
            nn_tp=0,
            nn_pred_cells=0,
            nn_gt_cells=gt_nn,
        )

    c = _score_values(pred_obj, expected_obj, field_rules=field_rules)
    up, ur, uf1 = _prf(c.tp, c.pred, c.gt)
    np_, nr, nf1 = _prf(c.nn_tp, c.nn_pred, c.nn_gt)
    return DocEvalScore(
        valid_json=True,
        unified_precision=up,
        unified_recall=ur,
        unified_f1=uf1,
        non_null_precision=np_,
        non_null_recall=nr,
        non_null_f1=nf1,
        tp=c.tp,
        pred_cells=c.pred,
        gt_cells=c.gt,
        nn_tp=c.nn_tp,
        nn_pred_cells=c.nn_pred,
        nn_gt_cells=c.nn_gt,
    )
