"""Deterministic, zero-judge verification and graded scoring for Track 1 log/RCA tasks."""

import json
import re
from dataclasses import dataclass
from typing import Any

from halo.rewards.graders.matching import is_correct_answer

FAULT_ALIASES: dict[str, str] = {
    "memory": "mem",
    "memory_leak": "mem",
    "oom": "mem",
    "cpu_stress": "cpu",
    "cpu_hog": "cpu",
    "disk_io": "disk",
    "disk_fill": "disk",
    "network_delay": "delay",
    "latency": "delay",
    "network_loss": "loss",
    "packet_loss": "loss",
    "socket_error": "socket",
}

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class GradeBreakdown:
    """Deterministic score in ``[0.0, 1.0]`` paired with strict binary exact-match status."""

    score: float
    exact_match: bool
    task_kind: str


def normalize_identifier(value: Any) -> str:
    """Lowercase and strip surrounding quotes, backticks, and whitespace."""
    return str(value).strip().strip("`\"'").strip().lower()


def normalize_fault(value: Any) -> str:
    """Canonicalize fault names across RCAEval, ops-lite, and synthetic incidents."""
    token = re.sub(r"[\s\-_]+", "_", normalize_identifier(value)).strip("_")
    return FAULT_ALIASES.get(token, token)


def normalize_path(value: Any) -> str:
    """Normalize a repository-relative path for CI failure localization matching."""
    cleaned = normalize_identifier(value).replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    index = 0
    length = len(text)
    while index < length:
        brace = text.find("{", index)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            index = brace + 1
            continue
        if isinstance(obj, dict):
            found.append(obj)
            index = end
        else:
            index = brace + 1
    return found


def parse_answer_payload(text: str) -> dict[str, Any] | None:
    """Extract a single unambiguous JSON object from ``text``, refusing conflicting hedges."""
    stripped = str(text).strip()
    if not stripped:
        return None
    try:
        direct = json.loads(stripped)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    fenced = _FENCED_JSON_RE.findall(stripped)
    candidates: list[dict[str, Any]] = []
    for block in fenced:
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            candidates.append(parsed)
    if not candidates:
        candidates = _extract_json_objects(stripped)
    if not candidates:
        return None
    canonical = {json.dumps(item, sort_keys=True) for item in candidates}
    if len(canonical) != 1:
        return None
    return candidates[0]


def _coerce_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def _set_f1(predicted: set[str], expected: set[str]) -> float:
    if not expected and not predicted:
        return 1.0
    if not expected or not predicted:
        return 0.0
    hits = len(predicted & expected)
    if hits == 0:
        return 0.0
    precision = hits / len(predicted)
    recall = hits / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def _file_matches(predicted: str, expected: str) -> bool:
    if not predicted or not expected:
        return False
    if predicted == expected:
        return True
    # Allow matching a unique filename when the expected path is nested (e.g., foo.rs vs a/b/foo.rs).
    return "/" not in predicted and expected.endswith("/" + predicted)


def _file_set_f1(predicted: set[str], expected: set[str]) -> float:
    if not expected and not predicted:
        return 1.0
    if not expected or not predicted:
        return 0.0
    matched_expected: set[str] = set()
    matched_predicted = 0
    for pred in predicted:
        hit = next((exp for exp in expected if _file_matches(pred, exp)), None)
        if hit is not None:
            matched_predicted += 1
            matched_expected.add(hit)
    if not matched_expected:
        return 0.0
    precision = matched_predicted / len(predicted)
    recall = len(matched_expected) / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def _grade_rca_single(response: str, spec: dict[str, Any]) -> GradeBreakdown:
    payload = parse_answer_payload(response)
    if payload is None:
        return GradeBreakdown(0.0, False, "rca_single")
    expected_service = normalize_identifier(spec["service"])
    expected_fault = normalize_fault(spec["fault"]) if spec.get("fault") else ""
    pred_service = normalize_identifier(payload.get("service", ""))
    pred_fault = normalize_fault(payload.get("fault", ""))
    service_ok = bool(pred_service) and pred_service == expected_service
    if not expected_fault:
        return GradeBreakdown(1.0 if service_ok else 0.0, service_ok, "rca_single")
    fault_ok = bool(pred_fault) and pred_fault == expected_fault
    score = (0.6 if service_ok else 0.0) + (0.4 if fault_ok else 0.0)
    return GradeBreakdown(round(score, 6), service_ok and fault_ok, "rca_single")


def _grade_rca_multi(response: str, spec: dict[str, Any]) -> GradeBreakdown:
    payload = parse_answer_payload(response)
    if payload is None:
        return GradeBreakdown(0.0, False, "rca_multi")
    required_services = {normalize_identifier(s) for s in _coerce_string_list(spec.get("services"))}
    optional_services = {normalize_identifier(s) for s in _coerce_string_list(spec.get("optional_services"))}
    expected_faults = {normalize_fault(f) for f in _coerce_string_list(spec.get("faults"))}

    raw_services = payload.get("services") if "services" in payload else payload.get("service")
    raw_faults = payload.get("faults") if "faults" in payload else payload.get("fault")
    pred_services = {normalize_identifier(s) for s in _coerce_string_list(raw_services)} - optional_services
    pred_faults = {normalize_fault(f) for f in _coerce_string_list(raw_faults)}

    service_f1 = _set_f1(pred_services, required_services)
    if not expected_faults:
        exact = pred_services == required_services
        return GradeBreakdown(round(service_f1, 6), exact, "rca_multi")

    fault_f1 = _set_f1(pred_faults, expected_faults)
    score = 0.7 * service_f1 + 0.3 * fault_f1
    exact = pred_services == required_services and pred_faults == expected_faults
    return GradeBreakdown(round(score, 6), exact, "rca_multi")


def _grade_ci_log(response: str, spec: dict[str, Any]) -> GradeBreakdown:
    payload = parse_answer_payload(response)
    if payload is None:
        return GradeBreakdown(0.0, False, "ci_log")
    expected_category = normalize_fault(spec.get("category", ""))
    expected_files = {normalize_path(f) for f in _coerce_string_list(spec.get("relevant_files")) if normalize_path(f)}

    raw_category = payload.get("category", payload.get("failure_category", ""))
    raw_files = payload.get("files", payload.get("relevant_files", payload.get("file")))
    pred_category = normalize_fault(raw_category)
    pred_files = {normalize_path(f) for f in _coerce_string_list(raw_files) if normalize_path(f)}

    cat_ok = bool(expected_category) and pred_category == expected_category
    if not expected_files:
        return GradeBreakdown(1.0 if cat_ok else 0.0, cat_ok, "ci_log")
    file_f1 = _file_set_f1(pred_files, expected_files)
    score = (0.5 if cat_ok else 0.0) + 0.5 * file_f1
    exact = cat_ok and file_f1 == 1.0
    return GradeBreakdown(round(score, 6), exact, "ci_log")


def _grade_log_query(response: str, spec: dict[str, Any]) -> GradeBreakdown:
    expected = spec["expected"]
    payload = parse_answer_payload(response)
    if isinstance(expected, dict):
        if payload is None or not expected:
            return GradeBreakdown(0.0, False, "log_query")
        matched = sum(
            1 for key, target in expected.items() if key in payload and is_correct_answer(payload[key], target)
        )
        score = matched / len(expected)
        return GradeBreakdown(round(score, 6), matched == len(expected), "log_query")

    candidate = payload["answer"] if payload is not None and "answer" in payload else response
    ok = is_correct_answer(candidate, expected)
    return GradeBreakdown(1.0 if ok else 0.0, ok, "log_query")


def load_answer_spec(expected: Any) -> dict[str, Any]:
    """Decode the serialized grading spec stored in a dataset row's ``answer`` column."""
    if isinstance(expected, dict):
        return expected
    text = str(expected).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"task_kind": "log_query", "expected": text}
    if isinstance(parsed, dict) and "task_kind" in parsed:
        return parsed
    return {"task_kind": "log_query", "expected": parsed}


def grade_response(response: str, expected: Any) -> GradeBreakdown:
    """Grade ``response`` against ``expected`` deterministically without an LLM judge."""
    spec = load_answer_spec(expected)
    task_kind = spec.get("task_kind", "log_query")
    if task_kind == "rca_single":
        return _grade_rca_single(response, spec)
    if task_kind == "rca_multi":
        return _grade_rca_multi(response, spec)
    if task_kind == "ci_log":
        return _grade_ci_log(response, spec)
    if task_kind == "log_query":
        return _grade_log_query(response, spec)
    raise ValueError(f"Unsupported Track 1 task_kind {task_kind!r}")
