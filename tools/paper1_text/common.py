"""Shared parsing, CMUdict, frequency, and reporting helpers for Paper #1 tools."""

from __future__ import annotations

import csv
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from tools.module_roots import make_importable, module_root

TOOL_DIR = Path(__file__).resolve().parent
ALLOWED_PASSAGE_IDS = {"A1", "A2", "B1", "B2", "B3", "C1", "C2", "D1", "E1", "E2", "F1", "F2"}
TOKEN_RE = re.compile(r"\d+|[A-Za-z]+(?:['’][A-Za-z]+)*")
DIGIT_RE = re.compile(r"\d")
ABBREVIATION_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|etc|vs|approx|dept)\.(?=\W|$)|"
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|St)\b|\b(?:e\.g|i\.e)\.(?=\W|$)",
    re.IGNORECASE,
)
INITIALISM_RE = re.compile(r"\b(?:[A-Za-z]\.){2,}")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,}\b")
CONTRACTION_RE = re.compile(r"(?:n['’]t|['’](?:re|ve|ll|d|m)\b|\by['’]all\b)", re.I)
S_CONTRACTIONS = {
    "it's",
    "he's",
    "she's",
    "that's",
    "there's",
    "here's",
    "what's",
    "who's",
    "where's",
    "when's",
    "why's",
    "how's",
    "let's",
}
BOUNDARY_PAUSE_RE = re.compile(r"[,;:!?—–]")


class InputConfigurationError(ValueError):
    """An input path is unset, missing, or malformed."""


def default_config_path() -> Path:
    return TOOL_DIR / "config.yaml"


def load_yaml(path: Path) -> Any:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise InputConfigurationError(
            "PyYAML is required; install tools/paper1_text/requirements.txt"
        ) from exc
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(path: Path | None = None) -> tuple[dict[str, Any], Path]:
    config_file = (path or default_config_path()).expanduser().resolve()
    if not config_file.is_file():
        raise InputConfigurationError(f"configuration file not found: {config_file}")
    config = load_yaml(config_file) or {}
    if not isinstance(config, dict):
        raise InputConfigurationError(f"configuration must be a YAML mapping: {config_file}")
    config.setdefault("inputs", {})
    config.setdefault("data_label", "user-provided")
    return config, config_file.parent


def configured_path(
    config: dict[str, Any],
    config_dir: Path,
    key: str,
    override: str | Path | None = None,
    *,
    display_name: str | None = None,
) -> Path:
    value = override if override is not None else config.get("inputs", {}).get(key, "")
    label = display_name or key
    if value is None or not str(value).strip():
        raise InputConfigurationError(
            f"required input '{label}' is not configured: set inputs.{key} in "
            f"{config_dir / 'config.yaml'} or pass its CLI option"
        )
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path) if override is not None else (config_dir / path)
    path = path.resolve()
    if not path.is_file():
        raise InputConfigurationError(f"required input '{label}' does not exist: {path}")
    return path


def load_rules(config: dict[str, Any], config_dir: Path) -> dict[str, dict[str, Any]]:
    value = config.get("inputs", {}).get("rules", "rules.yaml")
    path = Path(value)
    if not path.is_absolute():
        path = config_dir / path
    if not path.is_file():
        raise InputConfigurationError(f"rules file does not exist: {path.resolve()}")
    data = load_yaml(path)
    rules = data.get("rules") if isinstance(data, dict) else None
    if not isinstance(rules, list):
        raise InputConfigurationError(f"rules file must contain a 'rules' list: {path.resolve()}")
    result: dict[str, dict[str, Any]] = {}
    for rule in rules:
        if not isinstance(rule, dict) or not rule.get("id"):
            raise InputConfigurationError(f"invalid rule entry in {path.resolve()}")
        result[str(rule["id"])] = rule
    return result


def load_spelling_lists(config: dict[str, Any], config_dir: Path) -> dict[str, Any]:
    value = config.get("inputs", {}).get("spelling_lists", "spelling_lists.yaml")
    path = Path(value)
    if not path.is_absolute():
        path = config_dir / path
    data = load_yaml(path)
    if not isinstance(data, dict):
        raise InputConfigurationError(
            f"spelling list file must be a YAML mapping: {path.resolve()}"
        )
    return data


def spelling_word_sets(spelling_lists: dict[str, Any]) -> tuple[set[str], set[str], set[str]]:
    def words(key: str) -> set[str]:
        entry = spelling_lists.get(key, {})
        values = entry.get("words", []) if isinstance(entry, dict) else []
        return {str(word).casefold() for word in values}

    silent = words("SILENT_LETTER")
    hard = words("HARD_SPELLING")
    proposed = words("PROPOSED_EXPANSIONS")
    return silent, hard, proposed


def load_passages(path: Path) -> list[dict[str, str]]:
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    elif suffix in {".yaml", ".yml"}:
        raw = load_yaml(path)
        rows = raw.get("passages", raw) if isinstance(raw, dict) else raw
    else:
        raise InputConfigurationError(f"passages file must be CSV or YAML: {path}")
    if not isinstance(rows, list) or not rows:
        raise InputConfigurationError(f"passages file contains no rows: {path}")
    required = {"passage_id", "sentence_id", "text", "block"}
    normalized: list[dict[str, str]] = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise InputConfigurationError(f"passage row {index} is not a mapping")
        current = {
            str(key).strip().casefold(): "" if value is None else str(value).strip()
            for key, value in row.items()
        }
        missing = required - current.keys()
        if missing:
            raise InputConfigurationError(
                f"passage row {index} is missing columns: {', '.join(sorted(missing))}"
            )
        passage_id = current["passage_id"].upper()
        if passage_id not in ALLOWED_PASSAGE_IDS:
            raise InputConfigurationError(
                f"passage row {index} has unsupported passage_id {passage_id!r}"
            )
        if not current["sentence_id"] or not current["text"] or not current["block"]:
            raise InputConfigurationError(
                f"passage row {index} has an empty sentence_id, text, or block"
            )
        current["passage_id"] = passage_id
        normalized.append(current)
    return normalized


def tokenize(text: str) -> list[str]:
    return [match.group(0) for match in TOKEN_RE.finditer(text)]


def normalize_word(word: str) -> str:
    return word.casefold().replace("’", "'")


@lru_cache(maxsize=1)
def regular_past_exceptions() -> frozenset[str]:
    """Read explicit lexical exceptions for the C2_ed spelling rule."""
    config = load_yaml(TOOL_DIR / "rules.yaml") or {}
    exceptions = config.get("lexical_exceptions", {}).get("C2_ed", [])
    if not isinstance(exceptions, list):
        raise InputConfigurationError("rules.yaml lexical_exceptions.C2_ed must be a list")
    return frozenset(normalize_word(str(word)) for word in exceptions)


def target_words_for_row(row: dict[str, str]) -> set[str]:
    """Parse the optional pipe-separated target_word list without changing case semantics."""
    return {
        normalize_word(word.strip())
        for word in row.get("target_word", "").split("|")
        if word.strip()
    }


def is_contraction(word: str) -> bool:
    normalized = normalize_word(word)
    return bool(CONTRACTION_RE.search(normalized)) or normalized in S_CONTRACTIONS


def has_boundary_pause(text: str, left_end: int, right_start: int) -> bool:
    """Treat punctuation between adjacent tokens as an intervening pause boundary."""
    return bool(BOUNDARY_PAUSE_RE.search(text[left_end:right_start]))


def abbreviations_in(text: str) -> list[str]:
    matches = list(ABBREVIATION_RE.finditer(text))
    matches.extend(INITIALISM_RE.finditer(text))
    matches.extend(ACRONYM_RE.finditer(text))
    return sorted({match.group(0) for match in matches}, key=str.casefold)


def token_spans(text: str) -> list[tuple[str, int, int]]:
    return [(match.group(0), match.start(), match.end()) for match in TOKEN_RE.finditer(text)]


@lru_cache(maxsize=1)
def load_cmudict_backend() -> Any:
    make_importable("m2")
    try:
        from asa_m2.g2p.cmudict_backend import CMUdictBackend

        return CMUdictBackend()
    except (ImportError, ModuleNotFoundError) as exc:
        raise InputConfigurationError(
            "CMUdict is unavailable. Install the M2 dependencies with "
            "'.venv-m2\\Scripts\\python.exe -m pip install -r modules/m2/requirements.txt'."
        ) from exc


def lookup_pronunciations(word: str, backend: Any | None = None) -> list[list[str]]:
    return (backend or load_cmudict_backend()).lookup(normalize_word(word))


@lru_cache(maxsize=1)
def load_phone_inventory() -> dict[str, dict[str, Any]]:
    path = module_root("m2") / "configs" / "phoneme_inventory.json"
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {str(phone["arpabet"]): phone for phone in data["phones"]}


def phone_base(symbol: str) -> str:
    return re.sub(r"[012]$", "", symbol.upper())


def frequency_zipf_values(path: Path) -> tuple[dict[str, float], str]:
    """Load Zipf directly, or derive it from SUBTLWF using the user-specified formula."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        if not reader.fieldnames:
            raise InputConfigurationError(f"frequency table has no header: {path}")
        field_map = {
            field.strip().casefold().replace("_", "").replace(" ", ""): field
            for field in reader.fieldnames
        }
        word_field = next(
            (field_map[key] for key in ("word", "item", "term", "lexeme") if key in field_map), None
        )
        zipf_field = field_map.get("zipf")
        subtlwf_field = field_map.get("subtlwf")
        if word_field is None:
            raise InputConfigurationError(f"frequency table needs a Word column: {path}")
        if zipf_field is None and subtlwf_field is None:
            raise InputConfigurationError(f"frequency table needs Zipf or SUBTLWF column: {path}")
        values: dict[str, float] = {}
        for row_number, row in enumerate(reader, 2):
            word = normalize_word(str(row.get(word_field, "")).strip())
            if not word:
                continue
            raw = row.get(zipf_field) if zipf_field else row.get(subtlwf_field)
            try:
                number = float(str(raw).replace(",", ""))
            except (TypeError, ValueError):
                continue
            if zipf_field:
                zipf = number
            elif number > 0:
                zipf = math.log10(number) + 3
            else:
                raise InputConfigurationError(
                    f"SUBTLWF must be positive at row {row_number}: {path}"
                )
            values[word] = zipf
    source = f"{path} (Zipf column)" if zipf_field else f"{path} (Zipf = log10(SUBTLWF) + 3)"
    return values, source


def markdown_escape(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_markdown(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
