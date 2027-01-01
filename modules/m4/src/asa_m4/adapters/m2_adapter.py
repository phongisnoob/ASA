"""M2 adapter: JSON file -> :class:`M2Record`.

The adapter validates structure only.  Quality / usability decisions live in
``validation.alignment_validator``.

Verification status of the shapes parsed here (see docs/data_contract.md section 1):

* ``canonical_phones`` items (``index, word_index, token, variant_id, base_phone, phone_id,
  stress, ipa_display, selection_method``) and the audio hash at
  ``provenance.inputs.audio.sha256`` follow the real M2 v1.0 structure as DESCRIBED BY THE M2
  OWNER; the real M2 files themselves were not accessible to the author of this adapter.  Use
  ``asa-m4 audit-m2`` to verify against the real files.
* ``tokens`` item key names, the ``quality_flags`` vocabulary and ``qc_summary`` content are NOT
  verified: those parsers stay tolerant and record ``parse_warnings`` instead of guessing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeGuard

from ..exceptions import M2SchemaError
from ..hashing import normalise_sha256
from ..inventory import split_stress
from ..schemas.m2_input import M2CanonicalPhone, M2Flag, M2Interval, M2Record

_WORD_TEXT_KEYS = ("word", "text", "label", "token")


def _num(value: Any, where: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise M2SchemaError(f"{where}: expected a number, got {value!r}")
    try:
        return float(value)
    except OverflowError as exc:
        raise M2SchemaError(f"{where}: number too large") from exc


def _int(value: Any, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise M2SchemaError(f"{where}: expected an integer, got {value!r}")
    return value


def _opt_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _parse_interval(pos: int, raw: Any) -> M2Interval:
    where = f"phone_alignments[{pos}]"
    if not isinstance(raw, dict):
        raise M2SchemaError(f"{where}: expected an object")
    for req in ("label_role", "start_time", "end_time"):
        if req not in raw:
            raise M2SchemaError(f"{where}: missing required field {req!r}")
    role = raw["label_role"]
    if not isinstance(role, str):
        raise M2SchemaError(f"{where}.label_role must be a string")
    if role == "phone":
        for req in ("phone_index", "canonical_target_phone"):
            if req not in raw:
                raise M2SchemaError(f"{where}: phone record missing field {req!r}")
    stress = _int(raw.get("canonical_target_stress"), f"{where}.canonical_target_stress")
    target = _opt_str(raw.get("canonical_target_phone"))
    if target is not None and stress is None:
        try:
            _, stress = split_stress(target)
        except ValueError:
            pass  # unsupported label is reported by the alignment validator
    return M2Interval(
        list_position=pos,
        label_role=role,
        start_time=_num(raw["start_time"], f"{where}.start_time"),
        end_time=_num(raw["end_time"], f"{where}.end_time"),
        phone_index=_int(raw.get("phone_index"), f"{where}.phone_index"),
        interval_index=_int(raw.get("interval_index"), f"{where}.interval_index"),
        word_index=_int(raw.get("word_index"), f"{where}.word_index"),
        aligned_label=_opt_str(raw.get("aligned_label")),
        aligned_base_phone=_opt_str(raw.get("aligned_base_phone")),
        aligned_phone_id=_int(raw.get("aligned_phone_id"), f"{where}.aligned_phone_id"),
        canonical_phone_index=_int(
            raw.get("canonical_phone_index"), f"{where}.canonical_phone_index"
        ),
        canonical_target_phone=target,
        canonical_target_stress=stress,
        source_tier=_opt_str(raw.get("source_tier")),
        realized_phone_status=_opt_str(raw.get("realized_phone_status")),
        # The VALUE of realized_phone is never read; we only note a contract violation.
        realized_phone_nonnull_ignored=raw.get("realized_phone") is not None,
    )


def _parse_flags(raw_flags: Any, warnings: list[str]) -> list[M2Flag]:
    flags: list[M2Flag] = []
    if raw_flags is None:
        return flags
    if not isinstance(raw_flags, list):
        raise M2SchemaError("quality_flags must be a list")
    for i, item in enumerate(raw_flags):
        if isinstance(item, str):
            flags.append(M2Flag(code=item, severity=None))
        elif isinstance(item, dict):
            code = item.get("code") or item.get("flag") or item.get("name") or item.get("type")
            if not code:
                warnings.append(f"quality_flags[{i}]_has_no_recognisable_code")
                code = "unknown_flag"
            sev = item.get("severity", item.get("level"))
            wi = item.get("word_index")
            flags.append(
                M2Flag(
                    code=str(code),
                    severity=None if sev is None else str(sev).lower(),
                    message=_opt_str(item.get("message")),
                    word_index=wi if isinstance(wi, int) and not isinstance(wi, bool) else None,
                )
            )
        else:
            warnings.append(f"quality_flags[{i}]_unparsed")
    return flags


_TOKEN_TEXT_KEYS = ("normalized_token", "token", "text", "word", "normalized", "label")


def _token_text(item: Any) -> str | None:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return next((item[k] for k in _TOKEN_TEXT_KEYS if isinstance(item.get(k), str)), None)
    return None


def _is_int(v: Any) -> TypeGuard[int]:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse_word_texts(data: dict[str, Any], warnings: list[str]) -> dict[int, str]:
    """Word text by ``word_index``.  Priority: tokens > word_alignments > canonical_phones.

    Transcript tokens win because aligner labels can be ``<unk>`` or a dictionary spelling.

    Sources that name the same word differently (case-insensitively) are reported, never
    silently merged.
    """
    from_wa: dict[int, str] = {}
    words = data.get("word_alignments")
    if isinstance(words, list):
        for pos, w in enumerate(words):
            if not isinstance(w, dict):
                continue
            idx = w.get("word_index", pos)
            text = next((w[k] for k in _WORD_TEXT_KEYS if isinstance(w.get(k), str)), None)
            if _is_int(idx) and text is not None:
                from_wa[idx] = text

    from_tok: dict[int, str] = {}
    tokens = data.get("tokens")
    if isinstance(tokens, list):
        for pos, t in enumerate(tokens):
            idx = t.get("index", t.get("word_index", pos)) if isinstance(t, dict) else pos
            text = _token_text(t)
            if _is_int(idx) and text is not None:
                from_tok[idx] = text

    from_cp: dict[int, str] = {}
    cps = data.get("canonical_phones")
    if isinstance(cps, list):
        for item in cps:
            if not isinstance(item, dict):
                continue
            wi, text = item.get("word_index"), item.get("token")
            if isinstance(wi, int) and not isinstance(wi, bool) and isinstance(text, str):
                from_cp.setdefault(wi, text)

    out = {**from_cp, **from_wa, **from_tok}
    for idx in sorted(out):
        seen = {src[idx].casefold() for src in (from_wa, from_tok, from_cp) if idx in src}
        if len(seen) > 1:
            warnings.append(f"word_text_sources_disagree:word_index={idx}")
    if not out:
        warnings.append("word_text_unresolved_from_word_alignments_or_tokens")
    return out


def _req_int(item: dict[str, Any], key: str, where: str) -> int:
    v = item.get(key)
    if not isinstance(v, int) or isinstance(v, bool):
        raise M2SchemaError(f"{where}: {key!r} must be an integer, got {v!r}")
    return v


def _opt_str_strict(item: dict[str, Any], key: str, where: str) -> str | None:
    v = item.get(key)
    if v is not None and not isinstance(v, str):
        raise M2SchemaError(f"{where}: {key!r} must be a string or null, got {v!r}")
    return v


def _parse_canonical_real(raw: list[Any]) -> list[M2CanonicalPhone]:
    """Strict parser for the real M2 v1.0 ``canonical_phones`` items (``base_phone`` present)."""
    parsed: list[M2CanonicalPhone] = []
    seen: set[int] = set()
    for pos, item in enumerate(raw):
        where = f"canonical_phones[{pos}]"
        if not isinstance(item, dict) or "base_phone" not in item:
            raise M2SchemaError(
                f"{where}: canonical_phones mixes M2 v1.0 items (with 'base_phone') and other "
                "shapes; refusing to guess which phones are targets."
            )
        base_raw = item["base_phone"]
        if not isinstance(base_raw, str) or not base_raw.strip():
            raise M2SchemaError(f"{where}: 'base_phone' must be a non-empty string")
        try:
            base, digit = split_stress(base_raw)
        except ValueError as exc:
            raise M2SchemaError(f"{where}: invalid base_phone {base_raw!r}") from exc
        index = _req_int(item, "index", where)
        if index < 0:
            raise M2SchemaError(f"{where}: 'index' must be >= 0")
        if index in seen:
            raise M2SchemaError(f"{where}: duplicate canonical phone index {index}")
        seen.add(index)
        stress = item.get("stress")
        if stress is not None and (not _is_int(stress) or stress not in (0, 1, 2)):
            raise M2SchemaError(f"{where}: 'stress' must be null, 0, 1 or 2, got {stress!r}")
        if stress is None:
            stress = digit  # base_phone carrying a stress digit is tolerated, never contradicted
        elif digit is not None and digit != stress:
            raise M2SchemaError(f"{where}: base_phone {base_raw!r} contradicts stress={stress}")
        word_index = item.get("word_index")
        if word_index is not None and not _is_int(word_index):
            raise M2SchemaError(f"{where}: 'word_index' must be an integer, got {word_index!r}")
        parsed.append(
            M2CanonicalPhone(
                index=index,
                phone=base,
                stress=stress,
                word_index=word_index,
                phone_id=_req_int(item, "phone_id", where),
                token=_opt_str_strict(item, "token", where),
                variant_id=_opt_str_strict(item, "variant_id", where),
                ipa_display=_opt_str_strict(item, "ipa_display", where),
                selection_method=_opt_str_strict(item, "selection_method", where),
            )
        )
    return parsed


def _parse_canonical_legacy(raw: list[Any], warnings: list[str]) -> list[M2CanonicalPhone] | None:
    """Tolerant parser for older / looser shapes; unrecognised shapes are reported, not guessed."""
    parsed: list[M2CanonicalPhone] = []
    for pos, item in enumerate(raw):
        try:
            if isinstance(item, str):
                base, stress = split_stress(item)
                parsed.append(M2CanonicalPhone(pos, base, stress))
            elif isinstance(item, dict):
                phone = next(
                    (
                        item[k]
                        for k in ("canonical_target_phone", "phone", "target_phone", "label")
                        if isinstance(item.get(k), str)
                    ),
                    None,
                )
                if phone is None:
                    raise ValueError("no phone label")
                idx = next(
                    (
                        item[k]
                        for k in ("canonical_phone_index", "index", "phone_index")
                        if _is_int(item.get(k))
                    ),
                    pos,
                )
                base, stress_from_label = split_stress(phone)
                stress = item.get("stress", item.get("canonical_target_stress", stress_from_label))
                wi = item.get("word_index")
                parsed.append(
                    M2CanonicalPhone(
                        idx,
                        base,
                        stress if isinstance(stress, int) else None,
                        wi if isinstance(wi, int) else None,
                    )
                )
            else:
                raise ValueError("unsupported item type")
        except ValueError:
            warnings.append("canonical_phones_unparsed")
            return None
    return parsed


def _parse_canonical_phones(
    data: dict[str, Any], warnings: list[str]
) -> list[M2CanonicalPhone] | None:
    raw = data.get("canonical_phones")
    if not isinstance(raw, list):
        return None
    if any(isinstance(it, dict) and "base_phone" in it for it in raw):
        return _parse_canonical_real(raw)  # real M2 v1.0: strict, never silently dropped
    return _parse_canonical_legacy(raw, warnings)


_FLAT_HASH_KEYS = ("audio_sha256", "audio_hash_sha256", "audio_hash")


def _find_audio_hash(data: dict[str, Any]) -> str | None:
    """Audio SHA-256 of the recording M2 aligned.

    Locations: ``provenance.inputs.audio.sha256`` (real M2 v1.0), then flat keys in
    ``provenance`` and ``alignment_metadata``.  Every hash found is validated (64 hex chars);
    if several locations disagree the record is rejected rather than picking one.
    """
    found: list[tuple[str, str]] = []
    prov = data.get("provenance")
    if isinstance(prov, dict):
        inputs = prov.get("inputs")
        audio = inputs.get("audio") if isinstance(inputs, dict) else None
        if isinstance(audio, dict) and audio.get("sha256") is not None:
            found.append(("provenance.inputs.audio.sha256", audio["sha256"]))
    for section in ("provenance", "alignment_metadata"):
        block = data.get(section)
        if isinstance(block, dict):
            found += [
                (f"{section}.{k}", block[k]) for k in _FLAT_HASH_KEYS if block.get(k) is not None
            ]
    values: dict[str, str] = {}
    for where, raw in found:
        try:
            values[where] = normalise_sha256(raw)
        except ValueError as exc:
            raise M2SchemaError(f"{where}: {exc}") from exc
    if len(set(values.values())) > 1:
        raise M2SchemaError(f"conflicting audio hashes inside the M2 record: {values}")
    return next(iter(values.values()), None)


def parse_m2(
    data: Any, *, source_name: str = "<memory>", source_sha256: str | None = None
) -> M2Record:
    if not isinstance(data, dict):
        raise M2SchemaError("M2 JSON root must be an object")
    for req in ("schema_version", "sample_id", "phone_alignments", "alignment_metadata"):
        if req not in data:
            raise M2SchemaError(f"M2 JSON missing required field {req!r}")
    if not isinstance(data["sample_id"], str) or not data["sample_id"]:
        raise M2SchemaError("M2 sample_id must be a non-empty string")
    meta = data["alignment_metadata"]
    if not isinstance(meta, dict) or not isinstance(meta.get("status"), str):
        raise M2SchemaError("M2 alignment_metadata.status must be a string")
    if not isinstance(data["phone_alignments"], list):
        raise M2SchemaError("M2 phone_alignments must be a list")

    warnings: list[str] = []
    intervals = [_parse_interval(i, r) for i, r in enumerate(data["phone_alignments"])]
    return M2Record(
        schema_version=str(data["schema_version"]),
        sample_id=data["sample_id"],
        speaker_id=_opt_str(data.get("speaker_id")),
        reference_text=_opt_str(data.get("reference_text")),
        alignment_status=meta["status"],
        qc_summary=meta.get("qc_summary"),
        flags=_parse_flags(data.get("quality_flags"), warnings),
        word_texts=_parse_word_texts(data, warnings),
        intervals=intervals,
        canonical_phones=_parse_canonical_phones(data, warnings),
        audio_sha256=_find_audio_hash(data),
        source_name=source_name,
        source_sha256=source_sha256,
        parse_warnings=warnings,
    )


def load_m2(path: str | Path) -> M2Record:
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise M2SchemaError(f"Cannot read M2 JSON {p}: {exc}") from exc
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
        json.dumps(data, ensure_ascii=False).encode("utf-8")  # no text M4 could not write out
    except (ValueError, RecursionError) as exc:
        raise M2SchemaError(f"M2 file {p} is not valid JSON: {exc}") from exc
    return parse_m2(data, source_name=p.name, source_sha256=hashlib.sha256(raw).hexdigest())


def _reject_constant(name: str) -> float:
    raise ValueError(f"non-finite JSON constant {name}")


__all__ = ["load_m2", "parse_m2"]
