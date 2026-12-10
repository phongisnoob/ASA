"""Dataset adapters: each turns one corpus into unified manifest rows plus logged exclusions.

Adapters never assign split roles (see ``splits.py``) and never drop an utterance without an exclusion record.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from ..artifacts import sha256_file
from ..audio import preprocess_waveform
from ..textgrid import parse_textgrid
from .manifest import make_row
from .phoneme_maps import (
    MAP_VERSION,
    classify_buckeye_label,
    map_epadb,
    map_speechocean,
    map_timit,
    parse_speechocean_expert_phones,
    tokenize_gmu_word,
)

GMU_ELICITATION_PARAGRAPH = (
    "Please call Stella. Ask her to bring these things with her from the store: Six spoons of fresh snow peas, "
    "five thick slabs of blue cheese, and maybe a snack for her brother Bob. We also need a small plastic snake "
    "and a big toy frog for the kids. She can scoop these things into three red bags, and we will go meet her "
    "Wednesday at the train station."
)
CHILD_MAX_AGE = 17


@dataclass
class AdapterResult:
    rows: list[dict[str, str]] = field(default_factory=list)
    exclusions: list[dict[str, str]] = field(default_factory=list)

    def exclude(self, dataset: str, utterance_id: str, reason: str) -> None:
        self.exclusions.append({"dataset": dataset, "utterance_id": utterance_id, "reason": reason})


def write_canonical_wav(samples: np.ndarray, sample_rate: int, target: Path) -> tuple[str, float]:
    """Downmix/resample to 16 kHz with the M2-equivalent routine and write PCM_16; returns (sha256, seconds)."""
    prepared = preprocess_waveform(samples, sample_rate, 16000, normalize=False, output_dtype="float64", clip=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target), prepared, 16000, subtype="PCM_16", format="WAV")
    return sha256_file(target), sf.info(str(target)).duration


def _existing_wav(path: Path) -> tuple[str, float]:
    return sha256_file(path), sf.info(str(path)).duration


# Silence markers of the EpaDB words tier, which the Hugging Face text keeps as words; "_" also joins two
# words into one interval ("hot_tea"), so it becomes a space in the reference text.
EPADB_SILENCE_WORDS = frozenset({"sil", "sp"})


def _norm_text(text: str) -> str:
    return " ".join(re.sub(r"[^a-z' ]", " ", text.lower()).split())


def _audit(result) -> dict[str, dict[str, int]]:
    return {"quarantined": dict(result.quarantined), "dropped": dict(result.dropped)}


# ---------------------------------------------------------------- TIMIT (LDC93S1)
def adapt_timit(root: Path, audio_out: Path) -> AdapterResult:
    """Read an LDC TIMIT tree (<root>/{TRAIN,TEST}/DRn/<SPK>/<UTT>.{WAV,PHN,TXT}); SA dialect sentences are excluded."""
    out = AdapterResult()
    for phn in sorted(root.glob("*/DR*/*/*.PHN"), key=lambda p: str(p).lower()):
        split, region, speaker, utt = phn.parts[-4], phn.parts[-3], phn.parts[-2], phn.stem
        uid = f"timit_{speaker}_{utt}".lower()
        if utt.upper().startswith("SA"):
            out.exclude("timit", uid, "timit_sa_dialect_sentence")
            continue
        labels = [line.split()[2] for line in phn.read_text(encoding="ascii").splitlines() if line.strip()]
        mapped = map_timit(labels)
        if not mapped.ok:
            out.exclude("timit", uid, f"quarantined:{dict(mapped.quarantined)}")
            continue
        wav = phn.with_suffix(".WAV") if phn.with_suffix(".WAV").exists() else phn.with_suffix(".wav")
        samples, rate = sf.read(str(wav), dtype="float64")
        sha, seconds = write_canonical_wav(samples, rate, audio_out / f"{uid}.wav")
        text = " ".join(phn.with_suffix(".TXT").read_text(encoding="ascii").split()[2:])
        out.rows.append(make_row(
            utterance_id=uid, dataset="timit", speaker_id=speaker.upper(), l1="English",
            audio_path=str((audio_out / f"{uid}.wav").resolve()), duration_sec=seconds, text=text,
            canonical_phones=[], actual_phones=mapped.phones, actual_phones_verified=True, phone_scores_json="null",
            audio_sha256=sha, source=f"LDC93S1:{split}/{region}/{speaker}/{utt}",
            meta_json={"source_split": split.lower(), "dialect_region": region, "map_version": MAP_VERSION, **_audit(mapped)},
        ))
    return out


# ---------------------------------------------------------------- EpaDB
def _epadb_index(original: Path, out: AdapterResult) -> dict[tuple[str, str, str], list[Path]]:
    """Index annotator-1 TextGrids; a file filed under another speaker's folder is excluded, not guessed."""
    index: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    for grid in sorted(original.glob("*/*/annotations_1/*.TextGrid")):
        split, speaker = grid.parts[-4], grid.parts[-3]
        if grid.stem.rsplit("_", 1)[0] != speaker:
            out.exclude("epadb", f"epadb_{grid.stem}", f"misplaced_textgrid:{split}/{speaker}")
            continue
        tiers = parse_textgrid(grid.read_text(encoding="utf-8"))
        words = tiers.get("words") or tiers.get("transcription") or []
        index[(split, speaker, _norm_text(" ".join(i.text for i in words)))].append(grid)
    return index


def adapt_epadb(original: Path, parquet_files: dict[str, Path], audio_out: Path) -> AdapterResult:
    """Pair the Hugging Face EpaDB audio with the original annotator-1 TextGrids (which keep ``*`` and ``err``).

    Rows are paired by (official split, speaker, normalised words-tier text), which is how the Hugging Face
    version derived its ``text``; the pairing must be unique and the audio duration must equal the TextGrid
    duration within 20 ms.
    """
    import pyarrow.parquet as pq

    out = AdapterResult()
    index = _epadb_index(original, out)
    used: set[Path] = set()
    for split, parquet in parquet_files.items():
        table = pq.read_table(str(parquet), columns=["audio", "text", "speaker_code"]).to_pylist()
        for n, record in enumerate(table):
            speaker, text = record["speaker_code"], _norm_text(record["text"])
            candidates = index.get((split, speaker, text), [])
            uid = f"epadb_{speaker}_{candidates[0].stem.split('_')[-1] if len(candidates) == 1 else f'hf{split}{n}'}"
            if len(candidates) != 1:
                out.exclude("epadb", uid, f"original_pairing_count={len(candidates)}")
                continue
            grid = candidates[0]
            tiers = parse_textgrid(grid.read_text(encoding="utf-8"))
            samples, rate = sf.read(io.BytesIO(record["audio"]["bytes"]), dtype="float64")
            grid_seconds = max(i.end for i in tiers["annotation"])
            if abs(len(samples) / rate - grid_seconds) > 0.02:
                out.exclude("epadb", uid, f"duration_mismatch:audio={len(samples) / rate:.3f} textgrid={grid_seconds:.3f}")
                continue
            used.add(grid)
            mapped = map_epadb([i.text for i in tiers["annotation"]])
            if not mapped.ok:
                out.exclude("epadb", uid, f"quarantined:{dict(sorted(mapped.quarantined.items()))}")
                continue
            sha, seconds = write_canonical_wav(samples, rate, audio_out / f"{uid}.wav")
            out.rows.append(make_row(
                utterance_id=uid, dataset="epadb", speaker_id=speaker, l1="Spanish",
                audio_path=str((audio_out / f"{uid}.wav").resolve()), duration_sec=seconds,
                text=" ".join(w for w in record["text"].replace("_", " ").split() if w not in EPADB_SILENCE_WORDS),
                canonical_phones=[],
                actual_phones=mapped.phones,
                actual_phones_verified=True, phone_scores_json="null", audio_sha256=sha,
                source=f"EpaDB:{split}/{speaker}/annotations_1/{grid.name}",
                meta_json={"source_split": split, "textgrid_sha256": sha256_file(grid), "map_version": MAP_VERSION, **_audit(mapped)},
            ))
    for grids in index.values():
        for grid in grids:
            if grid not in used:
                out.exclude("epadb", f"epadb_{grid.stem}", "original_textgrid_without_paired_audio")
    return out


# ---------------------------------------------------------------- speechocean762
def adapt_speechocean(root: Path) -> AdapterResult:
    """speechocean762 has no perceived-phone transcription: rows carry expert phone scores for M4.

    ``actual_phones_verified`` is true only when all five experts scored every canonical phone 2 and marked no
    inserted phone; the actual phones are then the canonical ones.
    """
    out = AdapterResult()
    scores = json.loads((root / "resource/scores.json").read_text(encoding="utf-8"))
    detail = json.loads((root / "resource/scores-detail.json").read_text(encoding="utf-8"))
    for split in ("train", "test"):
        utt2spk = dict(line.split() for line in (root / split / "utt2spk").read_text().splitlines() if line.strip())
        ages = dict(line.split() for line in (root / split / "spk2age").read_text().splitlines() if line.strip())
        genders = dict(line.split() for line in (root / split / "spk2gender").read_text().splitlines() if line.strip())
        for utt, speaker in sorted(utt2spk.items()):
            uid = f"so762_{utt}"
            summary, experts = scores[utt], detail[utt]
            canonical_raw = [p for w in summary["words"] for p in w["phones"]]
            mapped = map_speechocean(canonical_raw)
            if not mapped.ok:
                out.exclude("speechocean762", uid, f"quarantined:{dict(mapped.quarantined)}")
                continue
            phone_rows, all_correct, consistent = [], True, True
            for w_index, (word, word_detail) in enumerate(zip(summary["words"], experts["words"], strict=True)):
                parsed = [parse_speechocean_expert_phones(text) for text in word_detail["phones"]]
                scored = [[s for _, s in expert if s is not None] for expert in parsed]
                insertions = [[p for p, s in expert if s is None] for expert in parsed]
                if any(len(s) != len(word["phones"]) for s in scored):
                    consistent = False
                for k, phone in enumerate(word["phones"]):
                    phone_rows.append({
                        "phone": re.sub(r"[0-2]$", "", phone), "word_index": w_index,
                        "mean_score": word["phones-accuracy"][k],
                        "expert_scores": [s[k] if k < len(s) else None for s in scored],
                    })
                if any(insertions):
                    all_correct = False
                if any(score != 2 for s in scored for score in s):
                    all_correct = False
            if not consistent:
                out.exclude("speechocean762", uid, "expert_phone_count_mismatch")
                continue
            wav = root / "WAVE" / f"SPEAKER{int(speaker):04d}" / f"{utt}.WAV"
            sha, seconds = _existing_wav(wav)
            age = int(ages[speaker])
            out.rows.append(make_row(
                utterance_id=uid, dataset="speechocean762", speaker_id=speaker, l1="Mandarin",
                audio_path=str(wav.resolve()), duration_sec=seconds, text=summary["text"],
                canonical_phones=mapped.phones, actual_phones=mapped.phones if all_correct else [],
                actual_phones_verified=all_correct, phone_scores_json=phone_rows, audio_sha256=sha,
                source=f"speechocean762:{split}/{utt}",
                meta_json={"source_split": split, "age": age, "gender": genders[speaker],
                           "age_group": "child" if age <= CHILD_MAX_AGE else "adult", "map_version": MAP_VERSION},
            ))
    return out


# ---------------------------------------------------------------- GMU Speech Accent Archive
def adapt_gmu(root: Path, audio_out: Path) -> AdapterResult:
    """One row per speaker paragraph. Symbols outside CMU-39 stay in the reference as ``<oov:SYMBOL>`` so that
    scoring counts them as errors; the row is therefore never marked verified for M3 training."""
    out = AdapterResult()
    for sample in json.loads((root / "samples.json").read_text(encoding="utf-8")):
        uid = f"gmu_{sample['speaker_id']}"
        if sample["status"] != "ok":
            out.exclude("gmu", uid, sample["status"])
            continue
        audio = root / sample["audio_file"]
        if sha256_file(audio) != sample["audio_sha256"]:
            raise ValueError(f"{uid}: downloaded audio changed since fetch")
        phones: list[str] = []
        quarantined: Counter[str] = Counter()
        dropped: Counter[str] = Counter()
        for word in sample["ipa"].split():
            segments, mapped = tokenize_gmu_word(word)
            quarantined += mapped.quarantined
            dropped += mapped.dropped
            phones.extend(phone or f"<oov:{segment}>" for segment, phone in segments)
        samples, rate = sf.read(str(audio), dtype="float64")
        sha, seconds = write_canonical_wav(samples, rate, audio_out / f"{uid}.wav")
        out.rows.append(make_row(
            utterance_id=uid, dataset="gmu", speaker_id=sample["speaker_id"], l1="Vietnamese",
            audio_path=str((audio_out / f"{uid}.wav").resolve()), duration_sec=seconds, text=GMU_ELICITATION_PARAGRAPH,
            canonical_phones=[], actual_phones=phones, actual_phones_verified=False, phone_scores_json="null",
            audio_sha256=sha, source=sample["source_url"],
            meta_json={"ipa": sample["ipa"], "biography": sample["biography"], "license": sample["license"],
                       "map_version": MAP_VERSION, "quarantined": dict(quarantined), "dropped": dict(dropped)},
        ))
    return out


# ---------------------------------------------------------------- L2-ARCTIC (already-verified M3 manifests)
def adapt_l2arctic(canonical_manifest: Path, m2_input_manifest: Path) -> AdapterResult:
    """Convert an existing verified ``canonical_audio_manifest.csv`` (asa_m3 pipeline) to unified rows."""
    out = AdapterResult()
    with m2_input_manifest.open(encoding="utf-8-sig", newline="") as stream:
        texts = {r["sample_id"]: r["reference_text"] for r in csv.DictReader(stream)}
    with canonical_manifest.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["verified_actual_phones"] != "true":
                out.exclude("l2arctic", r["sample_id"], "not_verified")
                continue
            audio = Path(r["audio_path"])
            sha, seconds = _existing_wav(audio)
            if sha != r["audio_sha256"]:
                raise ValueError(f"{r['sample_id']}: canonical audio changed")
            out.rows.append(make_row(
                utterance_id=r["sample_id"], dataset="l2arctic", speaker_id=r["speaker_id"], l1=r["l1"],
                audio_path=str(audio.resolve()), duration_sec=seconds, text=texts[r["sample_id"]],
                canonical_phones=[], actual_phones=json.loads(r["phone_labels"]), actual_phones_verified=True,
                phone_scores_json="null", audio_sha256=sha, source=f"L2-ARCTIC:{r['source_annotation_member']}",
                meta_json={"annotation_sha256": r["annotation_sha256"], "label_provenance": r["label_provenance"]},
            ))
    return out


# ---------------------------------------------------------------- Buckeye (native American English)
BUCKEYE_MIN_SECONDS = 2.5
BUCKEYE_MAX_SECONDS = 10.0
BUCKEYE_MAX_INNER_PAUSE = 1.0  # longer pauses always end an utterance
BUCKEYE_MIN_PHONES = 4
BUCKEYE_EDGE_PAD = 0.05  # seconds of the bounding pause kept on each side
BUCKEYE_CAP_SALT = "asa-buckeye-cap-v1"


@dataclass
class BuckeyeSegment:
    start: float
    end: float
    phones: list[str]
    dropped: Counter[str]


def read_xlabel(text: str) -> list[tuple[float, float, str]]:
    """Parse a Buckeye .phones/.words file (xlabel: header, ``#``, then ``end color label[; ...]``)."""
    lines = text.splitlines()
    body = lines[lines.index("#") + 1 :]
    out, previous = [], 0.0
    for line in body:
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        end = float(parts[0])
        out.append((previous, end, parts[2].split(";")[0].strip()))
        previous = end
    return out


def segment_buckeye(
    intervals: list[tuple[float, float, str]], tq_policy: str = "quarantine"
) -> tuple[list[BuckeyeSegment], list[tuple[float, str]]]:
    """Cut one session into utterances made of whole pause-bounded phone runs.

    A run is a maximal stretch between pauses (SIL/VOCNOISE). A run holding a reject (interviewer,
    laughter, noise, unmapped symbol) or not bounded by pauses on both sides is unusable. Neighbouring
    usable runs separated by a pause of at most BUCKEYE_MAX_INNER_PAUSE are joined while the utterance
    stays within BUCKEYE_MAX_SECONDS; utterances shorter than BUCKEYE_MIN_SECONDS or with fewer than
    BUCKEYE_MIN_PHONES phones are rejected. Returns the utterances and (start time, reason) rejections.
    """
    items: list[list] = []  # ["run", start, end, phones, rejects] | ["pause", start, end, labels] | ["break"]
    for start, end, label in intervals:
        kind, value = classify_buckeye_label(label, tq_policy)
        if kind == "break":
            items.append(["break"])
        elif kind == "boundary":
            if items and items[-1][0] == "pause":
                items[-1][2] = end
                items[-1][3].append(value)
            else:
                items.append(["pause", start, end, [value]])
        else:
            if not items or items[-1][0] != "run":
                items.append(["run", start, end, [], []])
            items[-1][2] = end
            items[-1][3 if kind == "phone" else 4].append(value)

    segments: list[BuckeyeSegment] = []
    rejected: list[tuple[float, str]] = []
    current: list[int] = []  # indices of the usable runs in the utterance being built

    def flush() -> None:
        if not current:
            return
        first, last = items[current[0]], items[current[-1]]
        phones = [p for i in current for p in items[i][3]]
        if last[2] - first[1] < BUCKEYE_MIN_SECONDS:
            rejected.append((first[1], "too_short"))
        elif len(phones) < BUCKEYE_MIN_PHONES:
            rejected.append((first[1], "too_few_phones"))
        else:
            dropped: Counter[str] = Counter()
            for i in range(current[0] + 1, current[-1]):
                if items[i][0] == "pause":
                    dropped.update(f"inner pause {label}" for label in items[i][3])
            before, after = items[current[0] - 1], items[current[-1] + 1]
            start = first[1] - min(BUCKEYE_EDGE_PAD, before[2] - before[1])
            end = last[2] + min(BUCKEYE_EDGE_PAD, after[2] - after[1])
            segments.append(BuckeyeSegment(start, end, phones, dropped))
        current.clear()

    for k, item in enumerate(items):
        if item[0] != "run":
            if item[0] == "break" or item[2] - item[1] > BUCKEYE_MAX_INNER_PAUSE:
                flush()
            continue
        bounded = 0 < k < len(items) - 1 and items[k - 1][0] == items[k + 1][0] == "pause"
        if item[4]:
            flush()
            rejected.append((item[1], f"quarantined:{dict(Counter(item[4]))}"))
            continue
        if not bounded:
            flush()
            rejected.append((item[1], "not_pause_bounded"))
            continue
        if item[2] - item[1] > BUCKEYE_MAX_SECONDS:
            flush()
            rejected.append((item[1], "too_long"))
            continue
        if current and item[2] - items[current[0]][1] > BUCKEYE_MAX_SECONDS:
            flush()
        current.append(k)
    flush()
    return segments, rejected


BUCKEYE_WORD_PAUSES = frozenset({"<SIL>", "<VOCNOISE>"})


def buckeye_word_rejects(words: list[tuple[float, float, str]], seg: BuckeyeSegment) -> list[str]:
    """Special words-tier labels (excluded speech, cut-off words, hesitations, laughter, ...) inside ``seg``.

    The phones tier can carry phones under them (an <EXCLUDE-...> stretch still has phones), so an
    utterance overlapping one is not used. Only the padding at its edges may touch them.
    """
    inner_start, inner_end = seg.start + BUCKEYE_EDGE_PAD + 0.01, seg.end - BUCKEYE_EDGE_PAD - 0.01
    return [
        word.split(">")[0].lstrip("<{").split("-")[0].split("=")[0]
        for start, end, word in words
        if end > inner_start and start < inner_end and word[:1] in "<{" and word not in BUCKEYE_WORD_PAUSES
    ]


def _buckeye_speakers(root: Path):
    """Yield (speaker, [(session, wav bytes, phones text, words text)]) straight from the zips."""
    for speaker_zip in sorted(root.glob("s[0-9][0-9].zip")):
        sessions = []
        with zipfile.ZipFile(speaker_zip) as outer:
            for inner_name in sorted(n for n in outer.namelist() if n.endswith(".zip")):
                session = Path(inner_name).stem
                with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
                    # Most session zips hold the files at the top; a few nest them in a folder.
                    by_name = {Path(n).name: n for n in inner.namelist() if not n.endswith("/")}
                    files = [inner.read(by_name[f"{session}.{ext}"]) for ext in ("wav", "phones", "words")]
                sessions.append((session, files[0], files[1].decode("latin-1"), files[2].decode("latin-1")))
        yield speaker_zip.stem, sessions


def adapt_buckeye(root: Path, audio_out: Path, *, tq_policy: str = "quarantine", max_per_speaker: int = 125) -> AdapterResult:
    """Native-English anchor rows from the Buckeye speaker zips under ``root``, which is only read.

    Each speaker keeps at most ``max_per_speaker`` utterances in a fixed hash order; the rest are
    logged as ``over_speaker_cap``. Buckeye phone labels are hand-corrected, so rows are verified.
    """
    out = AdapterResult()
    for speaker, sessions in _buckeye_speakers(root):
        candidates = []
        for session, _wav, phones_text, words_text in sessions:
            segments, rejected = segment_buckeye(read_xlabel(phones_text), tq_policy)
            for start, reason in rejected:
                out.exclude("buckeye", f"buckeye_{session}_{round(start * 1000):07d}", reason)
            words = read_xlabel(words_text)
            for seg in segments:
                uid = f"buckeye_{session}_{round(seg.start * 1000):07d}"
                if rejects := buckeye_word_rejects(words, seg):
                    out.exclude("buckeye", uid, f"quarantined:{dict(Counter(f'words:{r}' for r in rejects))}")
                    continue
                text = " ".join(w for s, e, w in words if e > seg.start and s < seg.end and w[:1] not in "<{")
                if not text:
                    out.exclude("buckeye", uid, "no_words_tier_text")
                    continue
                candidates.append((uid, session, seg, text))
        candidates.sort(key=lambda c: hashlib.sha256(f"{BUCKEYE_CAP_SALT}:{c[0]}".encode()).hexdigest())
        for uid, *_ in candidates[max_per_speaker:]:
            out.exclude("buckeye", uid, "over_speaker_cap")
        audio = {session: sf.read(io.BytesIO(wav), dtype="float64") for session, wav, _, _ in sessions}
        for uid, session, seg, text in sorted(candidates[:max_per_speaker], key=lambda c: c[0]):
            samples, rate = audio[session]
            if seg.end * rate > len(samples):
                # A few sessions' labels run past the end of a truncated recording.
                out.exclude("buckeye", uid, "segment_past_audio_end")
                continue
            piece = samples[round(seg.start * rate) : round(seg.end * rate)]
            sha, seconds = write_canonical_wav(piece, rate, audio_out / f"{uid}.wav")
            out.rows.append(make_row(
                utterance_id=uid, dataset="buckeye", speaker_id=speaker, l1="English",
                audio_path=str((audio_out / f"{uid}.wav").resolve()), duration_sec=seconds, text=text,
                canonical_phones=[], actual_phones=seg.phones, actual_phones_verified=True,
                phone_scores_json="null", audio_sha256=sha,
                source=f"Buckeye:{session}:{seg.start:.3f}-{seg.end:.3f}",
                meta_json={"session": session, "start": seg.start, "end": seg.end, "map_version": MAP_VERSION,
                           "tq_policy": tq_policy, "dropped": dict(seg.dropped)},
            ))
    return out
