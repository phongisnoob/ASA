"""Dataset adapters: each turns one corpus into unified manifest rows plus logged exclusions.

Adapters never assign split roles (see ``splits.py``) and never drop an utterance without an exclusion record.
"""

from __future__ import annotations

import csv
import io
import json
import re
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
