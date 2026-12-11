"""v3 Phase 1: the full Vietnamese L2-ARCTIC Benchmark A (eval_600_full) with insertion gold.

The 7c19bf8 benchmark (eval_466_clean) kept only the 466 of 600 annotated utterances whose labels
were all certain, and its gold dropped insertions. This script rebuilds all 600 for evaluation only
(M3 training still rejects uncertain labels):

  prepare  Read HQTV/PNV/THV/TLV archives (SHA-256 checked), write M2-identical 16 kHz canonical
           WAVs (asserting the 466 reproduce their recorded hashes), the TextGrids and the M2
           input manifest.
  gold     After M2 alignment, build gold_with_insertions.csv anchored on M2 phone indices.

Gold rules (evaluation only, logged per row in `tag`):
* The TextGrid canonical phone sequence (CPL) is aligned to M2's canonical phones by minimum edit
  distance. A matched phone takes the annotated outcome: unchanged label = correct, `CPL,sil,d` =
  deletion, `CPL,PPL,s` = substitution by PPL. If M2's dictionary variant differs from CPL, the
  annotated realised phone is compared with M2's target instead (correct if equal).
* `*` (accent deviation) is stripped to the base phone. `X,X*,s` is kept as an error
  (tag distortion, realised phone X). `err` is kept as an error (tag err, realised phone ERR).
  Neither is eligible for exact-phone diagnosis accuracy (da_eligible = 0).
* `sil,PPL,a` becomes an insertion in the gap after the last preceding CPL phone that is matched
  to M2 (insertion_after_phone_index = that M2 phone_index, -1 at utterance start), with its
  TextGrid times.
* CPL phones with no M2 counterpart, and M2 phones with no CPL counterpart, cannot be scored; they
  are counted in the summary, never guessed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO / "modules/m3/src"),
    str(REPO / "modules/m2/src"),
    str(REPO / "modules/m4/src"),
]
from asa_m3.audio import preprocess_waveform  # noqa: E402
from asa_m3.textgrid import parse_textgrid  # noqa: E402

SPEAKERS = ("HQTV", "PNV", "THV", "TLV")
ARCHIVE_SHA = {
    "HQTV": "0ee16e0f024f4cf321bde2f526646b030704367c4dbb11514ac57f74a899984a",
    "PNV": "71733b2e888c5a68227506d2eb6e078b057bd56e59d40a965bc9e1d9283ea28c",
    "THV": "0446325ef61938834a9f8eb0086f19051317408ef469bd9ce0a44e7f8b7a6a38",
}
SILENCE = {"", "sil", "sp", "spn"}
GOLD_FIELDS = (
    "sample_id",
    "speaker_id",
    "label",
    "phone_index",
    "target_phone",
    "realized_phone",
    "insertion_after_phone_index",
    "l1",
    "split",
    "tag",
    "da_eligible",
    "start_time",
    "end_time",
)


def base(phone: str) -> str:
    return phone.strip().replace("*", "").upper().rstrip("012")


def events(text: str) -> list[dict]:
    """TextGrid phone tier -> ordered canonical ('cpl') and insertion events."""
    out = []
    for iv in parse_textgrid(text)["phones"]:
        fields = [f.strip() for f in iv.text.split(",") if f.strip()]
        if not fields or (len(fields) == 1 and fields[0].lower() in SILENCE):
            continue
        times = {"start_time": iv.start, "end_time": iv.end, "raw": iv.text.strip()}
        if len(fields) == 1:
            out.append(
                {
                    "kind": "cpl",
                    "cpl": base(fields[0]),
                    "outcome": "correct",
                    "ppl": base(fields[0]),
                    "tag": "",
                    **times,
                }
            )
            continue
        if len(fields) != 3:
            raise ValueError(f"Malformed L2-ARCTIC tag {iv.text!r}")
        cpl, ppl, kind = fields[0], fields[1], fields[2].lower()
        tag = "err" if ppl.lower() == "err" else ("accent_star" if "*" in ppl else "")
        if kind == "a":
            assert cpl.lower() == "sil", iv.text
            out.append(
                {"kind": "ins", "ppl": "ERR" if tag == "err" else base(ppl), "tag": tag, **times}
            )
        elif kind == "d":
            out.append(
                {
                    "kind": "cpl",
                    "cpl": base(cpl),
                    "outcome": "deletion",
                    "ppl": None,
                    "tag": tag,
                    **times,
                }
            )
        elif kind == "s":
            realised = "ERR" if tag == "err" else base(ppl)
            if realised == base(cpl):
                tag = "distortion"
            out.append(
                {
                    "kind": "cpl",
                    "cpl": base(cpl),
                    "outcome": "substitution",
                    "ppl": realised,
                    "tag": tag,
                    **times,
                }
            )
        else:
            raise ValueError(f"Unknown L2-ARCTIC error type {iv.text!r}")
    return out


def min_edit(a: list[str], b: list[str]) -> list[tuple[int | None, int | None]]:
    """Levenshtein alignment of a and b; ties prefer match/sub, then delete, then insert."""
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(
                d[i - 1][j - 1] + (a[i - 1] != b[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1
            )
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return pairs[::-1]


def prepare(args) -> None:
    from asa_m2.audio.loader import load_audio
    from asa_m2.config import AudioConfig

    config = AudioConfig()
    old = {}
    with args.old_canonical.open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            old[r["sample_id"]] = r
    out = args.out
    for sub in ("source", "canonical", "annotations"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for spk in SPEAKERS:
        archive = args.archives / f"{spk}.zip"
        sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        assert spk not in ARCHIVE_SHA or sha == ARCHIVE_SHA[spk], (spk, sha)
        with ZipFile(archive) as zf:
            names = zf.namelist()
            ann = {
                Path(n).stem: n
                for n in names
                if "/annotation/" in n and n.lower().endswith(".textgrid")
            }
            for stem, member in sorted(ann.items()):
                sid = f"{spk}_{stem}"
                wav_bytes = zf.read(f"{spk}/wav/{stem}.wav")
                text = zf.read(f"{spk}/transcript/{stem}.txt").decode("utf-8").strip()
                (out / "annotations" / f"{sid}.TextGrid").write_bytes(zf.read(member))
                src = out / "source" / f"{sid}.wav"
                src.write_bytes(wav_bytes)
                audio = load_audio(src)
                prepared = preprocess_waveform(
                    audio.samples,
                    audio.info.sample_rate,
                    config.target_sample_rate,
                    normalize=False,
                    output_dtype="float64",
                    clip=True,
                )
                target = out / "canonical" / f"{sid}.wav"
                sf.write(
                    str(target),
                    prepared,
                    config.target_sample_rate,
                    subtype=config.subtype,
                    format="WAV",
                )
                csha = hashlib.sha256(target.read_bytes()).hexdigest()
                if sid in old:
                    assert csha == old[sid]["audio_sha256"], (
                        f"{sid}: canonical audio does not reproduce"
                    )
                rows.append(
                    {
                        "sample_id": sid,
                        "speaker_id": spk,
                        "l1": "Vietnamese",
                        "reference_text": text,
                        "source_audio_sha256": hashlib.sha256(wav_bytes).hexdigest(),
                        "audio_path": str(target.resolve()),
                        "audio_sha256": csha,
                        "duration_seconds": f"{sf.info(str(target)).duration:.6f}",
                        "annotation_path": str((out / "annotations" / f"{sid}.TextGrid").resolve()),
                        "in_eval_466_clean": int(sid in old),
                        "source_archive_sha256": sha,
                    }
                )
    with (out / "vn600_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (out / "m2_input_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(
            stream,
            fieldnames=["sample_id", "audio_path", "reference_text", "speaker_id"],
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(
            {k: r[k] for k in ("sample_id", "audio_path", "reference_text", "speaker_id")}
            for r in rows
        )
    n_old = sum(int(r["in_eval_466_clean"]) for r in rows)
    print(
        json.dumps(
            {
                "utterances": len(rows),
                "reproduced_466_hashes": n_old,
                "per_speaker": Counter(r["speaker_id"] for r in rows),
            }
        )
    )


def gold(args) -> None:
    sys.path.insert(0, str(REPO / "scripts/multidataset"))
    from run_m4_benchmarks import targets_of

    from asa_m4.adapters.m2_adapter import load_m2

    with (args.out / "vn600_manifest.csv").open(encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    rows: list[dict] = []
    summary: Counter = Counter()
    per_speaker: dict[str, Counter] = {}
    missing_m2 = []
    for r in manifest:
        sid, spk = r["sample_id"], r["speaker_id"]
        m2_path = args.m2_json / f"{sid}.json"
        if not m2_path.is_file():
            missing_m2.append(sid)
            continue
        targets = targets_of(load_m2(m2_path))
        ev = events(Path(r["annotation_path"]).read_text(encoding="utf-8-sig"))
        cpl = [e for e in ev if e["kind"] == "cpl"]
        pairs = min_edit([e["cpl"] for e in cpl], [t.phone for t in targets])
        m2_of = {a: b for a, b in pairs if a is not None and b is not None}
        summary["m2_phone_without_annotation"] += sum(a is None for a, _ in pairs)
        summary["annotation_phone_without_m2"] += sum(b is None for _, b in pairs)
        summary["dictionary_variant_mismatch"] += sum(
            1 for a, b in m2_of.items() if cpl[a]["cpl"] != targets[b].phone
        )
        c = per_speaker.setdefault(spk, Counter())
        for a, b in sorted(m2_of.items()):
            e, t = cpl[a], targets[b]
            if e["outcome"] == "deletion":
                label, realised = "deletion", None
            elif e["tag"] in ("err", "distortion"):
                label, realised = "substitution", e["ppl"]
            else:
                label = "correct" if e["ppl"] == t.phone else "substitution"
                realised = e["ppl"]
            rows.append(
                {
                    "sample_id": sid,
                    "speaker_id": spk,
                    "label": label,
                    "phone_index": t.phone_index,
                    "target_phone": t.phone,
                    "realized_phone": realised or "",
                    "insertion_after_phone_index": "",
                    "l1": "Vietnamese",
                    "split": "",
                    "tag": e["tag"],
                    "da_eligible": int(
                        label == "deletion"
                        or (label == "substitution" and e["tag"] not in ("err", "distortion"))
                    ),
                    "start_time": e["start_time"],
                    "end_time": e["end_time"],
                }
            )
            c[label] += 1
            summary[f"tag_{e['tag'] or 'clean'}"] += 1
        cpl_pos = -1
        for e in ev:
            if e["kind"] == "cpl":
                cpl_pos += 1
                continue
            anchors = [targets[m2_of[a]].phone_index for a in range(cpl_pos + 1) if a in m2_of]
            rows.append(
                {
                    "sample_id": sid,
                    "speaker_id": spk,
                    "label": "insertion",
                    "phone_index": "",
                    "target_phone": "",
                    "realized_phone": e["ppl"],
                    "insertion_after_phone_index": anchors[-1] if anchors else -1,
                    "l1": "Vietnamese",
                    "split": "",
                    "tag": e["tag"],
                    "da_eligible": 0,
                    "start_time": e["start_time"],
                    "end_time": e["end_time"],
                }
            )
            c["insertion"] += 1
    with (args.out / "gold_with_insertions.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=GOLD_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    report = {
        "utterances": len(manifest) - len(missing_m2),
        "missing_m2": missing_m2,
        "per_speaker": per_speaker,
        "summary": summary,
    }
    (args.out / "gold_summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=("prepare", "gold"))
    p.add_argument("--archives", type=Path, default=Path(r"D:\l2arctic_release_v5.0"))
    p.add_argument(
        "--old-canonical",
        type=Path,
        default=Path(r"D:\Project\asa-m3\reports\m3_vietnamese\canonical_audio_manifest.csv"),
    )
    p.add_argument("--m2-json", type=Path, help="M2 JSON folder (gold)")
    p.add_argument("--out", type=Path, default=REPO / ".tmp/v3/vn600")
    args = p.parse_args()
    (prepare if args.command == "prepare" else gold)(args)


if __name__ == "__main__":
    main()
