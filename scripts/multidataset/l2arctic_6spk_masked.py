"""Complete the standard 900-utterance L2-ARCTIC 6-speaker test (Paper 1, WS1).

    python scripts/multidataset/l2arctic_6spk_masked.py prepare L2ARCTIC_DIR OUT
    python scripts/multidataset/l2arctic_6spk_masked.py check-labels L2ARCTIC_DIR

Label policy "keep the utterance, leave the uncertain phones unscored": an annotation label that
M3's audit rejects (uncertain `err`, starred `X*`, unsupported or malformed labels) becomes the
token `<unk>` instead of dropping the whole utterance. `<unk>` has no inventory id, so M4's
sequence aligner pairs it with the canonical phone at that position as a substitution (or keeps
it as an insertion when the label was an insertion); eval_l2arctic_6spk.py --standard-900 then
drops every MDD row and insertion gap whose realised phone is `<unk>`, and leaves utterances
that contain `<unk>` out of PER (their reference phone sequence is not fully known). Every
label M3's audit accepts is parsed exactly as before (check-labels verifies this on the 662
already-scored utterances).

prepare  For the utterances of the 6 test speakers that are not yet scored
         (standard_900_inventory status excluded_by_labels or verified_no_m2): the source WAV
         and transcript from the corpus archive, the masked label sequence, an M2-identical
         16 kHz canonical WAV (asa_m3.canonical_audio's downmix/resample/write), and
           OUT/masked_manifest.csv      sample_id, speaker_id, l1, audio_path, audio_sha256,
                                        reference_text, phone_labels, n_masked, source members
           OUT/m2_input_manifest.csv    for asa-m2 prepare-corpus (source WAVs)
           OUT/oov_lexicon.txt          CMUdict pronunciations of the 2 words M2 skipped
         then prints the asa-m2 and asa-m3 extract-features commands.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src"),
                str(REPO / "modules/m4/src"), str(REPO / "modules/m2/src")]  # fmt: skip
import eval_l2arctic_6spk as six  # noqa: E402

MASK = "<unk>"
# CMUdict 0.7b pronunciations of the words the legacy M2 run skipped as out-of-vocabulary
OOV_LEXICON = {"promoter's": "P R AH0 M OW1 T ER0 Z", "tomfoolery": "T AA2 M F UW1 L ER0 IY0"}


def masked_labels(textgrid: str, known: set[str]) -> tuple[list[str], int]:
    """The audit's phone sequence, with `<unk>` where it would have rejected a label."""
    from asa_m3.annotations import parse_manual_phone_label
    from asa_m3.textgrid import parse_textgrid

    out, masked = [], 0
    for interval in parse_textgrid(textgrid)["phones"]:
        if not interval.text.strip() or interval.text.lower() in {"sil", "sp"}:
            continue
        try:
            label = parse_manual_phone_label(interval.text, known)
        except ValueError:
            out.append(MASK)
            masked += 1
            continue
        if label.phone is not None:
            out.append(label.phone)
    return out, masked


def _members(zf: ZipFile, speaker: str, stem: str) -> dict[str, str]:
    names = {n.lower(): n for n in zf.namelist()}
    return {kind: names[f"{speaker}/{kind}/{stem}.{ext}".lower()]
            for kind, ext in (("wav", "wav"), ("annotation", "textgrid"),
                              ("transcript", "txt"))}  # fmt: skip


def check_labels(corpus: Path) -> None:
    """masked_labels must equal the verified labels on every utterance the audit kept."""
    from asa_m3.cli import inventory

    known = set(inventory().phone_to_id)
    with six.JOINT.open(encoding="utf-8") as s:
        rows = [r for r in csv.DictReader(s) if r["speaker_id"] in six.TEST]
    bad = 0
    for speaker in six.TEST:
        with ZipFile(corpus / f"{speaker}.zip") as zf:
            for r in (r for r in rows if r["speaker_id"] == speaker):
                stem = r["sample_id"].split("_", 1)[1]
                text = zf.read(_members(zf, speaker, stem)["annotation"]).decode("utf-8-sig")
                labels, n = masked_labels(text, known)
                bad += int(n != 0 or labels != json.loads(r["phone_labels"]))
    print(json.dumps({"verified_rows": len(rows), "mismatches": bad}))
    if bad:
        raise SystemExit("masked_labels disagrees with the verified labels")


def prepare(corpus: Path, out: Path) -> None:
    import soundfile as sf

    from asa_m2.audio.loader import load_audio
    from asa_m2.config import AudioConfig
    from asa_m3.audio import preprocess_waveform
    from asa_m3.cli import inventory

    inv_csv = REPO / "docs/reports/paper1_tier2/ws1_l2arctic_6spk/standard_900_inventory.csv"
    with inv_csv.open(encoding="utf-8") as s:
        todo = [r for r in csv.DictReader(s) if r["status"] != "scored"]
    known = set(inventory().phone_to_id)
    config = AudioConfig()
    (out / "source_wav").mkdir(parents=True, exist_ok=True)
    (out / "canonical_audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for speaker in six.TEST:
        with ZipFile(corpus / f"{speaker}.zip") as zf:
            for r in (r for r in todo if r["speaker_id"] == speaker):
                sid = r["sample_id"]
                m = _members(zf, speaker, sid.split("_", 1)[1])
                annotation = zf.read(m["annotation"])
                labels, n_masked = masked_labels(annotation.decode("utf-8-sig"), known)
                source = out / "source_wav" / f"{sid}.wav"
                source.write_bytes(zf.read(m["wav"]))
                audio = load_audio(source)
                prepared = preprocess_waveform(audio.samples, audio.info.sample_rate,
                                               config.target_sample_rate, normalize=False,
                                               output_dtype="float64", clip=True)  # fmt: skip
                canonical = out / "canonical_audio" / f"{sid}.wav"
                sf.write(str(canonical), prepared, config.target_sample_rate,
                         subtype=config.subtype, format="WAV")  # fmt: skip
                rows.append({
                    "sample_id": sid, "speaker_id": speaker, "l1": six.TEST[speaker],
                    "audio_path": str(canonical.resolve()),
                    "audio_sha256": hashlib.sha256(canonical.read_bytes()).hexdigest(),
                    "source_audio_path": str(source.resolve()),
                    "reference_text": zf.read(m["transcript"]).decode("utf-8-sig").strip(),
                    "phone_labels": json.dumps(labels), "n_masked": n_masked,
                    "inventory_status": r["status"],
                    "source_audio_member": m["wav"], "source_annotation_member": m["annotation"],
                    "annotation_sha256": hashlib.sha256(annotation).hexdigest(),
                })  # fmt: skip
    with (out / "masked_manifest.csv").open("w", encoding="utf-8", newline="") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (out / "m2_input_manifest.csv").open("w", encoding="utf-8", newline="") as s:
        m2_writer = csv.writer(s, lineterminator="\n")
        m2_writer.writerow(["sample_id", "audio_path", "reference_text", "speaker_id"])
        m2_writer.writerows([r["sample_id"], r["source_audio_path"], r["reference_text"],
                             r["speaker_id"]] for r in rows)  # fmt: skip
    (out / "oov_lexicon.txt").write_text(
        "".join(f"{w}\t{p}\n" for w, p in OOV_LEXICON.items()), encoding="utf-8")
    summary = {"utterances": len(rows), "with_masked_phones": sum(r["n_masked"] > 0 for r in rows),
               "masked_phones": sum(r["n_masked"] for r in rows),
               "phones": sum(len(json.loads(r["phone_labels"])) for r in rows)}  # fmt: skip
    (out / "prepare_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    print(f"""next:
  asa-m2 prepare-corpus --config .tmp/external_l2arctic/m2_skip_oov.yaml \\
      --manifest {out}/m2_input_manifest.csv --output {out}/m2_corpus \\
      --lexicon {out}/oov_lexicon.txt
  asa-m2 validate-corpus --corpus {out}/m2_corpus
  asa-m2 align-mfa --config modules/m2/configs/mfa_default_beam.yaml \\
      --corpus {out}/m2_corpus --output {out}/m2_alignment --mode legacy \\
      --acoustic-model english_us_arpa
  asa-m3 extract-features --manifest {out}/masked_manifest.csv \\
      --checkpoint local-models/m3/models/xls-r-300m --cache {out}/features_layer_18 \\
      --hidden-state-layer 18""")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("corpus", type=Path)
    pr.add_argument("out", type=Path)
    ck = sub.add_parser("check-labels")
    ck.add_argument("corpus", type=Path)
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(a.corpus, a.out)
    else:
        check_labels(a.corpus)


if __name__ == "__main__":
    main()
