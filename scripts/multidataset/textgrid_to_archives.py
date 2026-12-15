"""Turn long, manually annotated recordings into verified L2-ARCTIC-style utterances.

    python scripts/multidataset/textgrid_to_archives.py LIST.csv OUT_DIR

LIST.csv columns: speaker, l1, stem, wav, textgrid. Each TextGrid has a "words" and a "phones"
tier; the phones tier follows the L2-ARCTIC manual convention (`CPL,PPL,s`, `CPL,sil,d`,
`sil,PPL,a`, `*` and `err` for uncertain labels).

Recordings are cut at the middle of word-tier pauses >= 0.3 s whose phones tier is plain silence
there, so no annotated insertion is split. The pieces are written as one archive per speaker
(SPEAKER/{wav,transcript,annotation}/...) and verified with asa_m3.dataset.prepare_archives,
unchanged: utterances with uncertain labels are rejected exactly as for L2-ARCTIC. Writes
OUT_DIR/archives/*.zip, OUT_DIR/data/{actual_phone_manifest.csv, m2_input_manifest.csv, audio/,
annotations/} and OUT_DIR/audit.json. No label is edited.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import wave
import zipfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "modules/m3/src"))
from asa_m3.cli import inventory  # noqa: E402
from asa_m3.dataset import audit_archives, prepare_archives  # noqa: E402
from asa_m3.textgrid import parse_textgrid  # noqa: E402

MIN_PAUSE = 0.3
SILENT = {"", "sil", "sp"}


def _tier(name: str, intervals: list[tuple[float, float, str]], xmax: float) -> list[str]:
    lines = ['        class = "IntervalTier"', f'        name = "{name}"', "        xmin = 0",
             f"        xmax = {xmax}", f"        intervals: size = {len(intervals)}"]
    for k, (a, b, t) in enumerate(intervals, 1):
        t = t.replace('"', '""')
        lines += [f"        intervals [{k}]:", f"            xmin = {a}", f"            xmax = {b}",
                  f'            text = "{t}"']
    return lines


def _textgrid(tiers: list[tuple[str, list]], xmax: float) -> str:
    out = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0",
           f"xmax = {xmax}", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
    for k, (name, iv) in enumerate(tiers, 1):
        out += [f"    item [{k}]:"] + _tier(name, iv, xmax)
    return "\n".join(out) + "\n"


def _clip(intervals, a: float, b: float) -> list[tuple[float, float, str]]:
    res = []
    for iv in intervals:
        s, e = max(iv.start, a), min(iv.end, b)
        if e - s > 1e-6:
            res.append((round(s - a, 6), round(e - a, 6), iv.text))
    return res


def segments(textgrid: Path, wav: Path):
    """Yield (transcript, wav bytes, TextGrid text) for each pause-delimited utterance."""
    tiers = parse_textgrid(textgrid.read_text(encoding="utf-8-sig"))
    words, phones = tiers["words"], tiers["phones"]
    with wave.open(str(wav)) as w:
        rate, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        frames = w.readframes(w.getnframes())
    total = len(frames) / (width * ch) / rate

    def phone_at(t: float) -> str:
        return next((p.text.strip().lower() for p in phones if p.start <= t < p.end), "")

    cuts = [0.0]
    for iv in words:
        mid = (iv.start + iv.end) / 2
        if (iv.text.strip() in SILENT and iv.end - iv.start >= MIN_PAUSE and phone_at(mid) in SILENT
                and 0 < mid < total):
            cuts.append(mid)
    cuts.append(total)
    for a, b in zip(cuts, cuts[1:], strict=False):
        wi = _clip(words, a, b)
        text = " ".join(t for _, _, t in wi if t.strip() not in SILENT and t.strip() != "`")
        if not text:
            continue
        seg = frames[int(a * rate) * width * ch:int(b * rate) * width * ch]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(ch)
            w.setsampwidth(width)
            w.setframerate(rate)
            w.writeframes(seg)
        dur = round(len(seg) / (width * ch) / rate, 6)
        yield text, buf.getvalue(), _textgrid([("words", wi), ("phones", _clip(phones, a, b))], dur)


def main() -> None:
    listing, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = list(csv.DictReader(listing.open(encoding="utf-8-sig")))
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_speaker[r["speaker"].upper()].append(r)
    l1 = {s: {r["l1"] for r in rs} for s, rs in by_speaker.items()}
    assert all(len(v) == 1 for v in l1.values()), "one L1 per speaker"
    (out / "archives").mkdir(parents=True, exist_ok=True)
    archives = []
    for spk, rs in sorted(by_speaker.items()):
        path = out / "archives" / f"{spk}.zip"
        n = 0
        with zipfile.ZipFile(path, "w") as z:
            for r in rs:
                pieces = segments(Path(r["textgrid"]), Path(r["wav"]))
                for k, (text, wav_bytes, tg) in enumerate(pieces, 1):
                    stem = f"{r['stem']}_{k:03d}"
                    z.writestr(f"{spk}/wav/{stem}.wav", wav_bytes)
                    z.writestr(f"{spk}/transcript/{stem}.txt", text + "\n")
                    z.writestr(f"{spk}/annotation/{stem}.TextGrid", tg)
                    n += 1
        archives.append(path)
        print(spk, "segments", n)
    inv = inventory()
    audit = audit_archives(archives, inv)
    (out / "audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    print("verified", prepare_archives(archives, out / "data", inv))
    manifest = out / "data" / "actual_phone_manifest.csv"
    data = list(csv.DictReader(manifest.open(encoding="utf-8-sig")))
    for r in data:  # asa_m3 only knows the 24 L2-ARCTIC speakers' L1s
        r["l1"] = next(iter(l1[r["speaker_id"]]))
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    main()
