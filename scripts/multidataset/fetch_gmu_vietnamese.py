"""Download the 40 Vietnamese GMU Speech Accent Archive samples (CC BY-NC-SA 4.0).

Writes <out>/audio/vietnameseN.mp3 and <out>/samples.json (IPA transcription, speaker metadata
and SHA-256 of the audio). The archive is a public website: requests are sequential with a delay.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
import urllib.request
from pathlib import Path

BASE = "https://accent.gmu.edu"
USER_AGENT = "asa-research-fetch/1.0"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def parse_sample_page(page: str) -> dict[str, object]:
    """Extract the bracketed IPA transcription and the biographical table of one sample page."""
    bio = {
        html.unescape(k).strip(): html.unescape(v).strip()
        for k, v in re.findall(r"<tr>\s*<td>(.*?)</td>\s*<td>(.*?)</td>\s*</tr>", page, re.S)
    }
    section = re.search(r'<h3 id="transcription">(.*?)<h3 id="biographical-data">', page, re.S)
    if section is None:
        raise ValueError("transcription section not found")
    if "no transcription yet" in section.group(1):
        return {"ipa": None, "biography": bio}
    block = re.search(r'lang="en-fonipa">(.*?)</p>', section.group(1), re.S)
    if block is None:
        raise ValueError("transcription block not found")
    text = html.unescape(re.sub(r"<[^>]+>", " ", block.group(1)))
    ipa = re.search(r"\[(.*)\]", text, re.S)
    if ipa is None:
        raise ValueError("bracketed IPA transcription not found")
    return {"ipa": " ".join(ipa.group(1).split()), "biography": bio}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()
    (args.output / "audio").mkdir(parents=True, exist_ok=True)
    samples = []
    for n in range(1, args.count + 1):
        sid = f"vietnamese{n}"
        page = _get(f"{BASE}/samples/{sid}/").decode("utf-8")
        parsed = parse_sample_page(page)
        if parsed["ipa"] is None:
            samples.append(
                {
                    "speaker_id": sid,
                    "source_url": f"{BASE}/samples/{sid}/",
                    "status": "no_transcription",
                    **parsed,
                }
            )
            print(sid, "no transcription", flush=True)
            time.sleep(args.delay)
            continue
        audio_path = args.output / "audio" / f"{sid}.mp3"
        if not audio_path.exists():
            audio_path.write_bytes(_get(f"{BASE}/audio/{sid}.mp3"))
            time.sleep(args.delay)
        samples.append(
            {
                "speaker_id": sid,
                "source_url": f"{BASE}/samples/{sid}/",
                "audio_url": f"{BASE}/audio/{sid}.mp3",
                "audio_file": f"audio/{sid}.mp3",
                "audio_sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest(),
                "license": "CC BY-NC-SA 4.0",
                "status": "ok",
                **parsed,
            }
        )
        print(sid, len(str(parsed["ipa"])), flush=True)
        time.sleep(args.delay)
    (args.output / "samples.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
