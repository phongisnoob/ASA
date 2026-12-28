"""EpaDB in three speaker-disjoint parts, and the two detectors.

dev    10 speakers: DirectMD, all thresholds and all calibration were fitted on them
test   10 speakers: opened by every phase of V2; exploratory from now on
fresh  30 speakers (role m3_stage1_train): in the training data of neither audited detector; no
       score of them by these detectors was found. V2 used their audio for the
       phone judges, the choice of frequency bands, the spliced controls and the babble voices.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scripts.xai_v2 import additive_noise as an
from scripts.xai_v2.phase0_baseline import frozen_runner
from scripts.xai_v2_autonomous import provenance as pv

ROLES = {"dev": "m4_calibration_dev", "fresh": "m3_stage1_train", "test": "test_epadb"}
SEEDS = (42, 52, 62, 72, 82)
KINDS = ("directmd", "linear_l18")
FOLD = "epadb"


@dataclass
class About:
    """What is known of an utterance without listening to it, plus the aligner's choice of
    pronunciation: M2 lets the aligner pick among dictionary variants, so `canonical` depends a
    little on the audio. `modal` says that it is the usual sequence of this sentence."""

    text: str
    canonical: tuple[str, ...]
    modal: bool = True
    word_start: tuple[bool, ...] = ()
    word_end: tuple[bool, ...] = ()
    stress: tuple[int, ...] = ()
    said: dict[int, str] = field(default_factory=dict)  # segment -> phone the annotators heard


class Data:
    def __init__(self, root: Path, parts=("dev", "fresh", "test"), scratch: Path | None = None):
        self.rd = frozen_runner(root, scratch or pv.REPO / ".tmp/xai_v2_autonomous/scratch")
        import ablate_single_encoder as ab  # the line above puts it on the path

        self.root = root
        ab.EPADB_M2 = root / ".tmp/multidataset/m2/json_merged"
        ab.MANIFEST = root / "data/manifests/multi_dataset/unified_manifest.csv"
        csv.field_size_limit(10**8)
        with ab.MANIFEST.open(encoding="utf-8", newline="") as f:
            rows = {r["utterance_id"]: r for r in csv.DictReader(f) if r["dataset"] == "epadb"}
        self.rows = rows
        self.about: dict = {}
        self.excluded: dict = {}
        self.utts = {p: self._load(ab, p) for p in parts}
        self.talk = [an.Talk(k, r["speaker_id"], self._text(r), _path(r))
                     for k, r in rows.items() if r["split_role"] == ROLES["fresh"]]  # fmt: skip
        common: dict = defaultdict(Counter)
        for a in self.about.values():
            common[a.text][a.canonical] += 1
        for a in self.about.values():
            a.modal = a.canonical == min(common[a.text], key=lambda c: (-common[a.text][c], c))
        speakers = [{u.speaker for u in v} for v in self.utts.values()]
        if sum(map(len, speakers)) != len(set().union(*speakers)):
            raise SystemExit("A speaker is in two parts")

    @staticmethod
    def _text(r: dict) -> str:
        return " ".join(r["text"].lower().split())

    def _load(self, ab, part: str) -> list:
        import run_m4_benchmarks as bench

        from asa_m4.inventory import split_stress
        from scripts.xai.adapters import segments_from_m2, silence_intervals_from_m2

        out, planned = [], {k for k, r in self.rows.items() if r["split_role"] == ROLES[part]}
        for x in ab.load_epadb(ROLES[part]):
            sid, m2 = x["sample_id"], x["m2"]
            segments = segments_from_m2(m2)
            at = {s.phone_index: i for i, s in enumerate(segments)}
            phones = {at[i]: {"label": label} for i, label in x["gold"] if i in at}
            if not phones:
                self.excluded[sid] = "no labelled phone with a time"
                continue
            iv = {i.phone_index: i for i in m2.phone_intervals}
            word = [iv[s.phone_index].word_index for s in segments]
            said = {}
            for op in bench.align_sequences(bench.targets_of(m2), bench.decoded_of(
                    json.loads(self.rows[sid]["actual_phones"])), bench.SEQ_CFG):  # fmt: skip
                if op.op in ("match", "substitution") and op.target.phone_index in at:
                    said[at[op.target.phone_index]] = op.decoded.phone
            self.about[sid] = About(
                self._text(self.rows[sid]), tuple(s.phone for s in segments),
                word_start=tuple(i == 0 or word[i - 1] != w for i, w in enumerate(word)),
                word_end=tuple(i == len(word) - 1 or word[i + 1] != w for i, w in enumerate(word)),
                stress=tuple(split_stress(iv[s.phone_index].canonical_target_phone)[1] or 0
                             for s in segments), said=said)  # fmt: skip
            out.append(self.rd.Utt(
                sid, "epadb", x["speaker"].split(":")[-1], _path(self.rows[sid]), segments,
                silence_intervals_from_m2(m2), set(), phones))  # fmt: skip
        for sid in planned - {u.sid for u in out} - set(self.excluded):
            self.excluded[sid] = "no M2 alignment"
        return sorted(out, key=lambda u: u.sid)

    def counts(self) -> dict:
        out = {}
        for part, utts in self.utts.items():
            labels = Counter(p["label"] for u in utts for p in u.phones.values())
            gone = {k: v for k, v in self.excluded.items()
                    if self.rows[k]["split_role"] == ROLES[part]}  # fmt: skip
            out[part] = {
                "speakers": len({u.speaker for u in utts}), "utterances": len(utts),
                "sentences": len({self.about[u.sid].text for u in utts}),
                "phones": sum(labels.values()), "labels": dict(sorted(labels.items())),
                "excluded_utterances": dict(Counter(gone.values())),
                "utterances_with_a_usual_canonical_sequence":
                    sum(self.about[u.sid].modal for u in utts),
            }  # fmt: skip
        return out


def _path(r: dict) -> Path:
    return Path(r["audio_path"].replace("\\", "/"))


def _device(device: str) -> str:
    """With the name of the GPU: two kinds differ in the last digits and must not share a run."""
    if device == "cuda":
        import torch

        return f"cuda {torch.cuda.get_device_name(0)}"
    return device


def head_files(rd, v2_work: Path) -> dict[str, Path]:
    return {"directmd": rd.HEADS / "epadb.pt", "linear_l18": rd.linear_checkpoint(FOLD),
            **{f"seed_{s}": v2_work / f"phase1/heads/epadb_true_s{s}.pt"
               for s in SEEDS}}  # fmt: skip


def manifest(d: Data, *, entry: list[Path], config: dict, seeds: list[int], device: str,
             donors: dict[str, np.ndarray], samples: list[str], v2_work: Path) -> dict:  # fmt: skip
    """The `content` of a run on the utterances of `d`."""
    from asa_m4.schemas.calibration import CalibrationArtifact  # noqa: F401  checks the path

    rd, utts = d.rd, [u for v in d.utts.values() for u in v]
    encoder = {p.name: p for p in sorted(rd.XLSR.iterdir())
               if p.suffix in (".bin", ".safetensors", ".json")}  # fmt: skip
    audio = pv.files({u.sid: u.wav_path for u in utts})
    wrong = [k for k, h in audio.items() if h != "MISSING" and h != d.rows[k]["audio_sha256"]]
    if wrong:
        raise SystemExit(f"{len(wrong)} audio files differ from the corpus manifest: {wrong[:3]}")
    return {
        "code": pv.code_closure(entry), "config": config, "seeds": seeds, "device": _device(device),
        "precision": "float32", "packages": pv.packages(), "encoder": pv.files(encoder),
        "detectors": pv.files(head_files(rd, v2_work)),
        "thresholds": pv.files({**{op: rd.op_artifact(FOLD, op) for op in ("OP1", "OP2")},
                                "platt": rd.HEADS / "platt.json"}),
        "audio": audio,
        "alignments": pv.files({u.sid: d.root / f".tmp/multidataset/m2/json_merged/{u.sid}.json"
                                for u in utts}),
        "labels": {u.sid: {str(i): p["label"] for i, p in sorted(u.phones.items())} for u in utts},
        "donors": {k: hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest()
                   for k, w in donors.items()},
        "samples": samples, "split": {u.sid: p for p, v in d.utts.items() for u in v},
        "protocol": pv.PROTOCOL,
    }  # fmt: skip


def detectors(d: Data, device: str) -> dict:
    """{kind: detector} on one encoder, with M4's own timing in the veto (risk R06 of V2)."""
    from scripts.xai_v2.cache import Trunk
    from scripts.xai_v2.phase1_maps import load_detector

    trunk = Trunk.load(d.rd.XLSR, device=device)
    return {k: load_detector(d.rd, FOLD, k, trunk) for k in KINDS}


def seed_heads(d: Data, v2_work: Path) -> dict:
    """DirectMD heads trained on dev with other seeds; as published, one of them is seed 42."""
    import torch

    from asa_m3.single_encoder import DirectMDHead

    out = {}
    for name, path in head_files(d.rd, v2_work).items():
        if name.startswith("seed_"):
            head = DirectMDHead()
            saved = torch.load(path, weights_only=True, map_location="cpu")
            head.load_state_dict(saved["state_dict"])
            out[name] = head.eval().requires_grad_(False)
    return out
