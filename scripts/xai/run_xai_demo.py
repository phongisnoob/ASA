"""Real-data XAI faithfulness / shortcut audit of DirectMDHead and 7c19bf8 (linear_l18).

python scripts/xai/run_xai_demo.py --stage heads        # once: rebuild seed-42 DirectMD heads
python scripts/xai/run_xai_demo.py --stage all --max-samples 60 --out docs/reports/xai_audit
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src"),
                str(REPO / "modules/m4/src")]  # fmt: skip

SEED = 42
CHILD, GPU_FAULT = "XAI_DEMO_CHILD", 75  # see supervise()
VN = ("HQTV", "PNV", "THV", "TLV")
CACHE = REPO / ".tmp/xai"
HEADS = CACHE / "directmd"
TIER2 = REPO / ".tmp/tier2"
PUBLISHED = {
    ("l2arctic", "linear_l18"): TIER2 / "ws4/rescore/baseline_7c19bf8__vn_loso/phones.csv",
    ("epadb", "linear_l18"): TIER2 / "ws4/baseline_7c19bf8__epadb_test/phones.csv",
    ("l2arctic", "directmd"): TIER2 / "ws4_oof/direct_md_oof__vn_loso/phones.csv",
    ("epadb", "directmd"): TIER2 / "ws4_oof_epadb/direct_md_oof__epadb_test/phones.csv",
}
EPADB_CAL = TIER2 / "ws4/baseline_7c19bf8__epadb_test/cal_s42"
FLAGGED = ("substitution", "deletion")
MODELS = ("directmd", "linear_l18")
CORPORA = ("l2arctic", "epadb")
NAME = {"directmd": "DirectMDHead", "linear_l18": "7c19bf8", "l2arctic": "L2-ARCTIC (VN)",
        "epadb": "EpaDB"}  # fmt: skip
XLSR = REPO / "local-models/m3/models/xls-r-300m"
VN_M2, VN_WAV = REPO / ".tmp/v3/vn600/m2_json600", REPO / ".tmp/v3/vn600/canonical"
EPADB_M2 = REPO / ".tmp/multidataset/m2/json_merged"
MANIFEST = REPO / "data/manifests/multi_dataset/unified_manifest.csv"
LOSO = REPO / ".tmp/m3_loso_layernorm_20261210/runs"
VN_OPS = Path(
    "D:/Project/icisn2027-asa-drive/doan-tuan-phong/04-single-encoder-ablation/7c19bf8_loso"
)
VOWELS = frozenset("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
SWAPS = {  # name -> (donor corpus: None = digital zero, "same" / "cross"; SNR dB; frozen norm)
    "zero": (None, None, False),
    "same_native": ("same", None, False),
    "cross_native": ("cross", None, False),
    "cross_20db": ("cross", 20, False),
    "cross_10db": ("cross", 10, False),
    "cross_10db_frozen_norm": ("cross", 10, True),
}
PRIMARY = "ig_zero"  # attribution used in figure 3 and for the case-study rule
MIN_UNITS = 5  # fewer contributing utterances -> no confidence interval (null)
N_ADEBAYO = 12
ADEBAYO_STAGES = ("head", "layer_17", "layer_16", "layer_15", "layer_14")
TF_BIN_S = 0.05  # time resolution of the time-frequency map for /s/ (other phones: 20 bins)
DONOR_SECONDS = 12.0
# stratum -> targets out of 60; `both` = flagged by both models at OP2
QUOTAS = {"s_tp_both": 14, "th_tp_both": 4, "sh_tp_both": 4, "t_tp_both": 4,
          "final_dk_tp_both": 3, "vowel_tp_both": 3, "fp_any": 10, "fn_any": 6,
          "tn_matched": 12}  # fmt: skip


@dataclass
class Utt:
    sid: str
    corpus: str
    speaker: str
    wav_path: Path
    segments: list
    silences: list
    final: set  # positions (in `segments`) of word-final phones
    phones: dict = field(default_factory=dict)  # position -> {"label", model: published row}

    @property
    def silence_seconds(self) -> float:
        return sum(b - a for a, b in self.silences)

    def wave(self) -> np.ndarray:
        from scripts.xai.adapters import load_raw_wave

        return load_raw_wave(self.wav_path)


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")  # fmt: skip


def clean(x):
    """Strict JSON: numpy -> python, NaN / inf -> null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def published(corpus: str, model: str) -> dict:
    """{(sample_id, phone_index): row}: seed-42 label, log_margin and forced OP1/OP2 flags."""
    import tier2_report as tr

    out: dict = {}
    for r in tr.read_csv(PUBLISHED[corpus, model]):
        if int(r["seed"]) != SEED:
            continue
        key = (r["sample_id"], int(r["phone_index"]))
        d = out.setdefault(key, {
            "speaker": r["speaker_id"].split(":")[-1], "label": r["label"],
            "phone": r.get("target_phone", ""),
            "log_margin": float(r["log_margin"]) if r["log_margin"] else np.nan})  # fmt: skip
        d[r["op"]] = r["decision"] in FLAGGED
    return out


# ---- step A: DirectMD heads and Platt parameters -------------------------------------------------


def build_heads() -> None:
    """Seed-42 DirectMD heads (LOSO on L2-ARCTIC, EpaDB-dev head) with OOF thresholds, plus the
    Platt parameters of 7c19bf8. Differences to the published rows are written next to them."""
    import ablate_single_encoder as ab
    import torch

    def cell(name: str, train: list, test: list, folds: list, corpus: str) -> dict:
        head = ab.train_md(train, SEED)
        lg = ab.oof_logits(train, folds, SEED, 8)
        thr = ab.logit_thresholds(lg, train)
        ref = published(corpus, "directmd")
        new: list = []
        old: list = []
        agree: dict = {"OP1": [], "OP2": []}
        for u, lgs in zip(test, ab.md_logits(head, test), strict=True):
            for (pi, _), v in zip(u["rows"], lgs, strict=True):
                r = ref[u["sample_id"], pi]
                new.append(float(v))
                old.append(-r["log_margin"])
                for op in agree:
                    agree[op].append(bool(v >= thr[op]) == r[op])
        d = np.abs(np.array(new) - old)
        torch.save({"state_dict": head.state_dict(), "thresholds": thr}, HEADS / f"{name}.pt")
        info = {"n_phones": len(new), "max_abs_logit_diff": d.max(),
                "median_abs_diff": np.median(d),
                "pearson": np.corrcoef(new, old)[0, 1], "bit_identical": bool(d.max() == 0),
                "decision_agreement": {k: np.mean(v) for k, v in agree.items()},
                "thresholds": thr, "train_speakers": sorted({u["speaker"] for u in train}),
                "torch": torch.__version__, "threads": torch.get_num_threads()}  # fmt: skip
        print(name, json.dumps(clean(info)), flush=True)
        return info

    HEADS.mkdir(parents=True, exist_ok=True)
    platt = fit_platt(ab)
    dump(HEADS / "platt.json", platt)
    print("platt", json.dumps(clean(platt)), flush=True)
    report = {}
    vn = ab.md_examples(ab.load_vn())
    for spk in VN:
        train = [u for u in vn if u["speaker"] != spk]
        test = [u for u in vn if u["speaker"] == spk]
        report[spk] = cell(spk, train, test, ab.speaker_folds(train, len(VN)), "l2arctic")
        dump(HEADS / "reproduction.json", report)
    dev, test = (ab.md_examples(ab.load_epadb(r)) for r in ("m4_calibration_dev", "test_epadb"))
    report["epadb"] = cell("epadb", dev, test, ab.speaker_folds(dev, 5), "epadb")
    dump(HEADS / "reproduction.json", report)


def fit_platt(ab) -> dict:
    """p_error of 7c19bf8 = sigmoid(a * log_margin + b), fitted without the scored speaker."""
    import run_m4_benchmarks as bench

    from asa_m4.adapters.m3_adapter import load_m3
    from asa_m4.calibration.calibrator import _fit_platt
    from asa_m4.config import CalibrationSettings

    def fit(score: list, labels: list, speakers: set) -> dict:
        s, y = np.array(score, float), np.array(labels, int)
        ok = np.isfinite(s)
        m = _fit_platt(s[ok], y[ok], CalibrationSettings())
        return {"a": m["a"], "b": m["b"], "n": int(ok.sum()), "n_errors": int(y[ok].sum()),
                "speakers": sorted(speakers)}  # fmt: skip

    rows = published("l2arctic", "linear_l18").values()
    out = {}
    for spk in VN:
        rest = [r for r in rows if r["speaker"] != spk]
        out[spk] = fit([r["log_margin"] for r in rest], [r["label"] != "correct" for r in rest],
                       {r["speaker"] for r in rest})  # fmt: skip
    score, y, speakers = [], [], set()
    for u in ab.load_epadb("m4_calibration_dev"):
        f = EPADB_CAL / "m3_cal" / f"{u['sample_id']}.m3.json"
        m3 = load_m3(f, f.with_suffix(".npz"), bench.CFG, bench.INVENTORY)
        res = bench.analyze_loaded(u["m2"], m3, bench.CFG, bench.INVENTORY)
        lm = {p["phone_index"]: p.get("log_margin") for p in res["phone_results"]}
        for pi, label in u["gold"]:
            score.append(np.nan if lm.get(pi) is None else lm[pi])
            y.append(label != "correct")
        speakers.add(u["speaker"].split(":")[-1])
    test = {r["speaker"] for r in published("epadb", "linear_l18").values()}
    assert not speakers & test
    out["epadb"] = fit(score, y, speakers)
    return out


# ---- inputs --------------------------------------------------------------------------------------


def fold_of(corpus: str, speaker: str) -> str:
    return speaker if corpus == "l2arctic" else "epadb"


def linear_checkpoint(fold: str) -> Path:
    i = VN.index(fold) + 1 if fold in VN else 4  # EpaDB was scored with fold 4 (held-out TLV)
    return LOSO / f"fold_{i}/seed_42/best.pt"


def op_artifact(fold: str, op: str) -> Path:
    base = VN_OPS / f"heldout_{fold}/seed_42" if fold in VN else EPADB_CAL
    return base / f"{op}_auto.json"


def check_inputs(corpora: list[str], models: list[str]) -> None:
    need = {XLSR: "XLS-R 300M encoder", VN_M2: "L2-ARCTIC M2 alignments", MANIFEST: "manifest",
            VN_WAV: "L2-ARCTIC audio", EPADB_M2: "EpaDB M2 alignments"}  # fmt: skip
    need |= {PUBLISHED[c, m]: "published rows" for c in corpora for m in MODELS}
    folds = [*(VN if "l2arctic" in corpora else ()), *(("epadb",) if "epadb" in corpora else ())]
    for f in folds:
        if "linear_l18" in models:
            need |= {linear_checkpoint(f): "7c19bf8 checkpoint"}
            need |= {op_artifact(f, op): "7c19bf8 operating point" for op in ("OP1", "OP2")}
    missing = [f"  {what}: {p}" for p, what in need.items() if not p.exists()]
    if missing:
        raise SystemExit("Missing inputs (restore them, then run the same command again):\n"
                         + "\n".join(missing))  # fmt: skip
    if any(not (HEADS / f"{f}.pt").is_file() for f in folds) or not (HEADS / "platt.json").exists():
        raise SystemExit(
            "DirectMD heads / Platt parameters are not built yet. Run:\n  "
            ".venv-xai/Scripts/python.exe scripts/xai/run_xai_demo.py --stage heads"
        )


def load_utts(corpus: str) -> list[Utt]:
    """Test utterances of the published rows, with both models' published rows per phone."""
    import tier2_report as tr

    from asa_m4.adapters.m2_adapter import load_m2
    from scripts.xai.adapters import segments_from_m2, silence_intervals_from_m2

    rows = {m: published(corpus, m) for m in MODELS}
    speakers = {sid: r["speaker"] for (sid, _), r in rows["linear_l18"].items()}
    audio = {r["utterance_id"]: Path(r["audio_path"]) for r in tr.read_csv(MANIFEST)
             if r["dataset"] == "epadb"}  # fmt: skip
    out = []
    for sid in sorted(speakers):
        vn = corpus == "l2arctic"
        m2 = load_m2((VN_M2 if vn else EPADB_M2) / f"{sid}.json")
        wav = VN_WAV / f"{sid}.wav" if vn else audio[sid]
        if not wav.is_file():
            raise SystemExit(f"Missing audio of {sid}: {wav}")
        segs = segments_from_m2(m2)
        word = {iv.phone_index: iv.word_index for iv in m2.phone_intervals}
        final = {i for i, s in enumerate(segs)
                 if word.get(s.phone_index + 1) != word[s.phone_index]}  # fmt: skip
        u = Utt(sid, corpus, speakers[sid], wav, segs, silence_intervals_from_m2(m2), final)
        for i, s in enumerate(segs):
            pub: dict = {m: rows[m].get((sid, s.phone_index)) for m in MODELS}
            if all(pub.values()):
                assert pub["directmd"]["label"] == pub["linear_l18"]["label"]
                u.phones[i] = {"label": pub["directmd"]["label"], **pub}
        out.append(u)
    return out


def groups_of(u: Utt, i: int) -> list[str]:
    p = u.segments[i].phone
    out = ["all"]
    out += ["s"] if p == "S" else ["sh"] if p == "SH" else []
    out += ["th_dh"] if p in ("TH", "DH") else []
    out += ["final_tdk"] if p in ("T", "D", "K") and i in u.final else []
    return out + (["vowels"] if p in VOWELS else [])


def outcome(label: str, flagged: bool) -> str:
    wrong = label != "correct"
    return ("T" if wrong == flagged else "F") + ("P" if flagged else "N")


# ---- targets and donor noise ---------------------------------------------------------------------


def select_targets(utts: list[Utt], n: int) -> tuple[list[dict], dict]:
    """Deterministic strata on the PUBLISHED OP2 decisions; the same targets for both models."""
    rng = np.random.default_rng(SEED)
    pool = []
    for u in utts:
        for i, ph in u.phones.items():
            if np.isfinite(ph["linear_l18"]["log_margin"]):  # at least one frame in the segment
                o = {m: outcome(ph["label"], ph[m]["OP2"]) for m in MODELS}
                pool.append({"utt": u, "idx": i, "phone": u.segments[i].phone, "o": o,
                             "label": ph["label"], "final": i in u.final})  # fmt: skip
    order = rng.permutation(len(pool))
    # utterances with little silence go last inside every stratum
    pool = sorted((pool[k] for k in order), key=lambda t: t["utt"].silence_seconds < 0.15)
    both = lambda t, o: set(t["o"].values()) == {o}  # noqa: E731
    some = lambda t, o: o in t["o"].values()  # noqa: E731
    strata = {
        "s_tp_both": lambda t: t["phone"] == "S" and both(t, "TP"),
        "s_error_any": lambda t: t["phone"] == "S" and t["label"] != "correct",
        "th_tp_both": lambda t: t["phone"] == "TH" and both(t, "TP"),
        "sh_tp_both": lambda t: t["phone"] == "SH" and both(t, "TP"),
        "t_tp_both": lambda t: t["phone"] == "T" and both(t, "TP"),
        "final_dk_tp_both": lambda t: t["phone"] in "DK" and t["final"] and both(t, "TP"),
        "vowel_tp_both": lambda t: t["phone"] in VOWELS and both(t, "TP"),
        "fp_any": lambda t: some(t, "FP"),
        "fn_any": lambda t: some(t, "FN"),
        "tn_matched": lambda t: both(t, "TN"),
        "fill_tp_both": lambda t: both(t, "TP"),
        "fill_tp_any": lambda t: some(t, "TP"),
    }
    quota = {k: round(q * n / 60) for k, q in QUOTAS.items()}
    if utts[0].corpus == "epadb":  # only 4 annotated /s/ errors exist: take whatever there is
        quota["s_error_any"] = min(4, n)
    taken: list[dict] = []
    per_utt: Counter = Counter()
    counts = {}

    def take(t: dict, stratum: str) -> bool:
        if len(taken) >= n or per_utt[t["utt"].sid] >= 2 or any(t is x for x in taken):
            return False
        per_utt[t["utt"].sid] += 1
        t["stratum"] = stratum
        taken.append(t)
        return True

    for name, rule in strata.items():
        want = n if name.startswith("fill") else quota.get(name, 0)
        cand = [t for t in pool if rule(t)]
        if name == "fp_any":  # /s/ TH SH T first, then the rest, two of each phone at most first
            rank = {p: r for r, p in enumerate(("S", "TH", "SH", "T"))}
            seen: Counter = Counter()
            keyed: list = []
            for t in cand:
                keyed.append((seen[t["phone"]] // 2, rank.get(t["phone"], 9), len(keyed), t))
                seen[t["phone"]] += 1
            cand = [k[-1] for k in sorted(keyed, key=lambda k: k[:3])]
        if name == "s_tp_both":  # most are deletions (no /s/ was said): alternate the two labels
            kinds = [[t for t in cand if t["label"] == x] for x in ("substitution", "deletion")]
            cand = [t for pair in zip_longest(*kinds) for t in pair if t]
        got = 0
        if name == "tn_matched":  # follow the phones of the TPs already taken, in turn
            phones = [t["phone"] for t in taken if some(t, "TP")] or ["S"]
            cycle = list(dict.fromkeys(phones))
            by_phone = {p: [t for t in cand if t["phone"] == p] for p in cycle}
            k = 0
            while got < want and any(by_phone.values()):
                queue = by_phone[cycle[k % len(cycle)]]
                k += 1
                while queue and not take(queue.pop(0), name):
                    pass
                got = sum(t["stratum"] == name for t in taken)
                if len(taken) >= n:
                    break
        else:
            for t in cand:
                if got >= want:
                    break
                got += take(t, name)
        counts[name] = {"available": len(cand), "wanted": want if name in quota else None,
                        "taken": got}  # fmt: skip
    return taken, counts


def make_donors(utts: list[Utt], exclude: set[str]) -> dict:
    """{speaker: pool of real silence from the OTHER speakers of the corpus; "any": all speakers}.
    Silence is sil/sp >= 0.1 s, 20 ms trimmed at both ends, outside the deep-sample utterances."""
    rest = [u for u in utts if u.sid not in exclude]
    order = [rest[j] for j in np.random.default_rng(SEED).permutation(len(rest))]
    speakers = sorted({u.speaker for u in utts})
    return {k: donor_pool([u for u in order if u.speaker != k]) for k in (*speakers, "any")}


def donor_pool(utts: list[Utt]) -> dict:
    from scripts.xai.adapters import SR

    fade = round(0.005 * SR)
    up = np.sin(np.pi / 2 * (np.arange(fade) + 0.5) / fade).astype(np.float32)
    w, ids, speakers = np.zeros(0, np.float32), [], set()
    for u in utts:
        spans = [(a + 0.02, b - 0.02) for a, b in u.silences if b - a >= 0.1]
        if not spans:
            continue
        wav = u.wave()
        pieces = [wav[round(a * SR) : round(b * SR)] for a, b in spans]
        for p in (p for p in pieces if len(p) > 2 * fade):
            if len(w):  # equal-power join, no click
                joint = w[-fade:] * up[::-1] + p[:fade] * up
                w = np.concatenate([w[:-fade], joint])
                p = p[fade:]
            w = np.concatenate([w, p])
        ids.append(u.sid)
        speakers.add(u.speaker)
        if len(w) >= DONOR_SECONDS * SR:
            break
    if not len(w):
        raise SystemExit("No silence interval >= 0.1 s outside the sample: no donor noise")
    rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    return {"ids": ids, "speakers": sorted(speakers), "wav": w, "seconds": len(w) / SR,
            "rms_dbfs": 20 * np.log10(max(rms, 1e-12))}  # fmt: skip


def donor_for(ctx: dict, u: Utt, which: str | None) -> np.ndarray | None:
    """The donor starts at an utterance-specific offset, so not every swap hears the same noise."""
    if which is None:
        return None
    if which == "same":
        pool = ctx["donors"][u.corpus][u.speaker]
    else:
        pool = ctx["donors"][next(c for c in CORPORA if c != u.corpus)]["any"]
    offset = int(hashlib.sha256(u.sid.encode()).hexdigest(), 16) % len(pool["wav"])
    return np.roll(pool["wav"], -offset)


# ---- models --------------------------------------------------------------------------------------


def load_models(corpora: list[str], models: list[str], device: str) -> dict:
    """{(fold, model kind): MDDExplainableModel} on one shared encoder."""
    import torch

    from asa_m3.single_encoder import DirectMDHead
    from asa_m4.schemas.calibration import CalibrationArtifact
    from scripts.xai.adapters import MDDExplainableModel, XLSRTrunk, load_linear_head

    if device == "cuda":  # a larger pool spills into Windows shared memory, which is slow
        torch.cuda.set_per_process_memory_fraction(0.65)
    trunk = XLSRTrunk.load(XLSR, device=device)
    platt = json.loads((HEADS / "platt.json").read_text(encoding="utf-8"))
    out = {}
    for fold in [
        *(VN if "l2arctic" in corpora else ()),
        *(["epadb"] if "epadb" in corpora else []),
    ]:
        if "directmd" in models:
            saved = torch.load(HEADS / f"{fold}.pt", weights_only=True)
            head = DirectMDHead()
            head.load_state_dict(saved["state_dict"])
            out[fold, "directmd"] = MDDExplainableModel(
                trunk, "directmd", head, thresholds=saved["thresholds"], name=f"directmd:{fold}"
            )
        if "linear_l18" in models:
            arts = {op: CalibrationArtifact.from_dict(
                json.loads(op_artifact(fold, op).read_text(encoding="utf-8")))
                for op in ("OP1", "OP2")}  # fmt: skip
            out[fold, "linear_l18"] = MDDExplainableModel(
                trunk,
                "linear_l18",
                load_linear_head(linear_checkpoint(fold)),
                artifacts=arts,
                platt=(platt[fold]["a"], platt[fold]["b"]),
                name=f"linear_l18:{fold}",
            )
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- JSONL cache ---------------------------------------------------------------------------------


class Cache:
    """Append-only JSONL; a record counts only if it was made with the same inputs and code."""

    def __init__(self, path: Path, fingerprint: str):
        self.path, self.fp, self.data = path, fingerprint, {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # interrupted write
                    continue
                if r["fp"] == fingerprint:
                    self.data[r["key"]] = r["value"]

    def add(self, key: str, value: dict) -> None:
        value = clean(value)
        with self.path.open("a", encoding="utf-8") as s:
            line = json.dumps({"fp": self.fp, "key": key, "value": value}, allow_nan=False)
            s.write(line + "\n")
        self.data[key] = value


# ---- stage 3: deep audit -------------------------------------------------------------------------


def part(ctx: dict, key: str, compute):
    """A finished step of one target, kept on disk: a GPU fault then costs one step only."""
    path = ctx["parts"] / (key.replace(":", "_") + ".pkl")
    if path.is_file():
        return pickle.loads(path.read_bytes())  # noqa: S301 - written by this script
    t0, value = time.time(), compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_bytes(pickle.dumps(value))
    path.with_suffix(".tmp").replace(path)
    print(f"  {key} {time.time() - t0:.1f} s", flush=True)
    return value


def target_key(t: dict) -> str:
    return f"{t['utt'].sid}:{t['utt'].segments[t['idx']].phone_index}"


def shared_occlusions(ctx: dict, t: dict, models: dict) -> dict:
    """The three long occlusion sweeps, model after model inside each sweep: the encoder outputs
    of one sweep fit in the trunk's cache, those of all three do not."""
    from scripts.xai import perturbations as pt

    u, i, wav = t["utt"], t["idx"], t["wav"]
    bins = max(20, round(len(wav) / 16000 / TF_BIN_S)) if u.segments[i].phone == "S" else 20
    out: dict = {m: {} for m in models}
    for b in pt.BASELINES:
        for m, model in models.items():
            out[m][b] = part(ctx, f"{target_key(t)}:{m}:occl_{b}", lambda b=b, model=model:
                             pt.temporal_sliding_occlusion(model, wav, u.segments, i, baseline=b))
    for m, model in models.items():
        out[m]["tf"] = part(ctx, f"{target_key(t)}:{m}:tf", lambda model=model:
                            pt.spectrogram_tf_occlusion(model, wav, u.segments, i, time_bins=bins))
    return out


def deep_target(ctx: dict, t: dict, m: str, model, occ: dict) -> dict:
    from scripts.xai import attributions as at
    from scripts.xai import metrics as mt
    from scripts.xai import perturbations as pt
    from scripts.xai.adapters import frames_of_interval

    u, i, wav = t["utt"], t["idx"], t["wav"]
    segs, seg = u.segments, u.segments[i]
    key = f"{target_key(t)}:{m}"
    r: dict = {"predict": model.predict_phoneme_score(wav, segs, i)}

    ig = {b: part(ctx, f"{key}:ig_{b}", lambda b=b: at.integrated_gradients_frames(
              model, wav, segs, i, baseline_mode=b))
          for b in pt.BASELINES}  # fmt: skip
    attr = {"occl_pink": occ["pink_noise"]["attr_logit"], "occl_zero": occ["zero"]["attr_logit"],
            "ig_zero": ig["zero"]["attr"], "ig_pink": ig["pink_noise"]["attr"],
            "ixg_zero": at.input_x_gradient_frames(model, wav, segs, i)["attr"]}  # fmt: skip
    T = len(attr["ig_zero"])
    r["attr"] = attr
    r["attr_p"] = {"occl_pink": occ["pink_noise"]["attr_p"], "occl_zero": occ["zero"]["attr_p"]}
    r["ig_info"] = {b: {k: v for k, v in x.items() if k != "attr"} for b, x in ig.items()}

    S = frames_of_interval(T, seg.t_start, seg.t_end)
    S40 = mt.expand_frames(S, T, 40)
    sil = [frames_of_interval(T, a, b) for a, b in u.silences]
    B = np.setdiff1d(np.concatenate(sil), S) if sil else np.zeros(0, int)
    r["chance"] = {"exact": mt.chance_share(S, T), "coart40": mt.chance_share(S40, T),
                   "silence": mt.chance_share(B, T)}  # fmt: skip
    r["loc"] = {k: {"mass_exact": mt.in_span_mass(a, S), "mass_coart40": mt.in_span_mass(a, S40),
                    "pointing": mt.pointing_game_hit(a, S),
                    "pointing_coart40": mt.pointing_game_hit(a, S40),
                    "leakage": mt.silence_leakage_ratio(a, B)}
                for k, a in attr.items()}  # fmt: skip

    rank = {"ig_zero": attr["ig_zero"], "occl_pink": attr["occl_pink"],
            "random": mt.random_ranking(T, SEED + t["number"])}  # fmt: skip
    r["faith"] = {k: part(ctx, f"{key}:faith_{k}", lambda a=a:
                          mt.comprehensiveness_and_deletion_auc(model, wav, a, segs, i)
                          | {f"ins_{q}" if q == "curve" else q: v for q, v in
                             mt.sufficiency_and_insertion_auc(model, wav, a, segs, i).items()})
                  for k, a in rank.items()}  # fmt: skip

    r["span"] = {b: pt.span_region_occlusion(model, wav, segs, i, u.silences, baseline=b)
                 for b in pt.BASELINES}  # fmt: skip
    r["tf"] = occ["tf"]
    r["swap"] = {}
    for name, (donor, snr, frozen) in SWAPS.items():
        stats = (float(wav.mean()), float(wav.std())) if frozen else None
        r["swap"][name] = pt.counterfactual_silence_swap(
            model, wav, segs, i, u.silences, donor_for(ctx, u, donor), snr, norm_stats=stats
        )
    r["adebayo"] = part(ctx, f"{key}:adebayo", lambda: at.adebayo_sanity_check(
        model, wav, segs, i)["stages"]) if t["sanity"] else None  # fmt: skip
    r["audio_seconds"] = len(wav) / 16000
    return r


def run_deep(ctx: dict) -> None:
    for corpus in ctx["corpora"]:
        targets = ctx["targets"][corpus]
        t0, done = time.time(), 0
        for n, t in enumerate(targets):
            todo = [m for m in ctx["kinds"] if f"{target_key(t)}:{m}" not in ctx["deep"].data]
            if not todo:
                continue
            t["wav"] = t["utt"].wave()
            models = {m: ctx["models"][fold_of(corpus, t["utt"].speaker), m] for m in todo}
            occ = shared_occlusions(ctx, t, models)
            for m, model in models.items():
                ctx["deep"].add(f"{target_key(t)}:{m}", deep_target(ctx, t, m, model, occ[m]))
            del t["wav"]
            done += 1
            pace = (time.time() - t0) / done
            print(f"deep {corpus} {n + 1}/{len(targets)} {target_key(t)} {pace:.1f} s/target, "
                  f"left ~{pace * (len(targets) - n - 1) / 60:.0f} min", flush=True)  # fmt: skip


# ---- stage 4: population silence swap ------------------------------------------------------------


def run_population(ctx: dict) -> None:
    """Every phone of every test utterance, original vs. swapped silence (speech untouched)."""
    from scripts.xai.perturbations import silence_swap_waves

    plain = {k: v for k, v in SWAPS.items() if not v[2]}
    for corpus in ctx["corpora"]:
        t0, done = time.time(), 0
        utts = ctx["pop_utts"][corpus]
        for n, u in enumerate(utts):
            if u.sid in ctx["pop"].data:
                continue
            wav = u.wave()
            waves = {k: silence_swap_waves(wav, u.segments, u.silences, donor_for(ctx, u, d), snr)
                     for k, (d, snr, _) in SWAPS.items()}  # fmt: skip
            batch = np.stack([wav, *(waves[k] for k in plain)])
            stats = (float(wav.mean()), float(wav.std()))
            models = {m: ctx["models"][fold_of(corpus, u.speaker), m] for m in ctx["kinds"]}
            trunk = next(iter(models.values())).trunk

            def clear(trunk=trunk):
                trunk._cache.clear()
                trunk._cache_bytes = 0

            def compute(u=u, wav=wav, waves=waves, batch=batch, stats=stats, models=models):
                res: dict = {}
                clear()
                for m, model in models.items():
                    out = model.predict_all(batch, u.segments)
                    res[m] = {k: pack(out, j) for j, k in enumerate(("orig", *plain))}
                    for k in SWAPS.keys() - plain.keys():
                        res[m][k] = pack(model.predict_all(waves[k], u.segments, stats), 0)
                clear()  # control: the same waveform again, alone instead of inside a batch
                for m, model in models.items():
                    res[m]["rerun"] = pack(model.predict_all(wav, u.segments), 0)
                return clean(res)

            # The GPU of this project returned a wrong row about once in 1000 batches without any
            # error: accept an utterance only when two complete passes agree bit for bit.
            mismatches, res = 0, compute()
            while (again := compute()) != res:
                mismatches, res = mismatches + 1, again
            res["gpu_mismatches"] = mismatches
            ctx["pop"].add(u.sid, res)
            done += 1
            if done % 50 == 0 or n + 1 == len(utts):
                pace = (time.time() - t0) / done
                print(f"population {corpus} {n + 1}/{len(utts)} {pace:.2f} s/utterance", flush=True)


def pack(out: dict, row: int) -> dict:
    return {"logit": [float(f"{v:.8g}") for v in out["logit"][row]],
            "p": [float(f"{v:.8g}") for v in out["p_error"][row]],
            "op1": out["decision_op1"][row].astype(int).tolist(),
            "op2": out["decision_op2"][row].astype(int).tolist()}  # fmt: skip


# ---- stage 5: aggregate --------------------------------------------------------------------------


class Boot:
    """Utterance bootstrap stratified by speaker (tier2_metrics weights, B = 1000, seed 42). One
    set of draws per corpus is shared by all metrics, groups and models, so differences pair."""

    def __init__(self, unit_speakers: dict[str, str]):
        from scripts.xai import metrics as mt

        self.tm = mt._tier2_metrics()
        # (speaker, unit) order, as in metrics.bootstrap_summary
        self.ids = sorted(unit_speakers, key=lambda s: (unit_speakers[s], s))
        self.index = {s: k for k, s in enumerate(self.ids)}
        self.w = self.tm.bootstrap_weights([unit_speakers[s] for s in self.ids], 1000, SEED,
                                           "stratified")  # fmt: skip

    def units(self, sids) -> np.ndarray:
        return np.array([self.index[s] for s in sids], int)

    def ratio_draws(self, num: np.ndarray, den: np.ndarray, u: np.ndarray) -> np.ndarray:
        n = self.w @ np.bincount(u, num, len(self.ids))
        d = self.w @ np.bincount(u, den, len(self.ids))
        return np.divide(n, d, out=np.full(len(n), np.nan), where=d > 0)

    def cell(self, draws: np.ndarray, n: int, u: np.ndarray) -> dict:
        s = self.tm.summarise_draws(draws)
        units = len(np.unique(u))
        ci = s["ci95"] if units >= MIN_UNITS else None
        return {"point": s["point"], "ci95": ci, "n": int(n), "n_utterances": units}

    def mean(self, values, u: np.ndarray) -> dict:
        v = np.asarray(values, float)
        ok = np.isfinite(v)
        if not ok.any():
            return {"point": None, "ci95": None, "n": 0, "n_utterances": 0}
        return self.cell(self.ratio_draws(v[ok], np.ones(ok.sum()), u[ok]), ok.sum(), u[ok])


def flat_metrics(r: dict) -> dict:
    """One number per metric for one target x model."""
    from scripts.xai import metrics as mt

    f: dict = {f"chance_{k}": v for k, v in r["chance"].items()}
    f["p_error"], f["logit"] = r["predict"]["p_error"], r["predict"]["logit"]
    for a, loc in r["loc"].items():
        f |= {f"{k}__{a}": v for k, v in loc.items()}
        for k, c in (("mass_exact", "exact"), ("mass_coart40", "coart40"), ("leakage", "silence")):
            f[f"{k}_minus_chance__{a}"] = loc[k] - r["chance"][c]
            f[f"{k}_lift__{a}"] = loc[k] / r["chance"][c] if r["chance"][c] else np.nan
    names = ("comprehensiveness", "aopc", "deletion_auc", "sufficiency", "sufficiency_abs",
             "insertion_auc")  # fmt: skip
    for a, x in r["faith"].items():
        f |= {f"{k}{s}__{a}": x[f"{k}{s}"] for k in names for s in ("", "_pred")}
    for a in ("ig_zero", "occl_pink"):  # gate G2: against the random ranking of the same target
        f[f"comprehensiveness_pred_minus_random__{a}"] = (
            f[f"comprehensiveness_pred__{a}"] - f["comprehensiveness_pred__random"])  # fmt: skip
    for b, x in r["ig_info"].items():
        f[f"ig_completeness_error__{b}"] = x["completeness_error"]
        f[f"ig_completeness_below_5pct__{b}"] = float(x["completeness_error"] < 0.05)
    for b, x in r["span"].items():
        for region in ("target", "near100", "other_speech", "silence", "outside"):
            d = x[region]
            for q in ("d_logit", "d_p"):
                f[f"{region}_abs_{q}__{b}"] = abs(d[q]) if d else np.nan
            f[f"{region}_flip_op2__{b}"] = (
                float(d["decision_op2"] != x["orig"]["decision_op2"]) if d else np.nan
            )
        for region in ("silence", "other_speech"):
            c, d = f[f"{region}_abs_d_logit__{b}"], f[f"target_abs_d_logit__{b}"]
            f[f"{region}_exceeds_target__{b}"] = (
                float(c > d) if np.isfinite(c) and np.isfinite(d) else np.nan)  # fmt: skip
        for q in ("d_p", "d_logit"):
            ratio = (mt.target_to_context_ratio(x["target"][q], x["outside"][q])
                     if x["target"] and x["outside"] else np.nan)  # fmt: skip
            f[f"r_tc_{q[2:]}__{b}"] = ratio
            f[f"r_tc_{q[2:]}_above_1__{b}"] = float(ratio > 1) if np.isfinite(ratio) else np.nan
    for k, x in r["swap"].items():
        f[f"swap_abs_d_p__{k}"], f[f"swap_abs_d_logit__{k}"] = abs(x["d_p"]), abs(x["d_logit"])
        for op in ("op1", "op2"):
            d = f"decision_{op}"
            f[f"swap_flip_{op}__{k}"] = float(x["orig"][d] != x["swapped"][d])
    f |= {f"tf_in_segment_d_logit__band{b}": v for b, v in enumerate(tf_in_segment(r))}
    stages = r["adebayo"] or []
    for n, stage in enumerate(ADEBAYO_STAGES):  # cascading, from the head downwards
        x = stages[n] if stages else dict.fromkeys(("spearman_abs", "spearman_signed"), np.nan)
        f[f"adebayo_drop__{stage}"] = 1 - abs(num(x["spearman_abs"]))
        f[f"adebayo_spearman_signed__{stage}"] = num(x["spearman_signed"])
    f["adebayo_drop"] = f[f"adebayo_drop__{ADEBAYO_STAGES[-1]}"]
    return f


def tf_in_segment(r: dict) -> np.ndarray:
    """Delta logit per band, averaged over the time bins by their overlap with the target."""
    e = np.array(r["tf"]["time_edges"])
    overlap = np.clip(np.minimum(e[1:], r["segment"][1]) - np.maximum(e[:-1], r["segment"][0]), 0,
                      None)  # fmt: skip
    return np.array(r["tf"]["delta_logit"]) @ overlap / overlap.sum()


def deep_records(ctx: dict, corpus: str) -> list[dict]:
    """Cached deep results of the selected targets that are complete for every requested model."""
    out = []
    for t in ctx["targets"][corpus]:
        u, i = t["utt"], t["idx"]
        seg = u.segments[i]
        for m in ctx["kinds"]:
            r = ctx["deep"].data.get(f"{target_key(t)}:{m}")
            if r is None:
                raise SystemExit(f"Deep results are incomplete ({corpus}). Run:\n  {ctx['command']}"
                                 " --stage deep")  # fmt: skip
            r = {**r, "segment": (seg.t_start, seg.t_end)}
            flagged = bool(r["predict"]["decision_op2"])
            out.append({"target": t, "model": m, "raw": r, "flat": flat_metrics(r),
                        "outcome": outcome(t["label"], flagged),
                        "groups": groups_of(u, i)})  # fmt: skip
    return out


def aggregate_deep(ctx: dict, corpus: str) -> tuple[dict, list[dict], dict]:
    recs = deep_records(ctx, corpus)
    boot = Boot({t["utt"].sid: t["utt"].speaker for t in ctx["targets"][corpus]})
    names = list(recs[0]["flat"])
    csv_rows, res = [], {}

    def table(rows: list[dict]) -> dict:
        u = boot.units(r["target"]["utt"].sid for r in rows)
        out = {k: boot.mean([r["flat"][k] for r in rows], u) for k in names}
        for k in (k for k in names if k.startswith("r_tc_") and "above" not in k):
            v = np.array([r["flat"][k] for r in rows], float)
            v = v[np.isfinite(v)]
            # heavy tail: the median is the summary, and the mean is dropped
            out[k] = {"median": np.median(v) if len(v) else None, "n": len(v),
                      "n_undefined": len(rows) - len(v)}  # fmt: skip
        return out

    for m in ctx["kinds"]:
        rows = [r for r in recs if r["model"] == m]
        groups = sorted({g for r in rows for g in r["groups"]} - {"all"})
        res[m] = {
            "metrics": table(rows),
            "by_outcome": {o: table([r for r in rows if r["outcome"] == o])
                           for o in ("TP", "FP", "TN", "FN")
                           if any(r["outcome"] == o for r in rows)},
            "by_label": {x: table([r for r in rows if r["target"]["label"] == x])
                         for x in sorted({r["target"]["label"] for r in rows})},
            "by_phone_group": {g: table([r for r in rows if g in r["groups"]]) for g in groups},
            "s_true_positives": table([r for r in rows if "s" in r["groups"]
                                       and r["outcome"] == "TP"]),
            "counts": {"targets": len(rows), "outcomes": Counter(r["outcome"] for r in rows),
                       "phones": Counter(r["target"]["phone"] for r in rows)},
        }  # fmt: skip
        for r in rows:
            t, seg = r["target"], r["target"]["utt"].segments[r["target"]["idx"]]
            csv_rows.append({
                "corpus": corpus, "model": m, "sample_id": t["utt"].sid,
                "speaker": t["utt"].speaker, "phone_index": seg.phone_index, "phone": seg.phone,
                "label": t["label"], "t_start": seg.t_start, "t_end": seg.t_end,
                "word_final": int(t["final"]), "stratum": t["stratum"], "outcome": r["outcome"],
                "decision_op1": int(r["raw"]["predict"]["decision_op1"]),
                "decision_op2": int(r["raw"]["predict"]["decision_op2"]),
                "silence_seconds": t["utt"].silence_seconds, **r["flat"]})  # fmt: skip
    paired = {}
    if len(ctx["kinds"]) == 2:
        a, b = ([r for r in recs if r["model"] == m] for m in MODELS)
        u = boot.units(r["target"]["utt"].sid for r in a)
        paired = {k: boot.mean([np.subtract(num(x["flat"][k]), num(y["flat"][k]))
                                for x, y in zip(a, b, strict=True)], u)
                  for k in names if not (k.startswith("r_tc_") and "above" not in k)}  # fmt: skip
    return res, csv_rows, paired


def num(x) -> float:
    return np.nan if x is None else float(x)


DISTANCES = {"0-100ms": (0, 0.1), "100-300ms": (0.1, 0.3), "300-1000ms": (0.3, 1.0),
             ">1000ms": (1.0, np.inf)}  # fmt: skip


def population_arrays(ctx: dict, corpus: str) -> dict:
    """Flat arrays over all gold phones; [cond] arrays per model."""
    keys = ("orig", "rerun", *SWAPS)
    base: dict = {"sid": [], "wrong": [], "groups": [], "distance": [], "published": []}
    data: dict = {m: {k: {q: [] for q in ("logit", "p", "op1", "op2")} for k in keys}
                  for m in ctx["kinds"]}  # fmt: skip
    for u in ctx["pop_utts"][corpus]:
        res = ctx["pop"].data.get(u.sid)
        if res is None:
            raise SystemExit(f"Population results are incomplete ({corpus}). Run:\n  "
                             f"{ctx['command']} --stage population")  # fmt: skip
        idx = sorted(u.phones)
        for i in idx:
            s = u.segments[i]
            gaps = [max(a - s.t_end, s.t_start - b, 0) for a, b in u.silences]
            base["sid"].append(u.sid)
            base["wrong"].append(u.phones[i]["label"] != "correct")
            base["groups"].append(groups_of(u, i))
            base["distance"].append(min(gaps, default=np.nan))
            base["published"].append(u.phones[i])
        for m in ctx["kinds"]:
            for k in keys:
                for q, store in data[m][k].items():
                    store += [num(res[m][k][q][i]) for i in idx]
    base["wrong"], base["distance"] = np.array(base["wrong"], float), np.array(base["distance"])
    for m in data:
        data[m] = {k: {q: np.array(v, float) for q, v in x.items()} for k, x in data[m].items()}
    return {**base, "data": data}


def weighted_p95(v: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """95th percentile (lowest value reaching 95% of the weight) for every bootstrap row."""
    order = np.argsort(v)
    out = np.full(len(w), np.nan)
    for b, row in enumerate(w):
        c = np.cumsum(row[u[order]])
        if c[-1] > 0:
            out[b] = v[order[np.searchsorted(c, 0.95 * c[-1])]]
    return out


def aggregate_population(ctx: dict, corpus: str) -> tuple[dict, list[dict], dict]:
    a = population_arrays(ctx, corpus)
    boot = Boot({u.sid: u.speaker for u in ctx["pop_utts"][corpus]})
    unit, wrong = boot.units(a["sid"]), a["wrong"]
    masks = {g: np.array([g in x for x in a["groups"]])
             for g in ("all", "s", "th_dh", "final_tdk", "vowels")}  # fmt: skip
    masks |= {f"dist_{k}": (a["distance"] >= lo) & (a["distance"] < hi)
              for k, (lo, hi) in DISTANCES.items()}  # fmt: skip

    def metrics(m: str, cond: str, mask: np.ndarray, detection: bool) -> dict:
        """{metric: (draws, n, units)}"""
        o, x = ({q: v[mask] for q, v in a["data"][m][c].items()} for c in ("orig", cond))
        u, y = unit[mask], wrong[mask]
        one, out = np.ones(len(u)), {}

        def put(name, values, sel=None):
            sel = np.ones(len(u), bool) if sel is None else sel
            sel = sel & np.isfinite(values)
            if sel.any():
                out[name] = (boot.ratio_draws(values[sel], one[sel], u[sel]), sel.sum(), u[sel])

        for op in ("op1", "op2"):
            up = ((o[op] == 0) & (x[op] == 1)).astype(float)
            down = ((o[op] == 1) & (x[op] == 0)).astype(float)
            put(f"flip_rate_{op}", up + down)
            put(f"flip_correct_to_error_{op}", up)
            put(f"flip_error_to_correct_{op}", down)
            put(f"newly_flagged_among_accepted_{op}", up, o[op] == 0)
            put(f"newly_accepted_among_flagged_{op}", down, o[op] == 1)
            for tag, z in (("before", o), ("after", x)):
                put(f"recall_{op}_{tag}", z[op], y == 1)
                put(f"frr_{op}_{tag}", z[op], y == 0)
            put(f"recall_{op}_change", x[op] - o[op], y == 1)
            put(f"frr_{op}_change", x[op] - o[op], y == 0)
        dp, dl = np.abs(x["p"] - o["p"]), np.abs(x["logit"] - o["logit"])
        put("mean_abs_delta_p", dp)
        put("mean_abs_delta_logit", dl)
        ok = np.isfinite(dp)
        if ok.any():
            out["p95_abs_delta_p"] = (weighted_p95(dp[ok], u[ok], boot.w), ok.sum(), u[ok])
        if detection:
            ok = np.isfinite(o["logit"]) & np.isfinite(x["logit"])
            before, after = (np.array([boot.tm.weighted_auc(y[ok], z["logit"][ok], w[u[ok]])[0]
                                       for w in boot.w]) for z in (o, x))  # fmt: skip
            out["roc_auc_before"], out["roc_auc_after"] = (
                (d, ok.sum(), u[ok]) for d in (before, after)
            )
            out["roc_auc_change"] = (after - before, ok.sum(), u[ok])
        return out

    res: dict = {m: {} for m in ctx["kinds"]}
    paired: dict = {}
    rows = []
    for cond in ("rerun", *SWAPS):
        for g, mask in masks.items():
            if not mask.any():
                continue
            per_model = {m: metrics(m, cond, mask, not g.startswith("dist"))
                         for m in ctx["kinds"]}  # fmt: skip
            for m, cells in per_model.items():
                done = {k: boot.cell(*v) for k, v in cells.items()}
                res[m].setdefault(cond, {})[g] = done
                row = {"corpus": corpus, "model": m, "condition": cond, "group": g,
                       "n_phones": int(mask.sum())}  # fmt: skip
                for k, c in done.items():
                    lo, hi = c["ci95"] or (None, None)
                    row |= {k: c["point"], f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_n": c["n"]}
                rows.append(row)
            if len(per_model) == 2:
                d, l18 = (per_model[m] for m in MODELS)
                paired.setdefault(cond, {})[g] = {
                    k: boot.cell(d[k][0] - l18[k][0], d[k][1], d[k][2]) for k in d if k in l18
                }
        print(f"aggregated population {corpus} {cond}", flush=True)

    # the same check for every phone of the population: recomputed originals vs. published rows
    check = {}
    for m in ctx["kinds"]:
        x = a["data"][m]["orig"]
        check[m] = compare_published(a["published"], m, x["logit"], x["op1"], x["op2"])
    return res, rows, {"paired": paired, "self_check": check}


def compare_published(phones: list[dict], m: str, logit, op1, op2) -> dict:
    lm = np.array([p[m]["log_margin"] for p in phones])
    d = np.abs(-np.asarray(logit, float) - lm)
    d = d[np.isfinite(d)]
    return {"n_phones": len(phones), "n_scored": len(d), "max_abs_log_margin_diff": d.max(),
            "median_abs_log_margin_diff": np.median(d),
            "p99_abs_log_margin_diff": np.percentile(d, 99),
            "decision_agreement_op1": np.mean([p[m]["OP1"] == bool(v)
                                               for p, v in zip(phones, op1, strict=True)]),
            "decision_agreement_op2": np.mean([p[m]["OP2"] == bool(v)
                                               for p, v in zip(phones, op2, strict=True)]),
            }  # fmt: skip


def self_check(ctx: dict, corpus: str) -> dict:
    """Unperturbed recomputation of every phone of the sampled utterances vs. the published rows."""
    out = {}
    utts = {t["utt"].sid: t["utt"] for t in ctx["targets"][corpus]}.values()
    for m in ctx["kinds"]:
        phones: list = []
        cols: dict = {"logit": [], "decision_op1": [], "decision_op2": []}
        for u in utts:
            r = ctx["models"][fold_of(corpus, u.speaker), m].predict_all(u.wave(), u.segments)
            for i in sorted(u.phones):
                phones.append(u.phones[i])
                for q, v in cols.items():
                    v.append(r[q][0, i])
        out[m] = compare_published(phones, m, *cols.values())
        print(f"self-check {corpus} {m}:", json.dumps(clean(out[m])), flush=True)
    return out


def decision_guide(s: dict) -> dict:
    """Section 5.6 of 02_method_design_on_asa.md, fixed before any result was seen."""
    pop, deep = s["population_silence_swap"], s["metrics"]

    def column(c: dict, target, background) -> str:
        if c["ci95"] is None:
            return "none"
        lo, hi = c["ci95"]
        return "target" if target(lo, hi) else "background" if background(lo, hi) else "none"

    e1 = {k: column(pop[k]["all"]["flip_rate_op2"], lambda lo, hi: hi < 0.02,
                    lambda lo, hi: lo > 0.05) for k in SWAPS}  # fmt: skip
    e2 = {k: column(pop[k]["all"]["mean_abs_delta_p"], lambda lo, hi: hi < 0.02,
                    lambda lo, hi: lo > 0.05) for k in SWAPS}  # fmt: skip
    g1 = deep["adebayo_drop"]["point"]
    g2 = deep[f"comprehensiveness_pred_minus_random__{PRIMARY}"]["ci95"]
    gates = {"G1": g1 is not None and g1 > 0.5, "G2": g2 is not None and g2[0] > 0}
    e3 = e4 = "gate_failed"
    if all(gates.values()):
        e3 = column(deep[f"mass_coart40_lift__{PRIMARY}"], lambda lo, hi: lo > 2,
                    lambda lo, hi: hi < 1.2)  # fmt: skip
        e4 = column(deep[f"leakage_lift__{PRIMARY}"], lambda lo, hi: hi < 0.5,
                    lambda lo, hi: lo > 1)  # fmt: skip
    share = {b: deep[f"r_tc_logit_above_1__{b}"] for b in ("pink_noise", "zero")}
    e5 = {b: column(share[b], lambda lo, hi: lo > 0.5,
                    lambda lo, hi, b=b: hi < 0.5
                    and deep[f"silence_exceeds_target__{b}"]["point"] > 0.5)
          for b in share}  # fmt: skip
    e5_all = next(iter(e5.values())) if len(set(e5.values())) == 1 else "none"
    b2 = "same_native"
    passed = e1[b2] == e2[b2] == "target"
    background = any(
        e[b2] == "background" and sum(v == "background" for v in e.values()) >= 2 for e in (e1, e2)
    )
    flags = (e1[b2], e2[b2], e3, e4, *e5.values())
    context = all(deep[f"other_speech_exceeds_target__{b}"]["point"] > 0.5 for b in share)
    verdicts = [
        *(["relies_on_target_segment"]
          if passed and "target" in (e3, e5_all) and "background" not in flags else []),
        *(["background_leakage"] if background else []),
        *(["relies_on_speech_context"] if passed and context else []),
    ]  # fmt: skip
    return {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "gates": gates,
            "verdicts": verdicts or ["inconclusive"]}  # fmt: skip


def write_csv(path: Path, rows: list[dict]) -> None:
    import tier2_report as tr

    # empty cell = no data; never "nan"
    tr.write_csv(path, [{k: "" if v is None else v for k, v in clean(r).items()} for r in rows])


def aggregate(ctx: dict) -> None:
    out = ctx["out"] / "results"
    checks = json.loads(ctx["check_file"].read_text(encoding="utf-8"))
    summary: dict = {"meta": meta(ctx), "self_check": {"deep_sample": checks, "population": {}},
                     "corpora": {}, "paired_directmd_minus_linear_l18": {}}  # fmt: skip
    deep_rows, pop_rows = [], []
    for corpus in ctx["corpora"]:
        deep, rows, paired = aggregate_deep(ctx, corpus)
        deep_rows += rows
        pop, rows, extra = aggregate_population(ctx, corpus)
        pop_rows += rows
        summary["corpora"][corpus] = {m: {**deep[m], "population_silence_swap": pop[m]}
                                      for m in ctx["kinds"]}  # fmt: skip
        for m in ctx["kinds"]:
            s = summary["corpora"][corpus][m]
            s["decision_guide"] = decision_guide(s)
        summary["paired_directmd_minus_linear_l18"][corpus] = {
            "deep": paired,
            "population_silence_swap": extra["paired"],
        }
        summary["self_check"]["population"][corpus] = extra["self_check"] | {
            "gpu_mismatches_repaired": sum(
                ctx["pop"].data[u.sid]["gpu_mismatches"] for u in ctx["pop_utts"][corpus])
        }  # fmt: skip
    if "l2arctic" in ctx["corpora"]:
        case = case_study(ctx)
        summary["case_study"] = None if case is None else {
            "rule": case_study.__doc__, "target": target_key(case[ctx["kinds"][0]]["target"]),
            "label": case[ctx["kinds"][0]]["target"]["label"],
            "models": {
                m: r["flat"] | {f"swap_d_p__{k}": x["d_p"] for k, x in r["raw"]["swap"].items()}
                for m, r in case.items()
            },
        }
    dump(out / "xai_audit_summary.json", summary)
    write_csv(out / "per_phoneme_audit.csv", deep_rows)
    write_csv(out / "population_silence_swap.csv", pop_rows)
    print("wrote", out, flush=True)


def meta(ctx: dict) -> dict:
    import platform

    import captum
    import scipy
    import torch
    import transformers

    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True,  # noqa: E731
                                    text=True, check=True).stdout.strip()  # fmt: skip
    folds = sorted({fold_of(c, u.speaker) for c in ctx["corpora"] for u in ctx["utts"][c]})
    ckpt = {}
    for f in folds:
        ckpt[f] = {"directmd": {"path": rel(HEADS / f"{f}.pt"),
                                "sha256": sha256(HEADS / f"{f}.pt")},
                   "linear_l18": {"path": rel(linear_checkpoint(f)),
                                  "sha256": sha256(linear_checkpoint(f))},
                   **{op: {"path": rel(op_artifact(f, op)), "sha256": sha256(op_artifact(f, op))}
                      for op in ("OP1", "OP2")}}  # fmt: skip
    return {
        "seed": SEED, "max_samples": ctx["args"].max_samples, "limit_utts": ctx["args"].limit_utts,
        "git_commit": git("rev-parse", "HEAD"), "git_branch": git("branch", "--show-current"),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "captum": captum.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__},
        "checkpoints": ckpt,
        "platt_7c19bf8": json.loads((HEADS / "platt.json").read_text(encoding="utf-8")),
        "directmd_reproduction": json.loads(
            (HEADS / "reproduction.json").read_text(encoding="utf-8")),
        "donors": {c: {s: {k: v for k, v in p.items() if k != "wav"} for s, p in pools.items()}
                   for c, pools in ctx["donors"].items()},
        "strata": ctx["strata"],
        "s_errors_annotated": {c: sum(u.segments[i].phone == "S" and p["label"] != "correct"
                                      for u in ctx["utts"][c] for i, p in u.phones.items())
                               for c in ctx["corpora"]},
        "population_utterances": {c: len(ctx["pop_utts"][c]) for c in ctx["corpora"]},
        "conditions": {k: {"donor": d or "digital zero", "snr_db": s, "frozen_norm": f}
                       for k, (d, s, f) in SWAPS.items()}
                      | {"rerun": "same waveform computed again alone (numerical control)"},
        "primary_attribution": PRIMARY,
        "notes": [
            "CI: utterance bootstrap stratified by speaker, B = 1000; null when fewer than "
            f"{MIN_UNITS} utterances contribute.",
            "The deep sample is stratified by outcome and phone, not random: its averages describe "
            "the sample. The population rows cover every gold phone of the test utterances.",
            "outcome = annotated label vs. the recomputed OP2 decision; uncertain = accepted.",
            "The GPU used here faults at random (Xid 13) and rarely returns a wrong row silently. "
            "Population results are computed twice and must agree; deep results are computed once.",
            "sil/sp come from forced alignment: a few intervals contain speech.",
            "7c19bf8 is flagged as in full M4: calibration verdict `error` and a greedy decode "
            "that does not match the target phone; `uncertain` = accepted.",
            "Metrics without _pred use p_error; _pred use the probability of the predicted class.",
        ],
    }  # fmt: skip


def rel(p: Path) -> str:
    return p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else p.as_posix()


def case_study(ctx: dict) -> dict | None:
    """The L2-ARCTIC /s/ true positive flagged by both models (substitutions before deletions)
    whose mean mass_in +-40 ms (IG, both models) is closest to the median over those targets."""
    by: dict = {}
    for r in deep_records(ctx, "l2arctic"):
        by.setdefault(target_key(r["target"]), {})[r["model"]] = r
    ok = [c for c in by.values() if next(iter(c.values()))["target"]["phone"] == "S"
          and all(r["outcome"] == "TP" for r in c.values())]  # fmt: skip
    subs = [c for c in ok if next(iter(c.values()))["target"]["label"] == "substitution"]
    ok = subs or ok
    if not ok:
        return None
    mass = [np.mean([r["flat"][f"mass_coart40__{PRIMARY}"] for r in c.values()]) for c in ok]
    return ok[int(np.argmin(np.abs(np.array(mass) - np.median(mass))))]


# ---- stage 6: figures ----------------------------------------------------------------------------

COLOR = {"directmd": "#257de0", "linear_l18": "#f47230"}  # validated categorical slots 1 and 2
INK, INK2, GRID_C, RED, SIL = "#191919", "#666666", "#e7e7e7", "#dc3c3d", "#8a8a8a"
BANDS = ("0–1", "1–2.5", "2.5–4", "4–8")


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "legend.fontsize": 10, "axes.edgecolor": INK2, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "savefig.dpi": 300, "figure.facecolor": "white", "font.family": "DejaVu Sans"})  # fmt: skip
    return plt


def unit_scale(a) -> np.ndarray:
    a = np.abs(np.asarray(a, float))
    return a / max(a.max(), 1e-12)


def fmt(x, digits: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def figure_case(ctx: dict, case: dict, path: Path) -> None:
    import librosa

    from scripts.xai.adapters import SR, frame_centers

    plt = style()
    t = case[ctx["kinds"][0]]["target"]
    u, seg = t["utt"], t["utt"].segments[t["idx"]]
    wav = u.wave()
    dur = len(wav) / SR
    kinds = ctx["kinds"]
    fig = plt.figure(figsize=(12, 9.2))
    gs = fig.add_gridspec(3 + len(kinds), 1, height_ratios=[1, 1.5, *[0.95] * len(kinds), 1.75],
                          hspace=0.42, left=0.075, right=0.985, top=0.925, bottom=0.02)  # fmt: skip
    axes = [fig.add_subplot(gs[0])]
    axes += [fig.add_subplot(gs[k], sharex=axes[0]) for k in range(1, 2 + len(kinds))]
    x = np.arange(len(wav)) / SR
    axes[0].plot(x, wav, lw=0.5, color=INK2)
    axes[0].set(ylabel="Amplitude")
    mel = librosa.power_to_db(librosa.feature.melspectrogram(
        y=wav, sr=SR, n_fft=512, hop_length=80, n_mels=80, fmax=8000), ref=np.max)  # fmt: skip
    f_edges = librosa.mel_frequencies(81, fmax=8000)
    t_edges = np.minimum(np.arange(mel.shape[1] + 1) * 80 / SR, dur)
    axes[1].pcolormesh(t_edges, np.arange(81), mel, cmap="Greys", vmin=-70, vmax=0, rasterized=True)
    ticks = (500, 1000, 2500, 4000, 8000)
    axes[1].set_yticks(
        [np.interp(v, f_edges, np.arange(81)) for v in ticks], ["0.5", "1", "2.5", "4", "8"]
    )
    axes[1].set(ylabel="Log-mel (kHz)")
    centres = frame_centers(len(case[kinds[0]]["raw"]["attr"]["ig_zero"]))
    for ax, m in zip(axes[2:], kinds, strict=True):
        a = case[m]["raw"]["attr"]
        ax.fill_between(centres, unit_scale(a["occl_pink"]), color=COLOR[m], alpha=0.25, lw=0)
        ax.plot(centres, unit_scale(a["occl_pink"]), color=COLOR[m], lw=2,
                label="Temporal occlusion (pink noise)")  # fmt: skip
        ax.plot(centres, unit_scale(a["ig_zero"]), color=INK, lw=1.4, ls=(0, (4, 1.5)),
                label="Integrated Gradients (20 ms frames)")  # fmt: skip
        ax.set(ylim=(0, 1.05), ylabel="|attr.|, 0–1")
        ax.set_title(NAME[m], fontsize=11, pad=3)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 0.98), ncols=2, frameon=False,
                  borderaxespad=0)  # fmt: skip
    for k, ax in enumerate(axes):
        for a, b in u.silences:
            ax.axvspan(a, b, color=SIL, alpha=0.28, lw=0)
        if k < 2:
            ax.axvspan(seg.t_start, seg.t_end, fill=False, ec=RED, lw=2, zorder=5)
        else:
            ax.axvspan(seg.t_start, seg.t_end, color=RED, alpha=0.12, lw=0)
            for v in (seg.t_start, seg.t_end):
                ax.axvline(v, color=RED, lw=1.4)
        ax.set_xlim(0, dur)
        ax.tick_params(labelbottom=k == len(axes) - 1)
    axes[-1].set_xlabel("Time (s)", labelpad=1)
    axes[0].set_title(f"Red box: target /s/ ({seg.t_start:.2f}–{seg.t_end:.2f} s).  "
                      "Grey: silence (sil/sp) from alignment", fontsize=11, pad=4)  # fmt: skip
    title = f"/s/ labelled {t['label']}, flagged by both models ({u.sid}, phone {seg.phone_index})"
    fig.suptitle(title, x=0.075, ha="left", fontsize=13, fontweight="bold")

    box = fig.add_subplot(gs[-1])
    box.axis("off")
    rows = [[NAME[m], *case_numbers(case[m])] for m in kinds]
    head = [
        "Model",
        "p_error",
        "Mass in /s/\nexact (chance)",
        "Mass in /s/\n±40 ms (chance)",
        "Silence leakage\n(chance)",
        "R_TC = phone /\nall outside\n(>1: phone wins)",
        "Δp_error, silence\n→ other speaker,\nnative level",
        "Δp_error,\nsilence → other\ncorpus, 10 dB",
    ]
    table = box.table(cellText=rows, colLabels=head, loc="center", cellLoc="center",
                      bbox=(0, 0.16, 1, 0.74))  # fmt: skip
    table.auto_set_font_size(False)
    for (r, c), cell in table.get_celld().items():
        cell.set(edgecolor=GRID_C, linewidth=1)
        cell.set_text_props(
            fontsize=10 if r else 9.5, color=INK, fontweight="normal" if r else "bold"
        )
        cell.set_height(0.24 if r else 0.5)
        if c == 0 and r:
            cell.set_text_props(fontweight="bold")
    note = (
        "Mass and leakage: Integrated Gradients (silent-wave baseline). Chance = share of frames "
        "in that region. Δp_error = p(original) − p(changed background).\n"
        "R_TC = |Δlogit| masking the phone / |Δlogit| masking all other speech and silence "
        "together in one pass, not speech alone (as in Table 3)."
    )
    box.text(0, 0.0, note, fontsize=9, color=INK2, va="center", transform=box.transAxes)
    save(fig, path)


def case_numbers(r: dict) -> list[str]:
    f, c, a = r["flat"], r["raw"]["chance"], PRIMARY
    swap = r["raw"]["swap"]
    return [
        fmt(f["p_error"], 3),
        f"{fmt(f[f'mass_exact__{a}'])} ({fmt(c['exact'], 3)})",
        f"{fmt(f[f'mass_coart40__{a}'])} ({fmt(c['coart40'])})",
        f"{fmt(f[f'leakage__{a}'])} ({fmt(c['silence'])})",
        fmt(f["r_tc_logit__pink_noise"]),  # logit scale, as in the text and the tables
        f"{swap['same_native']['d_p']:+.3f}",
        f"{swap['cross_10db']['d_p']:+.3f}",
    ]


def figure_tf(ctx: dict, case: dict, path: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    plt = style()
    kinds = ctx["kinds"]
    t = case[kinds[0]]["target"]
    seg = t["utt"].segments[t["idx"]]
    cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f2a09a",
                                                     "#b3261e"])  # fmt: skip
    recs = [r for r in deep_records(ctx, "l2arctic") if r["target"]["phone"] == "S"]
    boot = Boot({x["utt"].sid: x["utt"].speaker for x in ctx["targets"]["l2arctic"]})
    fig, axes = plt.subplots(len(kinds), 2, figsize=(12, 3.4 * len(kinds) + 0.5), squeeze=False,
                             width_ratios=[2.9, 1])  # fmt: skip
    for (ax, side), m in zip(axes, kinds, strict=True):
        tf = case[m]["raw"]["tf"]
        z = np.array(tf["delta_logit"])
        lim = max(np.abs(z).max(), 1e-9)
        khz = np.array([tf["freq_bands"][0][0], *(b[1] for b in tf["freq_bands"])]) / 1000
        im = ax.pcolormesh(
            tf["time_edges"], khz, z, cmap=cmap, vmin=-lim, vmax=lim, rasterized=True
        )
        for y in khz[1:-1]:
            ax.axhline(y, color=INK2, lw=0.8, ls=":")
        for v in (seg.t_start, seg.t_end):
            ax.axvline(v, color=INK, lw=1.4)
        ax.set_xlim(max(0, seg.t_start - 0.8), min(tf["time_edges"][-1], seg.t_end + 0.8))
        ax.set_yticks(khz)
        ax.set(
            ylabel="Frequency (kHz)", title=f"{NAME[m]}: {t['utt'].sid} (black lines: target /s/)"
        )
        fig.colorbar(im, ax=ax, pad=0.015, label="Δ logit (original − masked)")
        rows = [r for r in recs if r["model"] == m]
        u = boot.units(r["target"]["utt"].sid for r in rows)
        cells = [boot.mean([r["flat"][f"tf_in_segment_d_logit__band{b}"] for r in rows], u)
                 for b in range(4)]  # fmt: skip
        y = np.arange(4)
        point = [c["point"] for c in cells]
        side.barh(y, point, height=0.55, color=COLOR[m])
        for k, c in enumerate(cells):
            if c["ci95"]:
                side.plot(c["ci95"], [k, k], color=INK, lw=1.5)
        side.axvline(0, color=INK2, lw=1)
        side.set_yticks(y, BANDS)
        side.set(ylabel="Band (kHz)", title=f"Inside /s/, mean of {len(rows)} /s/ targets")
        side.xaxis.grid(True, color=GRID_C, lw=0.8)
        side.set_axisbelow(True)
    axes[-1][0].set_xlabel("Time (s)")
    axes[-1][1].set_xlabel("Mean Δ logit (95% CI)")
    fig.suptitle("Time–frequency occlusion. Red: this region pushes the score towards "
                 "“mispronounced”; blue: towards “correct”", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, path)


def figure_aggregate(ctx: dict, summary: dict, path: Path) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt = style()
    a = PRIMARY
    deep = lambda k: lambda s: s["metrics"][k]  # noqa: E731
    noisy = lambda s: s["population_silence_swap"]["cross_10db"]["all"]["flip_rate_op2"]  # noqa: E731
    pop = lambda s: s["population_silence_swap"]["same_native"]["all"]["flip_rate_op2"]  # noqa: E731
    panels = [
        ("Mass_in (±40 ms)  ↑", deep(f"mass_coart40__{a}"), deep("chance_coart40"), "chance"),
        ("Silence Leakage  ↓", deep(f"leakage__{a}"), deep("chance_silence"), "chance"),
        ("Comprehensiveness  ↑", deep(f"comprehensiveness_pred__{a}"),
         deep("comprehensiveness_pred__random"), "random"),
        ("Sufficiency  ↓", deep(f"sufficiency_pred__{a}"), deep("sufficiency_pred__random"),
         "random"),
        ("Background Flip Rate, OP2  ↓", pop, noisy, "noise"),
        ("Adebayo sanity-check drop  ↑", deep("adebayo_drop"), None, None),
    ]  # fmt: skip
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    kinds, corpora = ctx["kinds"], ctx["corpora"]
    width = 0.34
    for ax, (title, get, control, kind) in zip(axes.flat, panels, strict=True):
        top, low, labels = 0.0, 0.0, []
        for i, c in enumerate(corpora):
            for j, m in enumerate(kinds):
                cell = get(summary["corpora"][c][m])
                if cell["point"] is None:
                    continue
                x = i + (j - (len(kinds) - 1) / 2) * (width + 0.03)
                lo, hi = cell["ci95"] or (cell["point"],) * 2
                ax.bar(x, cell["point"], width, color=COLOR[m])
                ax.plot([x, x], [lo, hi], color=INK, lw=1.6)
                ref = control(summary["corpora"][c][m])["point"] if control else None
                ends = [0, cell["point"], lo, hi, *([ref] if ref is not None else [])]
                if kind == "chance":
                    ax.plot([x - width / 2, x + width / 2], [ref, ref], color=RED, lw=2.2)
                elif kind == "random":
                    ax.plot(x, ref, "D", ms=8, mfc="white", mec=INK, mew=1.6, zorder=5)
                elif kind == "noise":
                    ax.plot(x, ref, "^", ms=8, mfc="white", mec=RED, mew=1.6, zorder=5)
                labels.append((x, cell["point"], max(0, hi), ref))
                top, low = max(top, *ends), min(low, *ends)
        n = [get(summary["corpora"][c][kinds[0]])["n"] for c in corpora]
        ax.set_xticks(
            range(len(corpora)), [f"{NAME[c]}\nn = {k:,}" for c, k in zip(corpora, n, strict=True)]
        )
        ax.tick_params(axis="x", length=0, labelcolor=INK)
        ax.set_xlim(-0.6, len(corpora) - 0.4)
        span = (top - low) or 1
        ax.set_ylim(low - 0.06 * span if low < 0 else 0, top + 0.2 * span)
        for x, value, end, ref in labels:  # next to its bar; above the marker only if they touch
            touches = ref is not None and end - 0.05 * span < ref < end + 0.16 * span
            ax.annotate(f"{value:.3f}" if top < 0.1 else f"{value:.2f}",
                        (x, ref if touches else end), xytext=(0, 9 if touches else 4),
                        textcoords="offset points", ha="center", fontsize=10,
                        color=INK)  # fmt: skip
        ax.axhline(0, color=INK2, lw=1)
        ax.yaxis.grid(True, color=GRID_C, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title)
    handles = [Patch(color=COLOR[m], label=NAME[m]) for m in kinds]
    handles += [Line2D([], [], color=INK, lw=1.6, label="95% CI"),
                Line2D([], [], color=RED, lw=2.2, label="Chance (share of frames)"),
                Line2D([], [], marker="D", ls="", ms=8, mfc="white", mec=INK, mew=1.6,
                       label="Random-ranking control"),
                Line2D([], [], marker="^", ls="", ms=8, mfc="white", mec=RED, mew=1.6,
                       label="Flip rate at 10 dB SNR noise")]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncols=len(handles), frameon=False)
    title = "Faithfulness and background-shortcut audit (↑ higher is better, ↓ lower is better)"
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.045, 1, 0.98), h_pad=2)
    save(fig, path)


def save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    with plt.rc_context({"pdf.fonttype": 42}):  # TrueType: IEEE rejects Type 3 fonts
        fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)
    print("wrote", path, "and .pdf", flush=True)


def figures(ctx: dict) -> None:
    out = ctx["out"] / "figures"
    if "l2arctic" in ctx["corpora"]:
        case = case_study(ctx)
        if case is None:
            print("figures 1 and 2 skipped: no /s/ true positive of both models in the sample")
        else:
            figure_case(ctx, case, out / "fig1_case_study_s_phoneme.png")
            figure_tf(ctx, case, out / "fig2_time_freq_s_heatmap.png")
    f = ctx["out"] / "results/xai_audit_summary.json"
    if not f.is_file():
        raise SystemExit(f"{f} is missing. Run:\n  {ctx['command']} --stage aggregate")
    figure_aggregate(ctx, json.loads(f.read_text(encoding="utf-8")),
                     out / "fig3_aggregate_audit_l2arctic_epadb.png")  # fmt: skip


# ---- command line --------------------------------------------------------------------------------


def make_context(args: argparse.Namespace) -> dict:
    corpora = [c for c in CORPORA if c in args.corpus]
    kinds = [m for m in MODELS if m in args.models]
    check_inputs(corpora, kinds)
    utts = {c: load_utts(c) for c in CORPORA}  # both: each corpus gives the other's donor noise
    targets, strata, donors = {}, {}, {}
    for c in CORPORA:
        targets[c], strata[c] = select_targets(utts[c], args.max_samples)
        sanity = set(np.random.default_rng(SEED).permutation(len(targets[c]))[:N_ADEBAYO].tolist())
        for k, t in enumerate(targets[c]):
            t["number"], t["sanity"] = k, k in sanity
        donors[c] = make_donors(utts[c], {t["utt"].sid for t in targets[c]})
        print(f"{c}: {len(utts[c])} utterances, {len(targets[c])} targets,",
              json.dumps(strata[c]), flush=True)  # fmt: skip
    code = [Path(__file__).with_name(f"{n}.py") for n in
            ("adapters", "perturbations", "attributions", "metrics")]  # fmt: skip
    heads = sorted(HEADS.glob("*.pt")) + [HEADS / "platt.json"]
    h = hashlib.sha256(b"v1" + repr((SWAPS, TF_BIN_S)).encode())
    for f in [*code, *heads]:
        h.update(f.read_bytes())
    for c in CORPORA:
        for p in donors[c].values():
            h.update(p["wav"].tobytes())
    out = args.out.resolve()
    cache = CACHE / "cache" / hashlib.sha256(str(out).encode()).hexdigest()[:10]
    command = (".venv-xai/Scripts/python.exe scripts/xai/run_xai_demo.py --corpus "
               f"{' '.join(corpora)} --models {' '.join(kinds)} --max-samples {args.max_samples} "
               f"--seed {SEED} --device {args.device} --out {rel(out)}")  # fmt: skip
    command += f" --limit-utts {args.limit_utts}" if args.limit_utts else ""
    return {"args": args, "corpora": corpora, "kinds": kinds, "utts": utts, "targets": targets,
            "pop_utts": {c: spread(utts[c], args.limit_utts) for c in corpora},
            "strata": {c: strata[c] for c in corpora}, "donors": donors, "out": out,
            "deep": Cache(cache / "deep.jsonl", h.hexdigest()),
            "pop": Cache(cache / "population.jsonl", h.hexdigest()),
            "parts": cache / f"parts_{h.hexdigest()[:10]}",
            "check_file": cache / f"self_check_{h.hexdigest()[:10]}_{args.max_samples}.json",
            "command": command}  # fmt: skip


def spread(utts: list[Utt], limit: int | None) -> list[Utt]:
    """All utterances, or `limit` of them spread evenly (smoke runs)."""
    if not limit or limit >= len(utts):
        return utts
    return [utts[i] for i in np.linspace(0, len(utts) - 1, limit).round().astype(int)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--corpus", nargs="+", choices=CORPORA, default=list(CORPORA))
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--max-samples", type=int, default=60, help="target phones per corpus")
    p.add_argument("--seed", type=int, default=SEED, choices=[SEED],
                   help="only 42: heads, checkpoints and published rows are seed-42")  # fmt: skip
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=REPO / "docs/reports/xai_audit")
    p.add_argument("--stage", default="all", choices=("heads", "deep", "population", "aggregate",
                                                      "figures", "all"))  # fmt: skip
    p.add_argument(
        "--limit-utts",
        type=int,
        default=None,
        help="smoke runs: population stage on this many utterances per corpus",
    )
    args = p.parse_args()
    if args.stage == "heads":
        build_heads()
        return
    import torch

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    needs_gpu = args.device.startswith("cuda") and args.stage in ("deep", "population", "all")
    if needs_gpu and CHILD not in os.environ:
        supervise()
        return
    try:
        run_stages(args)
    except torch.AcceleratorError as exc:
        if CHILD not in os.environ:
            raise
        print("GPU fault:", str(exc).splitlines()[0], flush=True)
        os._exit(GPU_FAULT)  # the CUDA context is dead: only a new process can go on


def supervise() -> None:
    """Run the same command in a child process and restart it after a GPU fault. The caches keep
    every finished target, so a restart loses at most one. Stops after 5 faults in a row without
    a new cached result."""
    size = lambda: sum(f.stat().st_size for f in (CACHE / "cache").rglob("*.*l"))  # noqa: E731
    faults = stuck = 0
    while True:
        before = size()
        code = subprocess.run([sys.executable, "-u", *sys.argv], env=os.environ | {CHILD: "1"},
                              check=False).returncode  # fmt: skip
        if code != GPU_FAULT:
            print(f"finished with exit code {code} after {faults} GPU faults", flush=True)
            raise SystemExit(code)
        faults += 1
        stuck = stuck + 1 if size() == before else 0
        if stuck >= 5:
            raise SystemExit("5 GPU faults in a row without progress; run the command again later "
                             "or with --device cpu")  # fmt: skip
        print(f"restarting after GPU fault {faults}", flush=True)


def run_stages(args: argparse.Namespace) -> None:
    ctx = make_context(args)
    run = lambda s: args.stage in (s, "all")  # noqa: E731
    if run("deep") or run("population"):
        ctx["models"] = load_models(ctx["corpora"], ctx["kinds"], args.device)
    if run("population"):
        run_population(ctx)
    if run("deep"):
        if not ctx["check_file"].is_file():  # not again after every GPU fault
            dump(ctx["check_file"], {c: self_check(ctx, c) for c in ctx["corpora"]})
        run_deep(ctx)
    if run("aggregate"):
        aggregate(ctx)
    if run("figures"):
        figures(ctx)


if __name__ == "__main__":
    main()
