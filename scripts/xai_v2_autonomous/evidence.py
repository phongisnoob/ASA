"""What a score owes to the text and what to the audio. Works on finished population runs, on the
CPU: tables of all phones, the text baseline and DirectMD heads trained on dev."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from scripts.xai_v2_autonomous import data as dt
from scripts.xai_v2_autonomous import provenance as pv
from scripts.xai_v2_autonomous.population import CONDITIONS

Table = dict[str, np.ndarray]
SMOOTH = (5.0, 2.0)  # weight of the parent rate: phone <- all phones, phone in context <- phone
# audio that a retrained head hears of an utterance, as conditions of population.py
HEARS = {"everything": "clean", "target_audio": "no_context", "context_audio": "no_target",
         "background": "nothing"}  # fmt: skip


def table(d: dt.Data, run: pv.Run, part: str) -> tuple[Table, np.ndarray]:
    """One row per labelled phone; and pooled features [phone, condition, 2H] (float16)."""
    cols, feats = defaultdict(list), []
    for u in d.utts[part]:
        r, a = run.data[u.sid], d.about[u.sid]
        n = len(u.segments)
        for j, i in enumerate(r["only"]):
            s = u.segments[i]
            cols["part"].append(part)
            cols["speaker"].append(u.speaker)
            cols["sid"].append(u.sid)
            cols["text"].append(a.text)
            cols["place"].append(f"{a.text}|{' '.join(a.canonical)}|{i}")
            cols["at"].append(i)
            cols["phone"].append(s.phone)
            cols["before"].append(a.canonical[i - 1] if i else "#")
            cols["after"].append(a.canonical[i + 1] if i + 1 < n else "#")
            cols["word_start"].append(a.word_start[i])
            cols["word_end"].append(a.word_end[i])
            cols["stress"].append(a.stress[i])
            cols["relative"].append(i / max(1, n - 1))
            cols["seconds"].append(s.t_end - s.t_start)
            cols["modal"].append(a.modal)
            cols["label"].append(u.phones[i]["label"])
            cols["wrong"].append(u.phones[i]["label"] != "correct")
            for kind in dt.KINDS:
                for c in CONDITIONS:
                    v = r["logit"][kind][c][j]
                    cols[f"{kind}/{c}"].append(np.nan if v is None else v)
                for op in ("OP1", "OP2"):
                    for c, flags in r[op][kind].items():
                        cols[f"{kind}/{op}/{c}"].append(bool(flags[j]))
        feats.append(np.load(run.folder / f"features/{u.sid}.npy").transpose(1, 0, 2))
    return {k: np.array(v) for k, v in cols.items()}, np.concatenate(feats)


def take(t: Table, k: np.ndarray) -> Table:
    return {c: v[k] for c, v in t.items()}


def join(*ts: Table) -> Table:
    return {c: np.concatenate([t[c] for t in ts]) for c in ts[0]}


# ---- text ----------------------------------------------------------------------------------------


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def _rates(keys: list, wrong: np.ndarray, ask: list, parent: np.ndarray, weight: float):
    n, m = Counter(keys), Counter(k for k, w in zip(keys, wrong, strict=True) if w)
    return np.array([(m[k] + weight * p) / (n[k] + weight)
                     for k, p in zip(ask, parent, strict=True)])  # fmt: skip


def text_scores(fit: Table, ask: Table) -> np.ndarray:
    """[row, 2]: log-odds of an error given the phone, and given the phone and its neighbours,
    from smoothed counts in `fit`. No audio, apart from the aligner's choice among the dictionary
    pronunciations (see data.About)."""

    def context(t: Table) -> list:
        return list(zip(t["before"], t["phone"], t["after"], strict=True))

    base = np.full(len(ask["wrong"]), fit["wrong"].mean())
    phone = _rates(list(fit["phone"]), fit["wrong"], list(ask["phone"]), base, SMOOTH[0])
    near = _rates(context(fit), fit["wrong"], context(ask), phone, SMOOTH[1])
    return np.stack([logit(phone), logit(near)], 1)


def held_out(t: Table, group: np.ndarray, score) -> np.ndarray:
    """score(fit, ask) for the rows of every group with the group left out of `fit`."""
    out = None
    for g in np.unique(group):
        k = group == g
        got = np.asarray(score(take(t, ~k), take(t, k)))
        out = np.full((len(k), *got.shape[1:]), np.nan) if out is None else out
        out[k] = got
    assert out is not None
    return out


def added(fit: Table, fit_text: np.ndarray, fit_more: np.ndarray, ask_text: np.ndarray,
          ask_more: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(text alone, text and `more`): scores for `ask` of two logistic regressions fitted on the
    same rows. fit_text and fit_more must be held-out scores of the rows of `fit`."""
    from sklearn.linear_model import LogisticRegression

    more, ask = fit_more.reshape(len(fit_more), -1), ask_more.reshape(len(ask_more), -1)
    ok = np.isfinite(more).all(1)
    centre, scale = more[ok].mean(0), more[ok].std(0) + 1e-9
    a, y = fit_text[ok], fit["wrong"][ok]
    alone = LogisticRegression(max_iter=5000).fit(a, y)
    both = LogisticRegression(max_iter=5000).fit(np.hstack([a, (more[ok] - centre) / scale]), y)
    x = np.hstack([ask_text, (ask - centre) / scale])
    out, k = np.full(len(x), np.nan), np.isfinite(x).all(1)
    out[k] = both.decision_function(x[k])
    return alone.decision_function(ask_text), out


# ---- DirectMD heads on stored features -----------------------------------------------------------


def speaker_folds(speakers: np.ndarray, n: int = 5, seed: int = 42) -> list[set[str]]:
    """The folds that gave DirectMD its published thresholds (ablate_single_encoder)."""
    import ablate_single_encoder as ab

    named = [{"speaker": f"epadb:{s}"} for s in np.unique(speakers)]
    return [{s.split(":")[-1] for s in f} for f in ab.speaker_folds(named, n)]


def train_head(t: Table, x: np.ndarray, seed: int, phone: bool = True, audio: bool = True):
    """A DirectMD head by the published recipe. x: [row, 2H], or [row, k, 2H] to show every phone
    k times. `phone=False` hides which phone it should be, `audio=False` hides the audio."""
    import torch

    from asa_m4.inventory import CMU39_PHONES
    from scripts.xai_v2.phase1_heads import train_pooled

    ids = {p: i for i, p in enumerate(CMU39_PHONES, start=1)}
    x = x[:, None] if x.ndim == 2 else x
    examples = []
    for sid in dict.fromkeys(t["sid"]):  # one step per utterance, as published
        k = np.flatnonzero(t["sid"] == sid)
        z = torch.from_numpy(x[k].reshape(-1, x.shape[-1]).astype(np.float32))
        name = np.repeat([ids[p] if phone else 0 for p in t["phone"][k]], x.shape[1])
        y = np.repeat(t["wrong"][k], x.shape[1]).astype(np.float32)
        examples.append((z if audio else torch.zeros_like(z), torch.from_numpy(name),
                         torch.from_numpy(y)))  # fmt: skip
    head = train_pooled(examples, seed)
    head.shows = (phone, audio)
    return head


def apply_head(head, t: Table, x: np.ndarray) -> np.ndarray:
    import torch

    from asa_m4.inventory import CMU39_PHONES
    from scripts.xai_v2.phase1_heads import _logits

    ids = {p: i for i, p in enumerate(CMU39_PHONES, start=1)}
    phone, audio = getattr(head, "shows", (True, True))
    z = torch.from_numpy(x.astype(np.float32))
    name = torch.tensor([ids[p] if phone else 0 for p in t["phone"]])
    with torch.inference_mode():
        return _logits(head, z if audio else torch.zeros_like(z), name).double().numpy()


def dev_directmd(t: Table, x: np.ndarray, seed: int = 42) -> np.ndarray:
    """[row, condition]: DirectMD on dev, every speaker by a head that did not train on it."""
    out = np.full((len(t["wrong"]), len(CONDITIONS)), np.nan)
    for fold in speaker_folds(t["speaker"]):
        k = np.isin(t["speaker"], list(fold))
        head = train_head(take(t, ~k), x[~k, 0], seed)
        for c in range(len(CONDITIONS)):
            out[k, c] = apply_head(head, take(t, k), x[k, c])
    return out
