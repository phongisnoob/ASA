"""Two phone recognisers as judges of what a stretch of audio sounds like. Neither shares weights
with XLS-R. Plan: phase_2_plan.md, sections 4 and 8.

A judge gives, for one phone of an utterance, the CTC log-likelihood of the whole phone sequence
with that phone replaced by each of the 39 CMU phones in turn.
"""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

SR = 16000
# Symbols of either recogniser that count as a CMU phone. A phone may have several pronunciations,
# each a sequence of symbol sets; "ɾ" is the English flap of T and D.
SETS = {
    "a": "a aː ɑ ɑː ɑːɹ ä ɐ̞ ɑ̱ ɒ", "ae": "æ æː", "ah": "ʌ ə ɐ ә ɤ̆ ɨ̞", "ao": "ɔ ɔː ɔːɹ ɒ",
    "e": "ɛ e e̞ ɛː ɛɹ", "ee": "e eː e̞", "er": "ɚ ɜː ɜ ɹ̩ ɻ̩ əɹ", "ih": "ɪ ᵻ ɪɹ i̞ ɨ",
    "iy": "i iː i̥ i̯ ij", "o": "o oː oːɹ o̞ ɔ", "uh": "ʊ ʊɹ ɵ", "uw": "u uː ʉ ʉ̞",
    "b": "b bː bʲ b̥ b̤", "ch": "tʃ t͡ʃ tɕ t͡ɕ t͡ʃʲ t͡ʃː tɕʰ", "d": "d d̪ dː dʲ d̚ d̥ ɾ ɖ", "dh": "ð d̪",
    "f": "f fː fʲ", "g": "ɡ g gː gʲ ɡʲ ɡ̥", "h": "h ɦ", "jh": "dʒ d͡ʒ d͡ʑ d͡ʒː dʑ",
    "k": "k kʰ kː kʲ kʷ", "l": "l ɫ lː lʲ l̪ əl l̩", "m": "m mː mʲ", "n": "n nː nʲ n̪ n̺ n̩",
    "ng": "ŋ ŋ̟ ɴ", "p": "p pʰ pː pʲ p̚", "r": "ɹ ɻ r ɑːɹ ɔːɹ oːɹ ɛɹ ɪɹ ʊɹ ɾʲ rː", "s": "s sː s̪ sʲ",
    "sh": "ʃ ɕ ʂ ʃʲː", "t": "t tʰ t̪ tː tʲ t̚ t̪ʰ ɾ ʈ", "th": "θ t̪", "v": "v vː vʲ ʋ v̞ β",
    "w": "w ʋ", "y": "j ʝ", "z": "z zː zʲ z̪", "zh": "ʒ ʑ ʐ",
    "AW": "aʊ", "AY": "aɪ", "EY": "eɪ", "OW": "oʊ əʊ", "OY": "ɔɪ",
}  # fmt: skip
SAYS = {
    "AA": ["a"], "AE": ["ae"], "AH": ["ah"], "AO": ["ao"], "EH": ["e"], "ER": ["er", "ah r"],
    "IH": ["ih"], "IY": ["iy"], "UH": ["uh"], "UW": ["uw"], "AW": ["AW", "a uh", "a w"],
    "AY": ["AY", "a ih", "a iy", "a y"], "EY": ["EY", "ee", "ee ih", "ee y"],
    "OW": ["OW", "o", "o uh", "o w"], "OY": ["OY", "ao ih", "ao y"], "B": ["b"], "CH": ["ch"],
    "D": ["d"], "DH": ["dh"], "F": ["f"], "G": ["g"], "HH": ["h"], "JH": ["jh"], "K": ["k"],
    "L": ["l"], "M": ["m"], "N": ["n"], "NG": ["ng"], "P": ["p"], "R": ["r"], "S": ["s"],
    "SH": ["sh"], "T": ["t"], "TH": ["th"], "V": ["v"], "W": ["w"], "Y": ["y"], "Z": ["z"],
    "ZH": ["zh"],
}  # fmt: skip
PHONES = tuple(SAYS)
NAMES = tuple(SETS)
FLOOR = -30.0  # log-probability of a symbol set that a recogniser does not have


def group_symbols(log_probs: torch.Tensor, vocab: dict[str, int], blank: int) -> torch.Tensor:
    """[T, V] -> [T, 1 + number of sets]: the blank, then the summed probability of every set."""
    out = [log_probs[:, blank]]
    for names in SETS.values():
        ids = [vocab[s] for s in dict.fromkeys(names.split()) if s in vocab]
        out.append(torch.logsumexp(log_probs[:, ids], 1) if ids
                   else torch.full_like(log_probs[:, 0], FLOOR))  # fmt: skip
    return torch.stack(out, 1).clamp_min(FLOOR)


def sequence_scores(emission: torch.Tensor, phones: list[str], at: int) -> np.ndarray:
    """Log-likelihood of `phones` with position `at` replaced by each of PHONES, the best
    pronunciation of each. The other phones use the pronunciation that this judge has."""

    def ids(says: str) -> list[int]:
        return [1 + NAMES.index(n) for n in says.split()]

    def best(p: str) -> list[int]:  # the pronunciation whose symbols are strongest somewhere
        return max((ids(s) for s in SAYS[p]),
                   key=lambda k: float(emission[:, k].amax(0).mean()))  # fmt: skip

    left = [i for p in phones[:at] for i in best(p)]
    right = [i for p in phones[at + 1 :] for i in best(p)]
    rows = [(n, left + ids(s) + right) for n, p in enumerate(PHONES) for s in SAYS[p]]
    size = torch.tensor([len(r) for _, r in rows])
    target = torch.zeros(len(rows), int(size.max()), dtype=torch.long)
    for i, (_, r) in enumerate(rows):
        target[i, : len(r)] = torch.tensor(r)
    batch = emission.double()[:, None].expand(-1, len(rows), -1)
    lengths = torch.full((len(rows),), len(emission))
    ll = -torch.nn.functional.ctc_loss(batch, target, lengths, size, reduction="none")
    out = np.full(len(PHONES), -np.inf)
    for (n, _), v in zip(rows, ll.tolist(), strict=True):
        out[n] = max(out[n], v)
    return out


class Wav2Vec2Judge:
    """facebook/wav2vec2-lv-60-espeak-cv-ft (Xu et al. 2021)."""

    def __init__(self, folder: Path, device: str):
        from transformers import Wav2Vec2ForCTC

        self.model = Wav2Vec2ForCTC.from_pretrained(folder / "w2v2").eval().to(device)
        self.device = device
        self.vocab = json.loads((folder / "w2v2/vocab.json").read_text(encoding="utf-8"))

    @torch.no_grad()
    def __call__(self, wav: np.ndarray) -> torch.Tensor:
        x = (wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)
        logits = self.model(torch.from_numpy(x.astype(np.float32))[None].to(self.device)).logits[0]
        return group_symbols(torch.log_softmax(logits.double(), -1).cpu(), self.vocab, 0)


class AllosaurusJudge:
    """Allosaurus uni2005 (Li et al. 2020): MFCC and BLSTM, on the CPU."""

    def __init__(self, folder: Path, device: str = "cpu"):
        from allosaurus.am.allosaurus_torch import AllosaurusTorchModel
        from allosaurus.am.utils import torch_load
        from allosaurus.pm.factory import read_pm

        path = folder / "allosaurus/uni2005"
        config = Namespace(**json.loads((path / "am_config.json").read_text(encoding="utf-8")))
        self.model = AllosaurusTorchModel(config).eval()
        torch_load(self.model, path / "model.pt", -1)
        self.features = read_pm(path, Namespace(model="uni2005", device_id=-1, lang="ipa"))
        lines = (path / "phone.txt").read_text(encoding="utf-8").splitlines()
        self.vocab = {s: int(i) for s, i in (line.split() for line in lines)}

    @torch.no_grad()
    def __call__(self, wav: np.ndarray) -> torch.Tensor:
        from allosaurus.audio import Audio

        np.random.seed(0)  # the MFCC code adds random dither
        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
        f = self.features.compute(Audio(pcm, SR)).astype(np.float32)
        logits = self.model(torch.from_numpy(f)[None], torch.tensor([len(f)]))[0]
        return group_symbols(torch.log_softmax(logits.double(), -1), self.vocab, 0)


JUDGES = {"wav2vec2": Wav2Vec2Judge, "allosaurus": AllosaurusJudge}


def best_threshold(right: np.ndarray, wrong: np.ndarray) -> float:
    """The LLR threshold with the best balanced accuracy; `right` should lie above it."""
    v = np.unique(np.concatenate([right, wrong]))
    cuts = np.concatenate([[v[0] - 1], (v[1:] + v[:-1]) / 2, [v[-1] + 1]])
    score = [np.mean(right > c) + np.mean(wrong <= c) for c in cuts]
    top = np.flatnonzero(np.isclose(score, max(score)))
    return float(cuts[top[len(top) // 2]])
