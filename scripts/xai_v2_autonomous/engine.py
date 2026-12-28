"""The two detectors on batches of edited waves, without a cache and with checks for a faulty GPU.

`hidden` gives layer 18; everything a DirectMD head needs is `pool(hidden)` of the target phone, so
heads trained later can be applied on the CPU to stored pooled features.
"""

from __future__ import annotations

import numpy as np
import torch

from scripts.xai.adapters import SR, normalise
from scripts.xai_v2.cache import weights_digest
from scripts.xai_v2_autonomous import data as dt

Stats = tuple[float, float]


class Engine:
    def __init__(self, d: dt.Data, device: str):
        if device == "cuda":  # more would spill into the shared memory of Windows
            torch.cuda.set_per_process_memory_fraction(0.65)
        self.models = dt.detectors(d, device)
        self.trunk = self.models["directmd"].trunk
        self.device, self.retries = device, 0
        self.digest = weights_digest(self.trunk)

    @torch.no_grad()
    def hidden(self, waves: np.ndarray, stats: Stats | None = None) -> torch.Tensor:
        """[B, T, H]. With `stats` every wave is normalised by this mean and SD, otherwise by its
        own. A row that is not finite is computed once more; twice is an error."""
        x = normalise(waves, stats)
        size, out = max(1, min(8, 8 * 6 * SR // x.shape[1])), []
        for a in range(0, len(x), size):
            part = torch.from_numpy(x[a : a + size]).to(self.device)
            for attempt in range(2):
                h = self.trunk.transformer(self.trunk.cnn(part))
                if torch.isfinite(h).all():
                    break
                self.retries += 1
                if attempt:
                    raise RuntimeError("The encoder gave NaN twice for the same wave")
            out.append(h)
        return torch.cat(out)

    @torch.no_grad()
    def pooled(self, h: torch.Tensor, segments) -> torch.Tensor:
        """[B, n, 2H]: input of the DirectMD head for every wave and phone."""
        m = self.models["directmd"]
        spans = m._md_spans(segments, h.shape[1])
        return torch.stack([m.head.pool(x, spans) for x in h])

    @torch.no_grad()
    def logits(self, h: torch.Tensor, segments) -> dict[str, np.ndarray]:
        """{kind: [B, n]}; NaN for a phone that 7c19bf8 cannot score (no frame centre in it)."""
        md, ln = self.models["directmd"], self.models["linear_l18"]
        return {"directmd": md._md_logits(h, segments).double().cpu().numpy(),
                "linear_l18": -ln._margins(ln._probs(h), segments)}  # fmt: skip

    def decisions(self, h: torch.Tensor, logit: dict, segments, only: list[int]) -> dict:
        """{kind: {op: [B, n]}} as M4 decides, with its veto for 7c19bf8."""
        ln, scored = self.models["linear_l18"], [segments[i] for i in only]
        veto = np.stack([ln._matched(p, segments, only) for p in ln._probs(h)])
        out: dict = {}
        for kind, m in self.models.items():
            out[kind] = {op: m._decide(logit[kind], scored, op) for op in ("OP1", "OP2")}
        out["linear_l18"] = {op: v & ~veto for op, v in out["linear_l18"].items()}
        return out

    def close(self) -> dict:
        """Notes for the seal; stops if the weights are not the ones of the start."""
        if weights_digest(self.trunk, self.digest) != self.digest:
            raise RuntimeError("The encoder weights changed during the run")
        note: dict = {"encoder_weights": self.digest, "recomputed_batches": self.retries}
        if self.device == "cuda":
            note |= {"peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                     "reserved_vram_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        try:
            import psutil

            m = psutil.Process().memory_info()
            note["peak_ram_gib"] = round(getattr(m, "peak_wset", m.rss) / 2**30, 2)
        except ImportError:
            pass
        return note


def rounded(x) -> list:
    """For JSON: 5 decimals; None for a missing score."""
    return [None if not np.isfinite(v) else round(float(v), 5) for v in np.asarray(x, float)]
