"""Phase 5, added AFTER the results at the reviewer's request. Not confirmatory. CPU only.

7c19bf8 (M4) can answer "uncertain": the score says error, the decoded phones disagree. The study
counts that as accepted. How many phones, and does the conclusion depend on how they are treated?

python -m scripts.xai_v2.phase5_exploratory
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from scripts.xai_v2 import phase4_run as p4
from scripts.xai_v2 import phase5_selective as p5
from scripts.xai_v2.phase0_baseline import write_json


def vetoed(f: dict) -> np.ndarray:
    return ~f["flag"].astype(bool) & (f["margin"] < 0)


def compare(dev: dict, test: dict, extra) -> dict:
    """AUGRC of B minus C and minus C2 when every policy also gets the columns extra(f)."""
    wrong, area = p5.wrong_decision(test), {}
    for name in ("margin", "mean_margin", "all"):
        columns = p5.POLICIES[name]
        x, y = (np.hstack([p5.design(f, columns, dev), extra(f)]) for f in (dev, test))
        m = LogisticRegression(max_iter=20000, tol=1e-8).fit(x, p5.wrong_decision(dev))
        risk = m.predict_proba(y)[:, 1]
        area[name] = p5.by_speaker(test, lambda k, r=risk: p5.curves(r[k], wrong[k])["augrc"])
    return {f"all_minus_{c}": p4.over_speakers(area["all"] - area[c], True)
            for c in ("margin", "mean_margin")}  # fmt: skip


def main() -> None:
    path = p5.WORK / f"scores_{p4.fingerprint()}.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    out: dict = {}
    for kind in p5.KINDS:
        dev, test = (p5.features([r for r in rows if r["part"] == p], kind)
                     for p in ("dev", "test"))  # fmt: skip
        left = [int(f.pop("left_out")[0]) for f in (dev, test)]
        phones = sorted(set(dev["phone"]))
        veto = vetoed(test)
        dev2, test2 = ({k: v[~vetoed(f)] for k, v in f.items()} for f in (dev, test))

        def none(f: dict) -> np.ndarray:
            return np.zeros((len(f["flag"]), 0))

        def the_phone(f: dict, phones=phones) -> np.ndarray:
            return np.array([[p == q for q in phones] for p in f["phone"]], float)

        out[kind] = {
            "phones_without_a_score_dev_test": left,
            "uncertain_in_m4": {"test_phones": int(veto.sum()), "mispronounced":
                                int((veto & (test["label"] != "correct")).sum())},
            "variants": {
                "as_planned_with_a_converged_fit": compare(dev, test, none),
                "all_policies_know_the_uncertain_phones":
                    compare(dev, test, lambda f: vetoed(f)[:, None].astype(float)),
                "all_policies_know_the_phone":
                    compare(dev, test, the_phone),
                "without_the_uncertain_phones": compare(dev2, test2, none),
            },
        }  # fmt: skip
        out[kind]["utterances_with_a_withheld_phone"] = {}
        for name in ("margin", "all"):
            risk = p5.risk_model(dev, p5.POLICIES[name])
            names = sorted(set(test["utterance"]))
            for c, cut in zip(p5.COVERAGE, np.quantile(risk(dev), p5.COVERAGE), strict=True):
                held = risk(test) > cut
                share = np.mean([held[test["utterance"] == u].any() for u in names])
                out[kind]["utterances_with_a_withheld_phone"][f"{name}@{c}"] = float(share)
    write_json(p5.RESULTS / "exploratory.json", out)


if __name__ == "__main__":
    main()
