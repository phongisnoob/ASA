"""v3 Phase 5: export a fine-tuned checkpoint's log-posteriors locally (CPU) for the external sets.

The Colab VM that held the Phase 2 checkpoints was reclaimed; only Zero-VN-Train seed 42 epoch 15
survived locally. This script rebuilds that model (pinned espeak snapshot + the checkpoint) and
writes [frames, 40] float16 log-probabilities in the layout colab_finetune_encoder.py uses
(<run>/export/epoch_XX/<set>.npz), so score_finetuned_m4.py-style scoring reads them unchanged.

Sets (split roles of the unified manifest):
  gmu           test_gmu_vietnamese, sentence-level: the WS4 sentence clips are decoded one by one
                and stitched on the paragraph timeline; `<sid>__start` holds each frame's start
  so762_test    test_speechocean762
  buckeye_test  test_buckeye_native
  l2arctic_6spk_std900
                the utterances that complete the standard 900 L2-ARCTIC 6-speaker test
                (l2arctic_6spk_masked.py prepare DIR, read from --std900 DIR), for
                eval_l2arctic_6spk.py score-npz --standard-900
  --check N     first N epadb_dev utterances, compared with the Colab (GPU, fp16) export

    python scripts/multidataset/export_finetuned_local.py \\
        --ckpt .tmp/v3_finetune/runs/espeak_seed_42/epoch_15.pt --sets gmu,so762_test,buckeye_test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "modules/m3/src"), str(REPO / "scripts/multidataset")]
from colab_finetune_encoder import PRETRAINED, sha256  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from asa_m3 import raw_training as rt  # noqa: E402

ROLES = {
    "gmu": "test_gmu_vietnamese",
    "so762_test": "test_speechocean762",
    "buckeye_test": "test_buckeye_native",
}
GMU = REPO / ".tmp/multidataset/gmu_sentences"
RATE = 16000


def manifest_items(role: str) -> list[rt.Item]:
    with (REPO / "data/manifests/multi_dataset/unified_manifest.csv").open(encoding="utf-8") as s:
        return [
            rt.Item(r["utterance_id"], role, r["speaker_id"], r["audio_path"], [], 0.0)
            for r in csv.DictReader(s)
            if r["split_role"] == role
        ]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--sets", default="gmu,so762_test,buckeye_test")
    p.add_argument("--check", type=int, default=0)
    p.add_argument("--device", default="cpu", help="cpu or cuda (float32 either way)")
    p.add_argument("--std900", type=Path, default=REPO / ".tmp/tier2/ws1/std900",
                   help="l2arctic_6spk_masked.py prepare output (set l2arctic_6spk_std900)")
    args = p.parse_args()
    repo, revision, weights_sha = PRETRAINED["espeak"]
    snapshot = Path(snapshot_download(repo, revision=revision, local_files_only=True))
    assert sha256(snapshot / "pytorch_model.bin") == weights_sha, "pretrained weights differ"
    model = rt.build_model(snapshot, rt.RawTrainingConfig())
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    model.to(args.device)
    torch.set_grad_enabled(False)
    ckpt_sha = sha256(args.ckpt)
    pinned = json.loads((args.ckpt.parent / "checkpoints_sha256.json").read_text(encoding="utf-8"))
    assert pinned[args.ckpt.name] == ckpt_sha, "checkpoint differs from the Colab record"
    out = args.ckpt.parent / "export" / f"epoch_{int(args.ckpt.stem.split('_')[1]):02d}"
    log = {"checkpoint": str(args.ckpt), "checkpoint_sha256": ckpt_sha, "sets": {}}

    if args.check:
        diffs = []
        with np.load(out / "epadb_dev.npz") as ref:
            dev = [i for i in manifest_items("m4_calibration_dev") if i.sample_id in ref.files]
            items = dev[: args.check]
            for item, lp in rt.log_probs_of(model, items, args.device, False):
                r = ref[item.sample_id].astype(np.float32)
                assert r.shape == lp.shape, (item.sample_id, r.shape, lp.shape)
                diffs.append(
                    {
                        "max_abs_prob_diff": float(np.abs(np.exp(r) - np.exp(lp)).max()),
                        "argmax_agreement": float((r.argmax(1) == lp.argmax(1)).mean()),
                    }
                )
        log["check_vs_colab_epadb_dev"] = {
            "n": len(diffs),
            "max_abs_prob_diff": max(d["max_abs_prob_diff"] for d in diffs),
            "min_argmax_agreement": min(d["argmax_agreement"] for d in diffs),
        }
        print(log["check_vs_colab_epadb_dev"], flush=True)

    for name in filter(None, args.sets.split(",")):
        t0 = time.time()
        arrays: dict[str, np.ndarray] = {}
        if name == "gmu":
            plan = json.loads((GMU / "segmentation.json").read_text(encoding="utf-8"))
            for sid, entry in plan.items():
                clips = [
                    rt.Item(c["clip"], name, "", str(GMU / "wav" / f"{c['clip']}.wav"), [], 0.0)
                    for c in entry["clips"]
                ]
                lps, starts = [], []
                for (_item, lp), c in zip(
                    rt.log_probs_of(model, clips, args.device, False), entry["clips"], strict=True
                ):
                    lps.append(lp)
                    starts.append(c["start_sample"] / RATE + 0.02 * np.arange(len(lp)))
                arrays[sid] = np.concatenate(lps).astype(np.float16)
                arrays[f"{sid}__start"] = np.concatenate(starts)
        elif name == "l2arctic_6spk_std900":
            with (args.std900 / "masked_manifest.csv").open(encoding="utf-8") as s:
                items = [rt.Item(r["sample_id"], name, r["speaker_id"], r["audio_path"], [], 0.0)
                         for r in csv.DictReader(s)]  # fmt: skip
            for item, lp in rt.log_probs_of(model, items, args.device, False):
                arrays[item.sample_id] = lp.astype(np.float16)
        else:
            for item, lp in rt.log_probs_of(model, manifest_items(ROLES[name]), args.device, False):
                arrays[item.sample_id] = lp.astype(np.float16)
        np.savez_compressed(out / f"{name}.npz", **arrays)  # type: ignore[arg-type]
        log["sets"][name] = {
            "n": sum(not k.endswith("__start") for k in arrays),
            "seconds": round(time.time() - t0),
            "npz_sha256": hashlib.sha256((out / f"{name}.npz").read_bytes()).hexdigest(),
        }
        print(name, log["sets"][name], flush=True)
    log.update(
        device=f"{args.device} (float32)",
        torch=torch.__version__,
        pretrained={"repo": repo, "revision": revision, "weights_sha256": weights_sha},
    )
    (out / "local_export.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
