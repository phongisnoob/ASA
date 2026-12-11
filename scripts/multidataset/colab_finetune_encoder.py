"""Colab entry point for v3 Phase 2 raw-audio CTC fine-tuning (runs on the GPU VM).

    python colab_finetune_encoder.py --init espeak --seed 42 --code /content/code \\
        --wav /content/data/wav --split /content/data/stage1_split.csv \\
        --export /content/data/export_sets.csv --out /content/drive/MyDrive/ASA_V3_Finetune/runs

* Downloads the pinned pretrained snapshot and checks the SHA-256 of its weights.
* `--init espeak`: facebook/wav2vec2-xlsr-53-espeak-cv-ft, CMU-39 head warm-started from the
  mapped IPA rows (M2 eSpeak IPA -> ARPABET table, "standard" single-phone entries).
  `--init xlsr`: facebook/wav2vec2-xls-r-300m, CMU-39 head initialised as HF does.
* Trains on the split's `train` rows and keeps the top-k epochs by dev (`validation`) PER.
* For every kept epoch, exports [frames, 40] float16 log-probabilities of each export set
  (export_sets.csv: set, sample_id, wav file name) to <run>/export/epoch_XX/<set>.npz;
  all benchmark metrics are computed off the VM from these.
* `--warm-start PT` (VN-Adapted Stage 2): load a Zero-VN-Train `epoch_XX.pt` after building the
  model; those weights are also the L2-SP anchor (`l2sp_lambda` in --config-json).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

PRETRAINED = {
    "espeak": (
        "facebook/wav2vec2-xlsr-53-espeak-cv-ft",
        "2c733782da5604684829819a5eb744c193fe9398",
        "04366b6c8d24099ef313cf02f0e58d26f5dddfda16edbfc8eb2c713d94a9f551",
    ),
    "xlsr": (
        "facebook/wav2vec2-xls-r-300m",
        "1a640f32ac3e39899438a2931f9924c02f080a54",
        "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--init", choices=tuple(PRETRAINED), required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--code", type=Path, required=True, help="Folder with asa_m3/ and resources/")
    p.add_argument("--wav", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--smoke", type=int, help="Smoke test: use only N train and N dev utterances")
    p.add_argument("--config-json", default="{}", help="RawTrainingConfig overrides")
    p.add_argument("--warm-start", type=Path, help="Zero-VN-Train epoch_XX.pt (VN-Adapted)")
    p.add_argument("--name", help="Run folder name (default <init>_seed_<seed>)")
    args = p.parse_args()
    sys.path.insert(0, str(args.code))
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    from asa_m3 import raw_training as rt

    repo, revision, weights_sha = PRETRAINED[args.init]
    snapshot = Path(snapshot_download(repo, revision=revision))
    assert sha256(snapshot / "pytorch_model.bin") == weights_sha, "pretrained weights differ"
    config = rt.RawTrainingConfig(seed=args.seed, epochs=args.epochs)
    for k, v in json.loads(args.config_json).items():
        setattr(config, k, v)
    warm = None
    if args.init == "espeak":
        res = args.code / "resources"
        vocab = json.loads((snapshot / "vocab.json").read_text(encoding="utf-8"))
        table = json.loads((res / "espeak_ipa_to_arpabet.json").read_text(encoding="utf-8"))
        assert table["source_revision"] == revision
        p2i = json.loads((res / "phone_to_id.json").read_text(encoding="utf-8"))
        warm = rt.cmu_rows_from_ipa(vocab, table, p2i.get("phone_to_id", p2i))
    run = args.out / (args.name or f"{args.init}_seed_{args.seed}")
    run.mkdir(parents=True, exist_ok=True)
    model = rt.build_model(snapshot, config, warm)
    anchor = None
    if args.warm_start:
        state = torch.load(args.warm_start, map_location="cpu")
        model.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
        )
        anchor = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    train_items = rt.read_split(args.split, "train", args.wav)
    dev_items = rt.read_split(args.split, "validation", args.wav)
    if args.smoke:
        train_items, dev_items = train_items[: args.smoke], dev_items[: args.smoke]
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    provenance = {
        "pretrained": {"repo": repo, "revision": revision, "weights_sha256": weights_sha},
        "init": args.init,
        "warm_head_rows": {str(k): v for k, v in (warm or {}).items()},
        "split_sha256": sha256(args.split),
        "warm_start": {"path": str(args.warm_start), "sha256": sha256(args.warm_start)}
        if args.warm_start
        else None,
        "config": vars(config),
        "n_train": len(train_items),
        "n_dev": len(dev_items),
        "dev_speakers": sorted({i.speaker_id for i in dev_items}),
        "gpu": gpu,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
    }
    (run / "provenance.json").write_text(json.dumps(provenance, indent=1), encoding="utf-8")
    log_file = (run / "train.log").open("a", encoding="utf-8")

    def log(line: str) -> None:
        print(line, flush=True)
        log_file.write(f"{time.strftime('%H:%M:%S')} {line}\n")
        log_file.flush()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary = rt.train(model, train_items, dev_items, config, run, device, anchor, log)
    with args.export.open(encoding="utf-8") as stream:
        export_rows = list(csv.DictReader(stream))
    sets: dict[str, list] = {}
    for r in export_rows:
        sets.setdefault(r["set"], []).append(
            rt.Item(
                r["sample_id"], r["set"], r.get("speaker_id", ""), str(args.wav / r["wav"]), [], 0.0
            )
        )
    for kept in summary["top_k_by_dev_per"]:
        epoch = kept["epoch"]
        state = torch.load(run / f"epoch_{epoch:02d}.pt", map_location="cpu")
        model.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
        )
        model.to(device)
        out = run / "export" / f"epoch_{epoch:02d}"
        out.mkdir(parents=True, exist_ok=True)
        for name, items in sets.items():
            arrays = {
                item.sample_id: lp.astype(np.float16)
                for item, lp in rt.log_probs_of(model, items, device, config.fp16)
            }
            np.savez_compressed(out / f"{name}.npz", **arrays)
            log(f"exported epoch {epoch} {name} {len(arrays)}")
    (run / "checkpoints_sha256.json").write_text(
        json.dumps({f.name: sha256(f) for f in sorted(run.glob("epoch_*.pt"))}, indent=1),
        encoding="utf-8",
    )
    log("RUN_DONE")


if __name__ == "__main__":
    main()
