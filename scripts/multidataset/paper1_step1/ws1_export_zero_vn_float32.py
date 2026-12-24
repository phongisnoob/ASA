"""Export log-prob float32 của 3 checkpoint Zero-VN 6-spk cho benchmark 900 câu (thí nghiệm 01).

Khác export cũ (Colab, fp16 autocast, lưu float16): suy luận float32 và lưu float32 cho MỌI câu
mà score-npz đọc: 1.335 câu của `l2arctic_6spk` (667 câu test có nhãn sạch + người nói
calibration M4) và 238 câu bổ sung `l2arctic_6spk_std900`.

    python ws1_export_zero_vn_float32.py <repo ASA> <RUNS> [--reference <runs fp16>] [--device cuda]

RUNS/espeak6spk_seed_<s>/ chứa epoch_XX.pt và checkpoints_sha256.json; SHA-256 còn được đối chiếu
với zero_vn_6spk_checkpoints_sha256.json. Ghi RUNS/<run>/export/epoch_XX/{*.npz, float32_export.json}.
"""  # noqa: E501

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download

PICKED = {42: 11, 52: 13, 62: 12}  # 662/zero_vn_6spk_selection.json
PINS = (
    Path(__file__).resolve().parents[3]
    / "docs/reports/paper1_tier2/ws1_l2arctic_6spk/zero_vn_6spk_checkpoints_sha256.json"
)


def compare(new: dict, ref_path: Path) -> dict:
    """Độ lệch giữa export float32 và export fp16 cũ trên cùng câu."""
    diff, same, frames = 0.0, 0, 0
    with np.load(ref_path) as ref:
        assert set(ref.files) == set(new), "khác danh sách câu"
        for sid in ref.files:
            a, b = ref[sid].astype(np.float32), new[sid]
            assert a.shape == b.shape, (sid, a.shape, b.shape)
            diff = max(diff, float(np.abs(np.exp(a) - np.exp(b)).max()))
            same += int((a.argmax(1) == b.argmax(1)).sum())
            frames += len(a)
    return {
        "n": len(new),
        "frames": frames,
        "max_abs_prob_diff": diff,
        "argmax_agreement": same / frames,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asa", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    sys.path[:0] = [str(a.asa / "modules/m3/src"), str(a.asa / "scripts/multidataset")]
    from colab_finetune_encoder import PRETRAINED, sha256

    from asa_m3 import raw_training as rt

    pins = json.loads(PINS.read_text(encoding="utf-8"))
    with (a.asa / ".tmp/tier2/ws1/pkg6/export_sets_6spk.csv").open(encoding="utf-8") as s:
        ids = {r["sample_id"] for r in csv.DictReader(s) if r["set"] == "l2arctic_6spk"}
    joint = a.asa / "data/manifests/multi_dataset/training/joint_full_split.csv"
    with joint.open(encoding="utf-8") as s:
        rows = [r for r in csv.DictReader(s) if r["sample_id"] in ids]
    assert len(rows) == len(ids), (len(rows), len(ids))
    with (a.asa / ".tmp/tier2/ws1/std900/masked_manifest.csv").open(encoding="utf-8") as s:
        sets = {"l2arctic_6spk": rows, "l2arctic_6spk_std900": list(csv.DictReader(s))}

    repo, revision, weights_sha = PRETRAINED["espeak"]
    snapshot = Path(snapshot_download(repo, revision=revision, local_files_only=True))
    assert sha256(snapshot / "pytorch_model.bin") == weights_sha
    torch.set_grad_enabled(False)
    model = rt.build_model(snapshot, rt.RawTrainingConfig())
    for seed, epoch in PICKED.items():
        run = a.runs / f"espeak6spk_seed_{seed}"
        ckpt = run / f"epoch_{epoch:02d}.pt"
        sha = sha256(ckpt)
        assert sha == pins[f"{run.name}/{ckpt.name}"], "khác SHA-256 đã ghim"
        assert sha == json.loads((run / "checkpoints_sha256.json").read_text())[ckpt.name]
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
        )
        model.to(a.device)
        assert {q.dtype for q in model.parameters()} == {torch.float32}
        out = run / "export" / f"epoch_{epoch:02d}"
        out.mkdir(parents=True, exist_ok=True)
        log = {
            "checkpoint": f"{run.name}/{ckpt.name}",
            "checkpoint_sha256": sha,
            "device": a.device,
            "gpu": torch.cuda.get_device_name() if a.device == "cuda" else None,
            "inference_dtype": "float32",
            "stored_dtype": "float32",
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "numpy": np.__version__,
            },
            "pretrained": {"repo": repo, "revision": revision, "weights_sha256": weights_sha},
            "sets": {},
        }
        for name, rs in sets.items():
            t0 = time.time()
            items = [
                rt.Item(r["sample_id"], name, r["speaker_id"], r["audio_path"], [], 0.0) for r in rs
            ]
            arrays = {
                i.sample_id: lp.astype(np.float32)
                for i, lp in rt.log_probs_of(model, items, a.device, False)
            }
            assert all(np.isfinite(v).all() for v in arrays.values())
            np.savez_compressed(out / f"{name}.npz", **arrays)
            log["sets"][name] = {
                "n": len(arrays),
                "seconds": round(time.time() - t0),
                "npz_sha256": sha256(out / f"{name}.npz"),
            }
            if a.reference and name == "l2arctic_6spk":
                log["check_vs_colab_fp16"] = compare(
                    arrays, a.reference / run.name / "export" / out.name / f"{name}.npz"
                )
        (out / "float32_export.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        print(
            json.dumps(
                {k: log[k] for k in ("checkpoint", "sets", "check_vs_colab_fp16") if k in log}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
