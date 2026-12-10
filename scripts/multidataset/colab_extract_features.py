"""Colab job: stage XLS-R + audio, then extract layer-18 frozen features.

Caches: EpaDB/GMU, speechocean762 and 20 Vietnamese utterances for the CPU/GPU parity check (v1);
v2 adds Buckeye. Pass the cache names to build as arguments (default: the v1 three); each needs
/content/in/<name>_extract.csv, and its audio in /content/in/wav_*.tar.

Launched detached; progress goes to /content/extract.log.
"""

import hashlib
import json
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REV = "1a640f32ac3e39899438a2931f9924c02f080a54"
BIN_SHA = "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"
SO762_URL = "https://www.openslr.org/resources/101/speechocean762.tar.gz"
IN, DATA, OUT = Path("/content/in"), Path("/content/data"), Path("/content/features")
CKPT = Path("/content/xlsr")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(names):
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=4.40,<5"], check=True
    )
    if not (IN / "m3").exists():
        with tarfile.open(IN / "m3_code.tgz") as code_tar:
            code_tar.extractall(IN)
    sys.path.insert(0, str(IN / "m3" / "src"))
    import transformers

    log(f"transformers {transformers.__version__}")

    from huggingface_hub import snapshot_download

    snapshot_download(
        "facebook/wav2vec2-xls-r-300m",
        revision=REV,
        local_dir=CKPT,
        allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"],
    )
    got = sha(CKPT / "pytorch_model.bin")
    assert got == BIN_SHA, got
    manifest = json.loads((IN / "model_manifest.json").read_text())
    manifest["snapshot_path"] = str(CKPT)
    (CKPT / "model_manifest.json").write_text(json.dumps(manifest, indent=2))
    log("xlsr verified")

    up = DATA / "up"
    up.mkdir(parents=True, exist_ok=True)
    for t in sorted(IN.glob("wav_*.tar")):
        with tarfile.open(t) as tf:
            tf.extractall(up)
    so = DATA / "so762"
    if "so762" in names and not (so / "WAVE").exists():
        tgz = DATA / "speechocean762.tar.gz"
        urllib.request.urlretrieve(SO762_URL, tgz)
        log(f"so762 tar sha {sha(tgz)}")
        with tarfile.open(tgz) as tf:
            tf.extractall(DATA)
        (DATA / "speechocean762").rename(so)
    log("audio staged")

    from asa_m3.audio import AUDIO_PREPROCESSING_FINGERPRINT
    from asa_m3.feature_cache import extract_frozen_features

    for name in names:
        t0 = time.time()
        rep = extract_frozen_features(
            IN / f"{name}_extract.csv",
            CKPT,
            REV,
            OUT / name,
            AUDIO_PREPROCESSING_FINGERPRINT,
            "cuda",
            hidden_state_layer=18,
        )
        log(
            f"{name}: {rep['status']} extracted={rep['extracted']} reused={rep['reused']} "
            f"failed={len(rep['failed'])} {time.time() - t0:.0f}s {rep['failed'][:3]}"
        )
    log("DONE")


if __name__ == "__main__":
    try:
        main(sys.argv[1:] or ["vnparity", "epadb_gmu", "so762"])
    except Exception as exc:
        log(f"FAILED {exc!r}")
        raise
