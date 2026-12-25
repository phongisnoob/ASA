"""Kiểm thử trên CPU với wav2vec2 tí hon ngẫu nhiên (3 tầng). KHÔNG train XLS-R thật.

    ASA_DIR=<clone ASA> python smoke_ft.py --mini <thư mục có hanu_full_splits_pack.tar.gz> --out DIR

1. Chạy đủ 6 ô code của notebook với /content, Drive, GPU, pip, git được giả lập. Hằng số được đổi
   trong bản sao của gói code (SHA-256, tầng, ngưỡng nhãn giả), code trong repo không đổi.
2. Chạy lại để kiểm tra resume, rồi các kiểm tra đơn vị.
Mọi số trong zip là SYNTHETIC (run_meta.synthetic = true).
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tarfile
import types
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LAYER = 2


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def tiny_world(mini: Path, root: Path) -> Path:
    """Drive giả: gói dữ liệu mini, gói code đã đổi hằng số, XLS-R và Zero-VN tí hon."""
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC, Wav2Vec2Model

    drive = root / "content/drive/MyDrive/icisn2027-asa/doan-tuan-phong/07-hanu-full-ft"
    drive.mkdir(parents=True)
    xlsr = root / "tiny_xlsr"
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=3, num_attention_heads=2,
                         intermediate_size=64, conv_dim=(16,) * 7, num_conv_pos_embeddings=16,
                         num_conv_pos_embedding_groups=2, do_stable_layer_norm=True,
                         feat_extract_norm="layer", conv_bias=True, vocab_size=40)  # fmt: skip
    torch.manual_seed(0)
    Wav2Vec2Model(cfg).save_pretrained(xlsr, safe_serialization=False)
    text = (HERE / "ft_model.py").read_text(encoding="utf-8")
    text = re.sub(r'XLSR_BIN_SHA256 = "\w+"', f'XLSR_BIN_SHA256 = "{sha256(xlsr / "pytorch_model.bin")}"', text)
    text = text.replace('"layer": MDD_LAYER', f'"layer": {LAYER}')
    text = text.replace('"head_epochs": 8', '"head_epochs": 2').replace('"ctc_epochs": 12', '"ctc_epochs": 1')
    for seed, epoch in ((42, 11), (52, 13), (62, 12)):
        torch.manual_seed(seed)
        pt = root / f"content/drive/MyDrive/ASA_Paper1_Tier2/runs/espeak6spk_seed_{seed}/epoch_{epoch}.pt"
        pt.parent.mkdir(parents=True)
        torch.save({k: v.half() for k, v in Wav2Vec2ForCTC(cfg).state_dict().items()}, pt)
        text = re.sub(rf'{seed}: \({epoch}, "\w+"\)', f'{seed}: ({epoch}, "{sha256(pt)}")', text)
    # Teacher ngẫu nhiên không bao giờ tự tin, nên nới ngưỡng để nhánh nhãn giả vẫn được chạy.
    common = (HERE / "fullft_common.py").read_text(encoding="utf-8")
    common = common.replace("P_CORRECT, P_ERROR, LAMBDA_U = 0.05, 0.50, 0.25",
                            "P_CORRECT, P_ERROR, LAMBDA_U = 0.12, 0.12, 0.25")  # fmt: skip
    files = {"ft_model.py": text, "fullft_common.py": common}
    with tarfile.open(drive / "hanu_full_code.tar.gz", "w:gz") as tar:
        for f in [*HERE.glob("ft_*.py"), HERE / "fullft_common.py"]:
            data = files.get(f.name, f.read_text(encoding="utf-8")).encode()
            info = tarfile.TarInfo(f"code/{f.name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    shutil.copy(mini / "hanu_full_splits_pack.tar.gz", drive)
    (drive / "SHA256SUMS.txt").write_text("".join(
        f"{sha256(f)}  {f.name}\n" for f in sorted(drive.glob("*.tar.gz"))))  # fmt: skip
    return drive


def run_notebook(root: Path, asa: Path) -> dict:
    """Chạy đúng mã trong file .ipynb; chỉ đổi gốc /content, đường dẫn ASA và rút số epoch."""
    real_run, real_which = subprocess.run, shutil.which

    def fake_run(cmd, *a, **k):
        if cmd[0] == "nvidia-smi":
            return types.SimpleNamespace(stdout="Tesla T4, 15360 MiB\n", returncode=0)
        if cmd[0] == "git" or "pip" in cmd:
            print("[giả lập]", *cmd[:7])
            return types.SimpleNamespace(stdout="", returncode=0)
        return real_run(cmd, *a, **k)

    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda p: None)
    import huggingface_hub

    real_snapshot = huggingface_hub.snapshot_download
    sys.modules["google.colab"] = colab
    subprocess.run, shutil.which = fake_run, lambda n, *a, **k: "x" if n == "nvidia-smi" else real_which(n)
    huggingface_hub.snapshot_download = lambda *a, **k: str(root / "tiny_xlsr")
    nb = nbformat.read(HERE / "colab_hanu_full_finetune.ipynb", 4)
    ns: dict = {}
    try:
        for i, c in enumerate((c for c in nb.cells if c.cell_type == "code"), 1):
            s = (c.source.replace('"/content/ASA"', repr(asa.as_posix()))
                 .replace('"/content', f'"{(root / "content").as_posix()}')
                 .replace("MAX_EPOCHS = 5", "MAX_EPOCHS = 2").replace("run.stage3()", "run.stage3(repeats=1)")
                 )  # fmt: skip
            print(f"--- ô {i}", flush=True)
            exec(compile(s, f"ô {i}", "exec"), ns)
    finally:
        subprocess.run, shutil.which = real_run, real_which
        huggingface_hub.snapshot_download = real_snapshot
    return ns


def check_zip(path: Path) -> None:
    import pyarrow.parquet as pq
    from fullft_common import (
        COMPUTE_FIELDS,
        CURVE_FIELDS,
        DECODE_FIELDS,
        EVAL_SETS,
        SCORE_FIELDS,
        TEACHER_FIELDS,
    )

    with zipfile.ZipFile(path) as z:
        assert set(z.namelist()) == {
            "run_meta.json", "hanu_teacher_scores.parquet", "teacher_calibration.json", "scores.parquet",
            "decodes.parquet", "training_curves.csv", "compute_colab.csv", "best_checkpoints.json",
            "utterances.csv", "phones.csv", "refs.json", "splits.json"}, z.namelist()  # fmt: skip
        read = lambda n: pq.read_table(io.BytesIO(z.read(n)))  # noqa: E731
        t, s, d = (read(n) for n in ("hanu_teacher_scores.parquet", "scores.parquet", "decodes.parquet"))
        meta = json.loads(z.read("run_meta.json"))
        header = lambda n: tuple(z.read(n).decode().splitlines()[0].split(","))  # noqa: E731
        assert header("training_curves.csv") == CURVE_FIELDS and header("compute_colab.csv") == COMPUTE_FIELDS
        phones = z.read("phones.csv").decode("utf-8").count("\n") - 1
        best = json.loads(z.read("best_checkpoints.json"))
    assert meta["synthetic"] is True and not meta["missing_units"]
    assert tuple(t.column_names) == TEACHER_FIELDS and tuple(s.column_names) == SCORE_FIELDS
    assert tuple(d.column_names) == DECODE_FIELDS and len(best) == 15
    assert set(t["set"].to_pylist()) == {"hanu_train", "hanu_cal"}
    assert set(s["set"].to_pylist()) == {*EVAL_SETS, "l2arctic_6spk_cal", "epadb_dev", "hanu_test"}
    logits = s["logit"].to_numpy()
    assert np.isfinite(logits).all() and logits.std() > 0
    keys = list(zip(*(s[c].to_pylist() for c in ("config", "seed", "set", "sample_id", "phone_index")),
                    strict=True))  # fmt: skip
    assert len(keys) == len(set(keys))
    print(f"zip đúng CONTRACT: {len(s)} điểm, {len(d)} chuỗi, {len(t)} hàng teacher ({phones} âm vị trong gói)")


def unit_checks(run) -> None:
    import ft_model as fm
    import ft_run
    import ft_teacher as ft

    # nhãn giả: ví dụ tính tay (ngưỡng 0,05 / 0,90)
    ft.P_CORRECT, ft.P_ERROR = 0.05, 0.90
    naive, filt = ft.pseudo_labels(np.array([.01, .95, .04, .95, .95, .60, np.nan, .05]),
                                   np.array([.05, .90, .06, .80, .99, .39, .95, .04]),
                                   [0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1])  # fmt: skip
    assert naive.tolist() == [0, 1, 0, 1, 1, 0, 1, 0]
    assert np.array_equal(filt, [0, 1] + [np.nan] * 6, equal_nan=True), filt

    data, hp = run.data, run.hp

    def zero():
        torch.manual_seed(0)  # cùng một DirectMDHead khởi tạo mỗi lần gọi
        return fm.Student(run.zero_vn(42))

    def blocked(call, why: str) -> None:
        try:
            call()
        except AssertionError as exc:
            assert why in str(exc), f"bị chặn vì lý do khác: {exc!r}"
        else:
            raise SystemExit(f"không chặn được: {why}")

    train, hanu = data["labelled_train"], data["hanu_train"]
    y = run.y["filtered"]

    # câu nhãn thật không có alignment vẫn vào CTC, và cho 0 điểm MDD
    bare = copy.copy(train[0])
    bare.index, bare.phone, bare.word = bare.index[:0], [], []
    bare.start, bare.end, bare.y = bare.start[:0], bare.end[:0], bare.y[:0]
    st = zero()
    bce, ctc = fm.batch_loss(st, [bare, train[1]], {bare.sample_id: bare.y, train[1].sample_id: train[1].y},
                             1.0, hp, None, None)  # fmt: skip
    assert float(ctc) > 0 and np.isfinite(float(bce))
    assert all(len(fm.mdd_scores(st.mdd, u, z)) == 0 for u, z, _ in fm.features(st, [bare], hp, None, 0))

    # rò rỉ: mọi hàm học từ chối tập khác, và từ chối người nói Test đội lốt tập train
    z0 = {u.sample_id: z for u, z, _ in fm.features(zero(), train + data["hanu_test"], hp, None, 0)}
    fake = [copy.copy(u) for u in data["hanu_test"]]
    for u in fake:
        u.set = "hanu_train"
    for bad in (data["hanu_test"], data["eval_600"], data["hanu_cal"], fake):
        broken = {**data, "hanu_train": bad}
        y_bad = {**y, **{u.sample_id: np.zeros(len(u.phone), np.float32) for u in bad}}
        for call in (lambda: fm.guard(bad, data), lambda: fm.fit_mdd(bad, z0, 0, hp, "cpu", data),
                     lambda: ft.fit_ctc_head(bad, train, {}, 0, hp, data),
                     lambda: fm.finetune(zero(), True, broken, y_bad, 1, 0, hp, run.profile, 0.25)):  # fmt: skip
            blocked(call, "không được dùng để học" if bad is not fake else "trong tập chọn/đánh giá")

    # chế độ eval: chấm hai lần cho kết quả giống hệt; đệm trong batch không đổi kết quả đáng kể
    st = run.student("C", 42)
    st.train()
    one, two = ([(fm.mdd_scores(st.mdd, u, z), h) for u, z, h in fm.features(st, train, hp, None, 0)]
                for _ in range(2))  # fmt: skip
    assert all(np.array_equal(a[0], b[0]) and a[1] == b[1] for a, b in zip(one, two, strict=True))
    assert not st.training
    batched = {u.sample_id: z for u, z, _ in fm.features(st, train, hp, None, 32)}
    single = {u.sample_id: z for u, z, _ in fm.features(st, train, hp, None, 0)}
    gap = max(float((batched[k] - v).abs().max()) for k, v in single.items())
    assert gap < 1e-3, gap
    # vector gộp + head_logits == DirectMDHead.forward của ASA
    u = train[0]
    hs, _, _, n = fm.encode(st.ctc.wav2vec2, [u], LAYER, None)
    seg = fm.segments(u, n[0], len(hs[0]), st.ctc.config)
    ref = st.mdd(hs[0], seg, fm.phone_ids(u)).detach().numpy()
    assert np.allclose(ref, fm.mdd_scores(st.mdd, u, single[u.sample_id]), atol=1e-5)
    late = copy.copy(u)
    late.start, late.end = u.start.copy(), u.end.copy()
    late.start[-1], late.end[-1] = u.seconds, u.seconds + 0.01
    assert fm.segments(late, n[0], len(hs[0]), st.ctc.config)[-1].tolist() == [len(hs[0]) - 1, len(hs[0])]

    # gradient: B/C tới mọi tầng encoder, không tới CNN; D chỉ tới head
    for full in (True, False):
        st = zero()
        params = fm.make_trainable(st, full, True)
        st.train(full)
        groups = fm.param_groups(st, hp) if full else fm.param_groups(st, hp)[-1:]
        ids = [id(p) for g in groups for p in g["params"]]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in params}
        bce, ctc = fm.batch_loss(st, train[:3], y, 1.0, hp, None, None if full else
                                 {u.sample_id: (z0[u.sample_id], []) for u in train[:3]})  # fmt: skip
        (bce + ctc).backward()
        for name, p in st.named_parameters():
            cnn = "feature_extractor" in name or "masked_spec" in name
            learn = name.startswith("mdd.") or (full and not cnn)
            assert p.requires_grad == learn, name
            if learn and "layer_logits" not in name and "phone.weight" not in name:
                assert p.grad is not None and p.grad.abs().sum() > 0, name
            assert learn or p.grad is None, name
    lrs = [g["lr"] for g in fm.param_groups(zero(), hp)]
    assert min(lrs) < hp["top_lr"] and lrs[-1] == hp["mdd_lr"]

    # nhãn giả không vào CTC: câu HANU không có ref, loss CTC bằng 0, đầu CTC không nhận gradient
    assert all(u.ref is None for s in ("hanu_train", "hanu_cal", "hanu_test") for u in data[s])
    st = zero()
    fm.make_trainable(st, True, False)
    bce, ctc = fm.batch_loss(st, hanu[:3], run.y["naive"], 1.0, hp, None, None)
    (bce + ctc).backward()
    assert float(ctc) == 0 and st.ctc.lm_head.weight.grad is None and float(bce) > 0
    cheat = copy.copy(hanu[0])
    cheat.ref = [1, 2]
    blocked(lambda: fm.batch_loss(st, [cheat], run.y["naive"], 1.0, hp, None, None), "CTC chỉ nhận")

    # kế hoạch epoch: đủ mọi câu nhãn thật, HANU xấp xỉ cùng số giây, rải vào mọi bước
    many = [copy.copy(u) for u in train for _ in range(40)]
    lots = [copy.copy(u) for u in hanu for _ in range(80)]
    plan = fm.epoch_plan(many, lots, 64.0, random.Random(0))
    r, h = (sum(u.seconds for s in plan for u in s[i]) for i in (0, 1))
    assert sum(len(s[0]) for s in plan) == len(many) and abs(h - r) < 20 and all(s[1] for s in plan)
    f = fm.warmup_cosine(100, 0.1)
    assert f(0) == 0.1 and f(9) == 1 and math.isclose(f(100), 0, abs_tol=1e-9)

    # hết VRAM: micro-batch giảm nửa, bước được làm lại, loss không đổi khi tắt dropout
    real, calls = fm.batch_loss, []

    def flaky(st_, batch, *a, **k):
        calls.append(len(batch))
        if len(calls) == 2:
            raise torch.OutOfMemoryError("giả lập")
        return real(st_, batch, *a, **k)

    def losses(fn, micro):
        st_ = zero()
        for m in st_.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
        for k in ("attention_dropout", "activation_dropout"):
            setattr(st_.ctc.config, k, 0.0)
        for layer in st_.ctc.wav2vec2.encoder.layers:
            layer.attention.dropout = 0.0
        fm.batch_loss = fn
        try:
            return fm.finetune(st_, True, data, run.y["naive"], 1, 0, hp,
                               {**run.profile, "micro_seconds": micro}, 0.25)[1][1]  # fmt: skip
        finally:
            fm.batch_loss = real

    a, b = losses(flaky, 32.0), losses(real, 32.0)
    assert len(calls) > 2 and math.isclose(a["train_loss"], b["train_loss"], rel_tol=1e-3), (a, b)

    # bằng chứng M3 trong RAM cho đúng kết quả của đường ghi file export_m4 -> load_m3
    from asa_m3.export import export_m4
    from asa_m4.adapters.m3_adapter import load_m3

    p = torch.softmax(torch.randn(len(hs[0]), 40, generator=torch.Generator().manual_seed(1)) * 3, -1).numpy()
    s_, e_ = fm.frame_times(n[0], len(p), st.ctc.config)
    paths = export_m4(u.sample_id, u.speaker_id, Path(u.audio_path), 16000, p, s_, e_, ft.bench.M3_INVENTORY,
                      run.tmp, "x", None, None, None)  # fmt: skip
    results = [ft.bench.analyze_loaded(ft.m2_record(u), ev, ft.bench.CFG, ft.bench.INVENTORY)["phone_results"]
               for ev in (load_m3(*paths, ft.bench.CFG, ft.bench.INVENTORY), ft.evidence(u, p, s_, e_))]
    assert json.dumps(results[0]) == json.dumps(results[1])

    # resume: đơn vị xong thì không train lại; đổi một siêu tham số thì phải train lại
    def boom(*a, **k):
        raise SystemExit("đã train lại đơn vị xong")

    keep = run.train_a, run.train_ft, ft_run.ftt.run_teacher
    run.train_a = run.train_ft = ft_run.ftt.run_teacher = boom
    run.stage1()
    run.stage2()
    run.export()
    # lần chạy 1: chỉ dùng lại đơn vị vốn đã lấy epoch cuối; đơn vị khác phải train lại, không ghi đè
    import shutil as sh

    new = run.drive / "runs_last/B/seed_42"
    assert run.folder("B", 42) == new and run.done("B", 42)["epoch"] == run.epochs
    old = run.drive / "runs/B/seed_42"
    sh.copytree(new, old)
    d = json.loads((old / "done.json").read_text(encoding="utf-8"))
    for epoch, want in ((run.epochs, old), (0, new)):
        (old / "done.json").write_text(json.dumps(
            {**d, "epoch": epoch, "key": {**d["key"], "code": ft_run.RUN1_CODE}}), encoding="utf-8")
        assert run.folder("B", 42) == want and ("B", 42) in run.units()
        assert run.exported("B", 42).parts[-3] == ("exports" if want is old else "exports_last")
    sh.rmtree(old)
    run.hp["mdd_lr"] *= 2
    assert not run.units()
    run.hp["mdd_lr"] /= 2
    run.train_a, run.train_ft, ft_run.ftt.run_teacher = keep
    print("kiểm tra đơn vị: đạt")


def main() -> None:
    import os

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mini", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    asa = Path(os.environ["ASA_DIR"]).resolve()
    sys.path[:] = [q for q in sys.path if Path(q or ".").resolve() != HERE]  # chỉ dùng gói code
    a.out = a.out.resolve()
    work = a.out / "world"
    shutil.rmtree(work, ignore_errors=True)
    drive = tiny_world(a.mini, work)
    ns = run_notebook(work, asa)
    assert Path(sys.modules["ft_model"].__file__).is_relative_to(work)
    check_zip(ns["zip_path"])
    unit_checks(ns["run"])
    shutil.copy(drive / "outputs/hanu_finetuned_outputs_last_epoch.zip", a.out / "hanu_finetuned_outputs.zip")
    print("SMOKE PASS (SYNTHETIC):", a.out / "hanu_finetuned_outputs.zip")


if __name__ == "__main__":
    main()
