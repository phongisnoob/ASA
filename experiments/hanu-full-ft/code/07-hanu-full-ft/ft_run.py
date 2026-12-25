"""Điều phối các nấc của thí nghiệm 07-hanu-full-ft và ghi hanu_finetuned_outputs.zip.

Notebook Colab và `smoke_ft.py` cùng gọi lớp `Run`. Mỗi (cấu hình, seed) là một đơn vị, xong thì ghi
lên Drive kèm done.json. Chạy lại sẽ bỏ qua đơn vị có done.json khớp code, gói dữ liệu, teacher và
siêu tham số.

Lần chạy 1 (code RUN1_CODE, thư mục runs/ và exports/) chọn epoch theo loss nhãn giả đã lọc. Lần này B, C,
D, L đều lấy epoch cuối và ghi vào runs_last/, exports_last/. Teacher và A không phụ thuộc cách chọn nên
dùng lại; đơn vị khác của lần 1 chỉ dùng lại khi epoch đã chọn đúng là epoch cuối.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import ft_model as fm
import ft_teacher as ftt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from fullft_common import (
    ASA_COMMIT,
    COMPUTE_FIELDS,
    CONFIGS,
    CURVE_FIELDS,
    DECODE_FIELDS,
    EVAL_SETS,
    SCORE_FIELDS,
    SEEDS,
    TEACHER_FIELDS,
)

EXPORT_SETS = (*EVAL_SETS, "l2arctic_6spk_cal", "epadb_dev", "hanu_test")
MIN_PSEUDO_ERRORS = 100  # ít hơn mức này trên HANU-Train thì C và D gần như không học được gì về lỗi
RUN1_CODE = "a1458e1ad74058b4dbe0bcda430c798ecfb5989e5011b8f64296ea83cc30bae1"
FULL = ("B", "C", "L")  # train cả encoder; A và D dùng chung encoder zero_vn_6spk đóng băng
TYPES = {"seed": pa.int32(), "phone_index": pa.int32(), "logit": pa.float32(), "p_dual": pa.float64(),
         "p_directmd": pa.float64(), "dual_uncertain": pa.int8(), "directmd_uncertain": pa.int8(),
         "pseudo_naive": pa.int8(), "pseudo_filtered": pa.int8()}  # fmt: skip


def table(rows: list[dict], fields: tuple[str, ...]) -> pa.Table:
    return pa.Table.from_pylist(rows, pa.schema([(f, TYPES.get(f, pa.string())) for f in fields]))


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    import csv

    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields, restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def publish(src: Path, dst: Path) -> None:
    """Chép rồi đổi tên, nên ngắt giữa chừng không để lại file hỏng trên Drive."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def code_hash() -> str:
    h = hashlib.sha256()
    here = Path(__file__).parent
    for f in [*sorted(here.glob("ft_*.py")), here / "fullft_common.py"]:
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


class Run:
    def __init__(self, pack: Path, xlsr: Path, zero_vn: dict[int, Path], drive: Path, pack_sha: str,
                 configs: list[str], seeds: list[int], epochs: int, profile: dict):  # fmt: skip
        """`drive`: DRIVE_ROOT. `profile`: micro_seconds, checkpointing, dtype (tên kiểu của torch)."""
        self.pack, self.xlsr, self.zero, self.drive = Path(pack), Path(xlsr), zero_vn, Path(drive)
        self.configs = ["A", *(c for c in CONFIGS if c in configs and c != "A")]
        assert set(configs) <= set(CONFIGS), f"RUN_CONFIGS chỉ nhận {list(CONFIGS)}"
        assert set(seeds) <= set(SEEDS), f"SEEDS chỉ nhận {SEEDS}: mỗi seed cần một checkpoint gốc"
        self.seeds, self.epochs, self.hp = list(seeds), epochs, dict(fm.HP)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gpu = torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"
        self.profile = {**profile, "dtype": getattr(torch, profile["dtype"])
                        if self.device == "cuda" else None}  # fmt: skip
        manifest = json.loads((self.pack / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["asa_commit"] == ASA_COMMIT
        layers = json.loads((self.xlsr / "config.json").read_text())["num_hidden_layers"]
        # Encoder tí hon không bao giờ được coi là kết quả thật.
        self.synthetic = bool(manifest.get("synthetic")) or layers != 24
        self.pack_sha, self.code = pack_sha, code_hash()
        self.data = fm.load_pack(self.pack)
        self.tmp = Path(tempfile.mkdtemp(prefix="ft07_"))
        self.y: dict[str, dict[str, np.ndarray]] = {}
        self._pooled: tuple[int | None, dict] = (None, {})
        print(f"{'SYNTHETIC | ' if self.synthetic else ''}{self.gpu} | cấu hình {self.configs} | "
              f"seed {self.seeds} | câu mỗi tập: "
              f"{ {s: len(u) for s, u in self.data.items()} }")  # fmt: skip

    # ---- đơn vị công việc ----

    def finished(self, folder: Path, key: dict) -> bool:
        f = folder / "done.json"
        return f.is_file() and (json.loads(f.read_text(encoding="utf-8"))["key"]
                                in (key, {**key, "code": RUN1_CODE}))

    def finish(self, folder: Path, key: dict, files: list[Path], **extra) -> None:
        """Chép các file lên Drive; done.json ghi cuối cùng."""
        (folder / "done.json").unlink(missing_ok=True)
        for f in files:
            publish(f, folder / f.name)
        done = self.tmp / "done.json"
        done.write_text(json.dumps({"key": key, **extra}, indent=1), encoding="utf-8")
        publish(done, folder / "done.json")

    def zero_vn(self, seed: int) -> torch.nn.Module:
        return fm.load_zero_vn(self.zero[seed], seed, self.xlsr)

    # ---- Nấc 1 ----

    def stage1(self) -> None:
        """Kiểm tra alignment, train và calibrate teacher, chấm HANU-Train + HANU-Cal."""
        print("alignment trong gói: đạt,", fm.verify_alignments(self.data))
        folder = self.drive / "teacher"
        key = {"code": self.code, "pack": self.pack_sha,
               **{k: self.hp[k] for k in ("layer", "head_epochs", "ctc_epochs", "p_correct", "p_error")}}  # fmt: skip
        if self.finished(folder, key):
            print("teacher: đã có trên Drive, bỏ qua")
        else:
            rows, calib = ftt.run_teacher(self.data, self.xlsr, self.zero_vn, self.hp, self.profile,
                                          self.device, self.synthetic)  # fmt: skip
            files = [self.tmp / "hanu_teacher_scores.parquet", self.tmp / "teacher_calibration.json"]
            pq.write_table(table(rows, TEACHER_FIELDS), files[0])
            files[1].write_text(json.dumps(calib, ensure_ascii=False), encoding="utf-8")
            self.finish(folder, key, files)
        self.load_teacher()

    def load_teacher(self) -> None:
        folder = self.drive / "teacher"
        self.teacher_sha = fm.sha256(folder / "hanu_teacher_scores.parquet")
        calib = json.loads((folder / "teacher_calibration.json").read_text(encoding="utf-8"))
        stats = calib["stats"]
        print("nhãn giả so với nhãn người trên labelled_val:", calib["val_check"])
        for s, v in stats.items():
            print(f"{s}: {v['phones']} âm vị | uncertain {v['uncertain_rate']:.1%} | hai teacher đồng ý "
                  f"{v['teacher_agreement']:.1%} | naive: {v['naive_error']} lỗi | sau lọc: "
                  f"{v['filtered_correct']} đúng, {v['filtered_error']} lỗi")  # fmt: skip
        few = 1 if self.synthetic else MIN_PSEUDO_ERRORS
        n, cal = stats["hanu_train"]["filtered_error"], stats["hanu_cal"]
        if set(self.configs) - {"A"} and (n < few or not cal["filtered_error"]):
            raise RuntimeError(
                f"DỪNG: bộ lọc chỉ giữ {n} âm vị lỗi trên HANU-Train (cần >= {few}) và "
                f"{cal['filtered_error']} trên HANU-Cal (cần >= 1). Fine-tune lúc này chỉ dạy mô hình "
                "nói 'đúng'. Kết quả teacher đã lưu ở " f"{folder}. Không tự nới ngưỡng: báo lại để "
                "quyết định, hoặc đặt RUN_CONFIGS = [] để chỉ chạy A.")  # fmt: skip
        t = pq.read_table(folder / "hanu_teacher_scores.parquet").to_pylist()
        lab: dict[str, dict[str, list]] = {"naive": {}, "filtered": {}}
        for r in t:
            for k, d in lab.items():
                v = r[f"pseudo_{k}"]
                d.setdefault(r["sample_id"], []).append(np.nan if v is None else v)
        real = {u.sample_id: u.y for u in self.data["labelled_train"]}
        cal_y = {u.sample_id: np.array(lab["filtered"].get(u.sample_id, []), np.float32)
                 for u in self.data["hanu_cal"]}  # fmt: skip
        for k, d in lab.items():
            y = {u.sample_id: np.array(d.get(u.sample_id, []), np.float32) for u in self.data["hanu_train"]}
            self.y[k] = {**real, **y, **cal_y}

    # ---- Nấc 2 ----

    def key(self, config: str, seed: int) -> dict:
        return {"config": config, "seed": seed, "code": self.code, "pack": self.pack_sha,
                "teacher": self.teacher_sha, "epochs": self.epochs, "hp": self.hp}  # fmt: skip

    def folder(self, config: str, seed: int) -> Path:
        run1 = self.drive / "runs" / config / f"seed_{seed}"
        if config == "A" or (self.finished(run1, self.key(config, seed)) and json.loads(
                (run1 / "done.json").read_text(encoding="utf-8"))["epoch"] == self.epochs):  # fmt: skip
            return run1
        return self.drive / "runs_last" / config / f"seed_{seed}"

    def exported(self, config: str, seed: int) -> Path:
        run = self.folder(config, seed).relative_to(self.drive)
        return self.drive / run.parts[0].replace("runs", "exports") / Path(*run.parts[1:])

    def pooled(self, seed: int, st: fm.Student, sets: tuple[str, ...]) -> dict:
        """Vector gộp của encoder zero_vn_6spk đóng băng (chỉ giữ một seed trong RAM)."""
        if self._pooled[0] != seed:
            self._pooled = (seed, {})
        cache = self._pooled[1]
        todo = [u for s in sets for u in self.data[s] if u.sample_id not in cache]
        for u, z, hyp in fm.features(st, todo, self.hp, self.profile["dtype"],
                                     self.profile["micro_seconds"]):  # fmt: skip
            cache[u.sample_id] = (z, hyp)
        return cache

    def student(self, config: str, seed: int) -> fm.Student:
        """Student nạp từ checkpoint đã chọn trên Drive, float32."""
        state = torch.load(self.folder(config, seed) / "best.pt", map_location="cpu", weights_only=True)
        ctc = fm.ctc_model(self.xlsr, state["ctc"]) if state["ctc"] else self.zero_vn(seed)
        st = fm.Student(ctc)
        st.mdd.load_state_dict(state["mdd"])
        return st.to(self.device).eval()

    def stage2(self) -> None:
        todo = [(c, s) for s in self.seeds for c in self.configs
                if not self.finished(self.folder(c, s), self.key(c, s))]  # fmt: skip
        need = sum(c in FULL for c, _ in todo) * 0.65
        free = shutil.disk_usage(self.drive).free / 1e9
        print(f"còn {len(todo)} đơn vị phải chạy, cần khoảng {need:.1f} GB trên Drive, trống {free:.1f} GB")
        assert free > need + 0.5, "Drive không đủ chỗ cho checkpoint. Dọn Drive rồi chạy lại ô này."
        for seed in self.seeds:
            for config in self.configs:
                if (config, seed) not in todo:
                    print(f"{config} seed {seed}: đã xong, bỏ qua")
                    continue
                print(f"{config} ({CONFIGS[config]}) seed {seed}", flush=True)
                t0 = time.time()
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                state, curves = (self.train_a if config == "A" else self.train_ft)(config, seed)
                curves = [{"config": config, "seed": seed, **c} for c in curves]
                pt, csv_ = self.tmp / "best.pt", self.tmp / "training_curves.csv"
                torch.save(state, pt)
                write_csv(csv_, curves, CURVE_FIELDS)
                vram = [c["peak_vram_mb"] for c in curves if c.get("peak_vram_mb")]
                self.finish(self.folder(config, seed), self.key(config, seed), [csv_, pt],
                            sha256=fm.sha256(pt), bytes=pt.stat().st_size,
                            epoch=next(c["epoch"] for c in curves if c["picked"]),
                            wall_s=time.time() - t0, peak_vram_mb=max(vram, default=None),
                            gpu=self.gpu, dtype=str(self.profile["dtype"]))  # fmt: skip
                pt.unlink()

    def train_a(self, config: str, seed: int):
        """A: DirectMDHead học trên labelled_train, encoder zero_vn_6spk đóng băng."""
        st = fm.Student(self.zero_vn(seed)).to(self.device)
        cache = self.pooled(seed, st, ("labelled_train", "labelled_val", "hanu_cal"))
        z = {k: v[0] for k, v in cache.items()}
        curves, t = [], [time.time()]

        def log(epoch: int, head, loss: float) -> None:
            st.mdd = head
            ev = fm.evaluate(st, self.y_cal(), self.data["labelled_val"], self.y["filtered"],
                             fm.positive_weight(self.data["labelled_train"]), self.hp, None, 0, cache)
            curves.append({"epoch": epoch, "train_loss": loss, "loss_bce_real": loss, **ev,
                           "picked": int(epoch == self.hp["head_epochs"]),
                           "wall_s": time.time() - t[0], "peak_vram_mb":
                           torch.cuda.max_memory_allocated() / 2**20 if self.device == "cuda" else ""})  # fmt: skip
            t[0] = time.time()

        fm.fit_mdd(self.data["labelled_train"], z, seed, self.hp, self.device, self.data, log)
        return fm.snapshot(st, full=False), curves

    def y_cal(self) -> list[fm.Utt]:
        return [u for u in self.data["hanu_cal"]
                if np.isfinite(self.y["filtered"][u.sample_id]).any()]  # fmt: skip

    def train_ft(self, config: str, seed: int):
        """B/C/L: train mọi thứ trừ CNN. D: chỉ DirectMDHead. Đều bắt đầu từ A cùng seed."""
        full = config in FULL
        st = self.student("A", seed)
        pooled = None
        if not full:
            pooled = self.pooled(seed, st, ("labelled_train", "labelled_val", "hanu_cal", "hanu_train"))
        return fm.finetune(st, full, self.data, self.y["naive" if config == "B" else "filtered"],
                           self.epochs, seed, self.hp, self.profile,
                           0.0 if config == "L" else self.hp["lambda_u"], pooled)  # fmt: skip

    # ---- Nấc 3 ----

    def units(self) -> list[tuple[str, int]]:
        return [(c, s) for c in self.configs for s in self.seeds
                if self.finished(self.folder(c, s), self.key(c, s))]  # fmt: skip

    def done(self, config: str, seed: int) -> dict:
        return json.loads((self.folder(config, seed) / "done.json").read_text(encoding="utf-8"))

    def stage3(self, repeats: int = 10) -> None:
        self.export()
        self.compute(repeats)

    def export(self) -> None:
        """Điểm MDD và chuỗi CTC greedy: float32, từng câu một, eval(). A và D chung một lượt encoder."""
        utts = {u.sample_id: u for s in EXPORT_SETS for u in self.data[s]}
        for seed in self.seeds:
            units = [c for c, s in self.units() if s == seed]
            for group in [[c for c in units if c not in FULL], *([c] for c in units if c in FULL)]:
                key = {c: {"checkpoint": self.done(c, seed)["sha256"], "code": self.code} for c in group}
                out = {c: self.exported(c, seed) for c in group}
                todo = [c for c in group if not self.finished(out[c], key[c])]
                if not todo:
                    continue
                t0 = time.time()
                heads = {c: self.student(c, seed) for c in todo}
                res: dict[str, dict] = {c: {} for c in todo}
                for u, z, hyp in fm.features(heads[todo[0]], list(utts.values()), self.hp, None, 0):
                    for c in todo:
                        res[c][u.sample_id] = (fm.mdd_scores(heads[c].mdd, u, z),
                                               " ".join(fm.I2P[i] for i in hyp))  # fmt: skip
                del heads
                for c in todo:
                    tag = {"config": c, "seed": seed}
                    scores, decodes = [], []
                    for u in (u for s in EXPORT_SETS for u in self.data[s]):
                        row = {**tag, "set": u.set, "sample_id": u.sample_id, "speaker_id": u.speaker_id}
                        logit, hyp = res[c][u.sample_id]
                        decodes.append({**row, "phones": hyp})
                        scores += [{**row, "phone_index": int(i), "phone": p, "logit": float(v)}
                                   for i, p, v in zip(u.index, u.phone, logit, strict=True)]  # fmt: skip
                    files = [self.tmp / "scores.parquet", self.tmp / "decodes.parquet"]
                    pq.write_table(table(scores, SCORE_FIELDS), files[0])
                    pq.write_table(table(decodes, DECODE_FIELDS), files[1])
                    self.finish(out[c], key[c], files)
                print(f"xuất điểm {todo} seed {seed}: {len(utts)} câu, {time.time() - t0:.0f} s", flush=True)

    def compute(self, repeats: int) -> None:
        """Giao thức WS4: batch 1, float32, 1 lần khởi động + `repeats` lần đo, audio ngẫu nhiên."""
        rows, units = [], self.units()
        for config in sorted({c for c, _ in units}):
            if self.device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            st = fm.Student(fm.ctc_model(self.xlsr)).to(self.device)
            trainable = sum(p.numel() for p in fm.make_trainable(st, config in FULL, False))
            st.eval()
            info = [self.done(c, s) for c, s in units if c == config]
            vram = [d["peak_vram_mb"] for d in info if d["peak_vram_mb"]]
            row = {"config": config, "gpu": self.gpu,
                   "params_m": sum(p.numel() for p in st.parameters()) / 1e6,
                   "trainable_m": trainable / 1e6, "train_vram_mb": max(vram, default=""),
                   "train_wall_s": float(np.mean([d["wall_s"] for d in info]))}  # fmt: skip
            for sec in (3, 10):
                x = torch.randn(1, 16000 * sec, device=self.device)
                self.forward(st, x)
                t0 = time.perf_counter()
                for _ in range(repeats):
                    self.forward(st, x)
                row[f"ms_{sec}s"] = 1000 * (time.perf_counter() - t0) / repeats
            row["infer_vram_mb"] = (torch.cuda.max_memory_allocated() / 2**20
                                    if self.device == "cuda" else "")  # fmt: skip
            rows.append(row)
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
            del st
        write_csv(self.tmp / "compute_colab.csv", rows, COMPUTE_FIELDS)
        publish(self.tmp / "compute_colab.csv", self.drive / "exports_last/compute_colab.csv")

    @torch.inference_mode()
    def forward(self, st: fm.Student, x: torch.Tensor) -> None:
        """Một câu, cứ 5 khung là một âm vị (như `ablate_single_encoder.compute`)."""
        out = st.ctc.wav2vec2(x, output_hidden_states=True)
        h = out.hidden_states[self.hp["layer"]][0]
        a = torch.arange(0, len(h), 5, device=h.device)
        st.mdd(h, torch.stack([a, a + 5], 1), torch.zeros(len(a), dtype=torch.long, device=h.device))
        st.ctc.lm_head(out.last_hidden_state)
        if self.device == "cuda":
            torch.cuda.synchronize()

    def package(self) -> Path:
        """Gom mọi đơn vị đã xong thành một zip phẳng; zip của lần chạy 1 giữ nguyên."""
        import transformers

        units = self.units()
        missing = [f"{c}/seed_{s}" for c in self.configs for s in self.seeds if (c, s) not in units]
        curves, best = [], []
        for c, s in units:
            d, f = self.done(c, s), self.folder(c, s)
            curves += fm.read_csv(f / "training_curves.csv")
            best.append({"config": c, "seed": s, "epoch": d["epoch"], "bytes": d["bytes"],
                         "sha256": d["sha256"],
                         "path": (f / "best.pt").relative_to(self.drive).as_posix()})  # fmt: skip
        write_csv(self.tmp / "training_curves.csv", curves, CURVE_FIELDS)
        (self.tmp / "best_checkpoints.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
        for name in ("scores.parquet", "decodes.parquet"):
            parts = [pq.read_table(self.exported(c, s) / name) for c, s in units]
            pq.write_table(pa.concat_tables(parts), self.tmp / name)
        (self.tmp / "run_meta.json").write_text(json.dumps({
            "configs": sorted({c for c, _ in units}), "seeds": sorted({s for _, s in units}),
            "missing_units": missing, "gpu": self.gpu, "dtype": str(self.profile["dtype"]),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__, "numpy": np.__version__},
            "asa_commit": ASA_COMMIT, "pack_sha256": self.pack_sha, "code_sha256": self.code,
            "synthetic": self.synthetic, "epochs": self.epochs, "hp": self.hp,
            "epoch_selection": "last", "reused_run1": [f"{c}/seed_{s}" for c, s in units
                                                       if self.done(c, s)["key"]["code"] == RUN1_CODE],
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }, indent=1), encoding="utf-8")  # fmt: skip
        files = [*(self.tmp / n for n in ("run_meta.json", "training_curves.csv", "scores.parquet",
                                          "decodes.parquet", "best_checkpoints.json")),
                 *(self.drive / "teacher" / n for n in ("hanu_teacher_scores.parquet",
                                                        "teacher_calibration.json")),
                 self.drive / "exports_last/compute_colab.csv",
                 *(self.pack / n for n in ("utterances.csv", "phones.csv", "refs.json",
                                           "splits.json"))]  # fmt: skip
        local = self.tmp / "hanu_finetuned_outputs_last_epoch.zip"
        # file giải nén từ tar tất định có mtime 0 (1970), zip mặc định báo lỗi
        with zipfile.ZipFile(local, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
            for f in files:
                z.write(f, f.name)
        target = self.drive / "outputs" / local.name
        publish(local, target)
        print(f"đã ghi {target} ({target.stat().st_size / 2**20:.1f} MB)")
        if missing:
            print("CHƯA XONG, không có trong zip:", missing)
        return target
