"""Sinh colab_hanu_full_finetune.ipynb (sửa nội dung ở đây, không sửa tay file .ipynb).

    ASA_DIR=<clone ASA> python build_notebook.py

Trước khi ghi: SHA-256 checkpoint trong ft_model khớp ../drive_manifest.json, đúng 6 ô code, mọi ô
compile được, notebook hợp lệ theo nbformat, không có đường dẫn Windows trong notebook và ft_*.py.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import ft_model as fm
import nbformat
from fullft_common import ASA_COMMIT

HERE = Path(__file__).resolve().parent
OUT = HERE / "colab_hanu_full_finetune.ipynb"

CELLS: list[tuple[str, str]] = [
("md", """# Thí nghiệm 07: FULL fine-tune trên HANU bằng nhãn giả đã lọc `uncertain`

| Cấu hình | Học gì | Dữ liệu |
|---|---|---|
| **A** Baseline (luôn chạy) | DirectMDHead trên encoder `zero_vn_6spk` đóng băng | Nhãn thật (L2-ARCTIC không có người Việt + EpaDB) |
| **B** Naive Full-FT | Mọi tham số trừ CNN | Nhãn thật + 0,25 × mọi nhãn giả HANU |
| **C** Uncertain-Filtered Full-FT | Như B | Nhãn thật + 0,25 × nhãn giả đã lọc |
| **D** Head-Only | Chỉ DirectMDHead (0,54 M) | Như C |
| **L** Labelled-only Full-FT | Như B | Chỉ nhãn thật (đối chứng: C − L là phần do HANU) |

**Lần chạy 2.** Lần 1 chọn epoch bằng nhãn giả đã lọc; cách đó bất lợi cho B, cả 3 seed của B quay về A. Lần này B, C, D, L đều lấy **epoch cuối**. Teacher, A và những lượt của lần 1 vốn đã lấy epoch cuối được dùng lại từ Drive. Kết quả mới nằm trong `runs_last/`, `exports_last/`; kết quả lần 1 không bị ghi đè.

- HANU **không có nhãn âm vị do người gán**. Transcript chỉ cho biết câu mẫu, không được dùng làm nhãn đúng.
- Nhãn giả chỉ đi vào loss đúng/sai (BCE), **không bao giờ** vào CTC.
- Teacher không học trên người nói tiếng Việt nào và không học trên người nói test nào. HANU-Test không tham gia huấn luyện.

**Cách chạy:** Runtime → Change runtime type → GPU → sửa Ô 1 nếu cần → *Run All*. Bị ngắt thì *Run All* lại: phần đã xong nằm trên Drive và được bỏ qua.

**Cần có trên Drive:**
- Trong `DRIVE_ROOT`: `hanu_full_splits_pack.tar.gz`, `hanu_full_code.tar.gz`, `SHA256SUMS.txt`.
- 3 checkpoint `zero_vn_6spk` (`MyDrive/ASA_Paper1_Tier2/runs/espeak6spk_seed_*/`). Thiếu thì Ô 2 in rõ file nào."""),
("md", """## Ô 1. Cấu hình (ô duy nhất cần sửa)

Giữ nguyên `MAX_EPOCHS = 5` thì mới dùng lại được kết quả của lần chạy 1.

Mỗi bước tối ưu luôn gồm khoảng 64 giây nhãn thật + 64 giây HANU. GPU chỉ quyết định bước đó được chia thành bao nhiêu micro-batch. Hết VRAM thì code tự giảm nửa micro-batch và làm lại bước."""),
("code", """DRIVE_ROOT = "/content/drive/MyDrive/icisn2027-asa/doan-tuan-phong/07-hanu-full-ft"
RUN_CONFIGS = ["B", "C", "D", "L"]  # A luôn chạy
SEEDS = [42, 52, 62]
MAX_EPOCHS = 5

# ---- từ đây trở xuống không cần sửa: chọn theo GPU ----
import shutil, subprocess, sys
assert sys.version_info >= (3, 12), "Repo ASA cần Python >= 3.12: Runtime -> Change runtime type -> Runtime version mới nhất"
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip() if shutil.which("nvidia-smi") else ""
assert gpu, "Không có GPU: Runtime -> Change runtime type -> T4 GPU"
GPU_NAME, VRAM_GB = gpu.split(",")[0], int(gpu.split(",")[1].split()[0]) / 1024
MICRO = 64 if VRAM_GB >= 20 else 32 if VRAM_GB >= 14 else 16
PROFILE = {
    "micro_seconds": MICRO,                # giây audio mỗi micro-batch
    "checkpointing": VRAM_GB < 35,         # A100 đủ VRAM nên tắt để nhanh hơn
    "dtype": "float16" if any(n in GPU_NAME for n in ("T4", "P100", "V100")) else "bfloat16",
}
print(f"{GPU_NAME}, {VRAM_GB:.0f} GB -> {PROFILE}, cộng dồn gradient khoảng {128 // MICRO} micro-batch mỗi bước")"""),
("md", """## Ô 2. Drive, dữ liệu, code, thư viện, checkpoint

Kiểm tra SHA-256 của mọi thứ tải về. Không đổi torch của Colab."""),
("code", """import hashlib, os, tarfile
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
DRIVE = Path(DRIVE_ROOT)

def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

PACK_TAR, CODE_TAR, SUMS = (DRIVE / n for n in ("hanu_full_splits_pack.tar.gz", "hanu_full_code.tar.gz", "SHA256SUMS.txt"))
missing = [str(p) for p in (PACK_TAR, CODE_TAR, SUMS) if not p.is_file()]
assert not missing, "Thiếu trên Drive (kiểm tra DRIVE_ROOT ở Ô 1):\\n" + "\\n".join(missing)
expected = {n.strip().lstrip("*"): s for s, n in (l.split(maxsplit=1) for l in SUMS.read_text().splitlines() if l.strip())}
for tar, dest in ((PACK_TAR, Path("/content/hanu_data")), (CODE_TAR, Path("/content/hanu_code"))):
    digest, done = sha256(tar), dest / "EXTRACTED"
    assert digest == expected[tar.name], f"{tar.name} sai SHA-256: tải lên chưa xong, hoặc SHA256SUMS.txt là bản cũ"
    if not (done.is_file() and done.read_text() == digest):
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        with tarfile.open(tar) as t:
            t.extractall(dest, filter="data")
        done.write_text(digest)
PACK, CODE = Path("/content/hanu_data/hanu_pack"), Path("/content/hanu_code/code")

ASA_COMMIT = "@ASA_COMMIT@"
ASA = Path("/content/ASA")
if not (ASA / ".git").is_dir():
    subprocess.run(["git", "clone", "-q", "-b", "feat/v3-encoder-finetune-and-insertion",
                    "https://github.com/phongisnoob/ASA.git", str(ASA)], check=True)
subprocess.run(["git", "-C", str(ASA), "checkout", "-q", ASA_COMMIT], check=True)
os.environ["ASA_DIR"] = str(ASA)

from importlib.metadata import version
torch_before = version("torch")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "soundfile", "pyarrow", "scipy", "PyYAML"], check=True)
assert version("torch") == torch_before, "pip đã đổi torch: Runtime -> Disconnect and delete runtime rồi chạy lại"

for m in [m for m in sys.modules if m.startswith(("ft_", "fullft_"))]:
    del sys.modules[m]  # chạy lại ô này sau khi thay gói code thì phải nạp bản mới
sys.path.insert(0, str(CODE))
import ft_model, ft_run
from huggingface_hub import snapshot_download
XLSR = Path(snapshot_download(ft_model.XLSR_REPO, revision=ft_model.XLSR_REVISION, local_dir="/content/xlsr",
                              allow_patterns=["config.json", "preprocessor_config.json", "pytorch_model.bin"]))
assert sha256(XLSR / "pytorch_model.bin") == ft_model.XLSR_BIN_SHA256, "XLS-R sai SHA-256"

MY = Path("/content/drive/MyDrive")
ZERO, absent = {}, []
for seed, (epoch, digest) in ft_model.ZERO_VN.items():
    name = f"espeak6spk_seed_{seed}/epoch_{epoch:02d}.pt"
    places = [MY / "ASA_Paper1_Tier2/runs" / name, MY / "icisn2027-asa/doan-tuan-phong/01-l2arctic-6spk-benchmark/zero_vn_6spk" / name]
    src = next((p for p in places if p.is_file()), None)
    if src is None:
        absent.append(f"  {places[0]}\\n    sha256 {digest}")
        continue
    ZERO[seed] = Path("/content/zero_vn") / name
    if not (ZERO[seed].is_file() and sha256(ZERO[seed]) == digest):
        ZERO[seed].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, ZERO[seed])
        assert sha256(ZERO[seed]) == digest, f"{src}: sai SHA-256"
assert not absent, "Thiếu checkpoint zero_vn_6spk trên Drive. Đặt các file sau rồi chạy lại ô này:\\n" + "\\n".join(absent)

run = ft_run.Run(PACK, XLSR, ZERO, DRIVE, expected[PACK_TAR.name], RUN_CONFIGS, SEEDS, MAX_EPOCHS, PROFILE)"""),
("md", """## Ô 3. Nấc 1: teacher và nhãn giả

1. Kiểm tra alignment có sẵn trong gói (MFA đã chạy ở local, Colab không chạy lại).
2. Train hai teacher nhỏ trên đặc trưng tầng 18 của XLS-R đóng băng, 3 seed; điểm out-of-fold theo người nói → M4 → `p_error`.
3. Chấm HANU-Train và HANU-Cal. Nhãn giả đã lọc: đúng nếu cả hai teacher `p_error ≤ 0,05`, lỗi nếu cả hai `≥ 0,50`, và không teacher nào `uncertain`.

> Ngưỡng lỗi ban đầu là 0,90. Thử trên dữ liệu thật, `p_error` của Dual-Path không vượt 0,59 nên mức đó không giữ được âm vị lỗi nào. Mức 0,50 được chọn trên validation có nhãn người (86% nhãn "lỗi" đúng), không dùng tập test.

Ô này **dừng với thông báo rõ** nếu sau khi lọc gần như không còn âm vị lỗi nào."""),
("code", "run.stage1()"),
("md", """## Ô 4. Nấc 2: train A rồi các cấu hình trong `RUN_CONFIGS`

Mỗi epoch = mọi câu nhãn thật + một mẫu HANU-Train mới có cùng số giây. Mọi cấu hình lấy epoch cuối, không chọn theo số liệu nào. Loss trên HANU-Cal, ROC-AUC và PER trên validation chỉ để theo dõi; epoch 0 là chính A.

Checkpoint epoch cuối (fp16) và `training_curves.csv` được chép lên Drive sau mỗi (cấu hình, seed)."""),
("code", "run.stage2()"),
("md", """## Ô 5. Nấc 3: xuất điểm và đo chi phí

Suy luận float32, từng câu một, chế độ `eval()`, trên 4 tập nhãn thật, 2 tập calibration và HANU-Test. Chi phí: ms cho audio 3 s và 10 s, VRAM đỉnh, trung bình 10 lần sau 1 lần khởi động."""),
("code", "run.stage3()"),
("md", """## Ô 6. Đóng gói

Tạo `DRIVE_ROOT/outputs/hanu_finetuned_outputs_last_epoch.zip`. Tải file này về máy rồi chạy `run_post_colab.py --zip <file>`. Checkpoint không nằm trong zip; `best_checkpoints.json` ghi đường dẫn trên Drive và SHA-256."""),
("code", """zip_path = run.package()
print("Tải file này về máy:", zip_path)"""),
]  # fmt: skip


def build() -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook(metadata={
        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"}})  # fmt: skip
    for i, (kind, text) in enumerate(CELLS):
        new = nbformat.v4.new_markdown_cell if kind == "md" else nbformat.v4.new_code_cell
        nb.cells.append(new(text.replace("@ASA_COMMIT@", ASA_COMMIT), id=f"fullft-{i:02d}"))
    return nb




def main() -> None:
    manifest = json.loads((HERE.parent / "drive_manifest.json").read_text(encoding="utf-8"))
    sha = {f["path"]: f["sha256"] for f in manifest["files"]}
    for seed, (epoch, digest) in fm.ZERO_VN.items():
        name = f"zero_vn_6spk/espeak6spk_seed_{seed}/epoch_{epoch:02d}.pt"
        assert sha[f"01-l2arctic-6spk-benchmark/{name}"] == digest
    nb = build()
    nbformat.validate(nb)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    assert len(code) == 6
    for i, source in enumerate(code, 1):
        compile(source, f"ô {i}", "exec")
    texts = [c.source for c in nb.cells] + [f.read_text(encoding="utf-8") for f in HERE.glob("ft_*.py")]
    assert not any(re.search(r"\b[A-Za-z]:[\\/](?![\\/])", t) for t in texts), "có đường dẫn Windows"
    OUT.write_text(nbformat.writes(nb) + "\n", encoding="utf-8", newline="\n")
    print(f"đã ghi {OUT.name}: {len(nb.cells)} ô, {len(code)} ô code")


if __name__ == "__main__":
    main()
