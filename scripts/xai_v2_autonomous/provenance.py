"""Run manifests and write-once run folders.

A run is named by the hash of its manifest `content`: everything that can change a stored number.
`git` (commit, hash of the uncommitted changes) is part of the full fingerprint, but a run may be
resumed from a later commit if the content is the same; every such session is listed.

Modes of a runner, see `add_arguments`:
  --dry-run          print the fingerprint and the amount of work; write nothing
  --validate-inputs  hash every input and list what is missing; write nothing
  --new-run          create the folder; stop if this run exists
  --resume           continue an unfinished run with the same content; stop if there is none
A finished run is sealed with the hash of its records and is never written to again.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / ".tmp/xai_v2_autonomous/runs"
RESULTS = REPO / "results/xai_faithfulness_v2_autonomous"
PROTOCOL = "autonomous-1"
SOURCES = (REPO, REPO / "modules/m3/src", REPO / "modules/m4/src", REPO / "scripts/multidataset")
PACKAGES = ("torch", "transformers", "numpy", "scipy", "scikit-learn", "soundfile")
REQUIRED = ("code", "config", "seeds", "device", "precision", "packages", "encoder", "detectors",
            "thresholds", "audio", "alignments", "labels", "donors", "samples", "split",
            "protocol")  # fmt: skip


def canonical(obj) -> bytes:
    """One byte string per value: sorted keys, UTF-8, "/" in relative paths, no NaN. Absolute paths
    are refused, because they name a machine and not an input."""

    def plain(x):
        if isinstance(x, Mapping):
            if not all(isinstance(k, str) for k in x):
                raise TypeError("Keys must be text")
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, Path):
            if x.is_absolute():
                raise ValueError(f"Absolute path in a manifest: {x}")
            return x.as_posix()
        if isinstance(x, (list, tuple)):
            return [plain(v) for v in x]
        return x

    return json.dumps(plain(obj), sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()  # fmt: skip


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as s:
        while chunk := s.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def text_hash(path: Path) -> str:
    """Of source code; line ends do not count."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def files(paths: Mapping[str, Path]) -> dict[str, str]:
    """{name: hash}. A file that is not there is written down as "MISSING", never left out."""
    if not paths:
        raise ValueError("No files")
    return {k: file_hash(p) if p.is_file() else "MISSING" for k, p in paths.items()}


def missing(content: Mapping) -> list[str]:
    out = []
    for part, v in content.items():
        if isinstance(v, Mapping):
            out += [f"{part}: {k}" for k, h in v.items() if h == "MISSING"]
    return out


# ---- code ----------------------------------------------------------------------------------------


def _module_file(name: str, sources: Iterable[Path]) -> list[Path]:
    """Files that `import name` runs: the module and the packages above it."""
    parts, out = name.split("."), []
    for root in sources:
        for n in range(1, len(parts) + 1):
            base = root.joinpath(*parts[:n])
            out += [p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()]
    return out


def code_closure(entry: Iterable[Path], root: Path = REPO,
                 sources: Iterable[Path] = SOURCES) -> dict[str, str]:  # fmt: skip
    """Hashes of the entry files and of every project file they import, at any depth and also
    inside functions."""
    sources = tuple(sources)
    todo, seen = [p.resolve() for p in entry], {}
    while todo:
        path = todo.pop()
        key = path.relative_to(root.resolve()).as_posix()
        if key in seen:
            continue
        seen[key] = text_hash(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # relative: resolve against the folder of this file
                    base = path.parents[node.level - 1]
                    here = [base / (node.module or "").replace(".", "/")]
                    here += [here[0] / a.name for a in node.names]
                    for h in here:
                        todo += [p.resolve() for p in (h.with_suffix(".py"), h / "__init__.py")
                                 if p.is_file()]  # fmt: skip
                    continue
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            for n in filter(None, names):
                todo += [p.resolve() for p in _module_file(n, sources)]
    return dict(sorted(seen.items()))


def analysis_code(entry: Path, part: str) -> str:
    """One hash of the code behind a result file. The reserved speakers are only summarised by
    committed code."""
    if part == "fresh":
        got = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "scripts"],
                             capture_output=True, check=True).stdout  # fmt: skip
        if got:
            raise SystemExit("Commit the code in scripts/ before summarising the fresh speakers")
    return digest(code_closure([entry]))


def git_state(root: Path = REPO) -> dict:
    """Commit and one hash over all uncommitted changes, untracked files included."""

    def git(*a: str) -> bytes:
        return subprocess.run(["git", "-C", str(root), *a], capture_output=True, check=True).stdout

    status = git("status", "--porcelain=v1", "-uall", "-z")
    h = hashlib.sha256(git("diff", "HEAD", "--binary"))
    for name in sorted(git("ls-files", "-o", "--exclude-standard", "-z").split(b"\0")):
        if name:
            h.update(name + b"\0" + (root / name.decode()).read_bytes())
    return {"commit": git("rev-parse", "HEAD").decode().strip(), "dirty": bool(status),
            "dirty_sha256": h.hexdigest() if status else None}  # fmt: skip


def environment() -> dict:
    """What describes the session but does not name the run."""
    out = {"command": [Path(sys.argv[0]).name, *sys.argv[1:]], "python": platform.python_version(),
           "os": platform.system(), "started": datetime.now(UTC).isoformat(timespec="seconds")}
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            out |= {"gpu": p.name, "gpu_memory_gib": round(p.total_memory / 2**30, 2),
                    "cuda": torch.version.cuda}  # fmt: skip
    except ImportError:
        pass
    return out


def packages() -> dict[str, str]:
    return {p: metadata.version(p) for p in PACKAGES}


# ---- runs ----------------------------------------------------------------------------------------


class Run:
    """One folder: manifest.json, records.jsonl and, when finished, seal.json."""

    def __init__(self, name: str, content: Mapping, runs: Path = RUNS, git: dict | None = None):
        absent = [k for k in REQUIRED if k not in content]
        if absent:
            raise ValueError(f"The manifest does not say: {absent}")
        self.content, self.git = json.loads(canonical(content)), git or git_state()
        self.content_sha256 = digest(self.content)
        self.id = f"{name}-{self.content_sha256[:12]}"
        self.folder = runs / self.id
        self.records = self.folder / "records.jsonl"
        self.data: dict[str, dict] = {}

    @property
    def sealed(self) -> bool:
        return (self.folder / "seal.json").is_file()

    def check(self) -> None:
        if gone := missing(self.content):
            raise SystemExit(f"{len(gone)} inputs are missing, e.g. {gone[:5]}")

    def _session(self) -> dict:
        return {"git": self.git, "fingerprint": digest([self.content_sha256, self.git]),
                **environment()}  # fmt: skip

    def _manifest(self, sessions: list[dict]) -> None:
        text = json.dumps({"id": self.id, "content_sha256": self.content_sha256,
                           "sessions": sessions, "content": self.content},
                          indent=1, ensure_ascii=False)  # fmt: skip
        (self.folder / "manifest.json").write_text(text + "\n", encoding="utf-8", newline="\n")

    def new(self) -> Run:
        self.check()
        self.folder.mkdir(parents=True)  # stops if the run exists
        self._manifest([self._session()])
        self.records.touch()
        return self

    def resume(self) -> Run:
        self.check()
        path = self.folder / "manifest.json"
        if not path.is_file():
            raise SystemExit(f"There is no run {self.id}. An input changed, or use --new-run")
        if self.sealed:
            raise SystemExit(f"{self.id} is finished and stays as it is")
        old = json.loads(path.read_text(encoding="utf-8"))
        if digest(old["content"]) != self.content_sha256:
            raise SystemExit(f"{self.id}: the manifest was edited")
        whole = self.records.read_bytes()
        if whole and not whole.endswith(b"\n"):  # a line cut off by a crash is made again
            self.records.write_bytes(whole[: whole.rfind(b"\n") + 1])
        self._load()
        self._manifest([*old["sessions"], self._session()])
        return self

    def open(self) -> Run:
        """A finished run, for reading. Its records must be the ones that were sealed."""
        if not self.sealed:
            raise SystemExit(f"{self.id} is not finished")
        return self._verify()

    def _verify(self) -> Run:
        seal = json.loads((self.folder / "seal.json").read_text(encoding="utf-8"))
        for name, h in seal["files"].items():
            if file_hash(self.folder / name) != h:
                raise SystemExit(f"{self.id}: {name} changed after the run was finished")
        self._load()
        return self

    def _load(self) -> None:
        for line in self.records.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["key"] in self.data:
                raise SystemExit(f"{self.id}: two records of {r['key']}")
            self.data[r["key"]] = r

    def add(self, key: str, record: dict) -> None:
        if self.sealed:
            raise RuntimeError(f"{self.id} is finished")
        if key in self.data:
            raise ValueError(f"{key} has a record")
        row = {"key": key, **record}
        with self.records.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        self.data[key] = row

    def seal(self, expected: Iterable[str], excluded: Mapping[str, str], notes: dict) -> None:
        """`excluded`: {key: reason}. Every expected key has a record or a reason."""
        want, have = set(expected), set(self.data)
        lost = want - have - set(excluded)
        if lost or have - want or have & set(excluded):
            raise SystemExit(f"{self.id}: {len(lost)} keys without a record or a reason, "
                             f"{len(have - want)} not planned")  # fmt: skip
        names = [p.relative_to(self.folder).as_posix() for p in sorted(self.folder.rglob("*"))
                 if p.is_file() and p.name != "seal.json"]  # fmt: skip
        seal = {"records": len(have), "excluded": dict(sorted(excluded.items())), "notes": notes,
                "files": {n: file_hash(self.folder / n) for n in names},
                "finished": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip
        with (self.folder / "seal.json").open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(seal, indent=1) + "\n")


def open_run(run_id: str, runs: Path = RUNS) -> Run:
    """A finished run by its name, checked against its own manifest and seal."""
    old = json.loads((runs / run_id / "manifest.json").read_text(encoding="utf-8"))
    r = Run(run_id.rsplit("-", 1)[0], old["content"], runs, git=old["sessions"][0]["git"])
    if r.id != run_id:
        raise SystemExit(f"{run_id}: the manifest was edited")
    return r.open()


def add_arguments(a: argparse.ArgumentParser) -> None:
    g = a.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "validate-inputs", "new-run", "resume"):
        g.add_argument(f"--{name}", action="store_true")


def start(run: Run, o: argparse.Namespace, planned: int) -> Run | None:
    """The run to write to, or None if this mode writes nothing."""
    gone = missing(run.content)
    if o.dry_run or o.validate_inputs:
        state = "finished" if run.sealed else "unfinished" if run.folder.exists() else "new"
        print(f"{run.id} ({state}): {planned} records planned, {len(gone)} inputs missing")
        print("\n".join(gone[:50]))
        if gone and o.validate_inputs:
            raise SystemExit(1)
        return None
    return run.new() if o.new_run else run.resume()


def write_once(path: Path, obj) -> None:
    """A result file. The same content may be written again; other content needs another path."""
    text = json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{path} exists with other content; give the new result a new name")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", path.name)
