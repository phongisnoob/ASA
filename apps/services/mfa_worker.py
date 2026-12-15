"""Long-running MFA aligner for the M2 service: loads the acoustic model once per process.

``mfa align`` spends about 30 s per call on start-up work (database, corpus load, worker
processes) even for a 3-second recording. This worker keeps the acoustic model in memory
and repeats the steps of ``mfa align`` for a pretrained speaker-adapted model through kalpy,
the library ``mfa align`` itself uses:

1. MFCCs, CMVN per speaker, first pass with the speaker-independent model (``final.alimdl``);
2. one fMLLR transform per speaker from the first-pass alignments;
3. second pass with ``final.mdl`` on the transformed features, exported as a long TextGrid.

It runs inside the MFA conda environment and serves plain HTTP on 127.0.0.1 only:

* ``GET /health`` -> ``{"ready": true, "mfa_version": ..., "acoustic_model": ...}``
* ``POST /align`` with ``{"corpus_dir", "dictionary", "output_dir", "beam", "retry_beam"}``
  -> ``{"mfa_version", "textgrids": {sample: path}, "failed": {sample: message}}``

Each request has its own thread, so ``/health`` answers at once even while a long recording
is aligned; alignments themselves run one at a time (they share the loaded models).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import threading
import time
import traceback
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from _kalpy.matrix import FloatMatrix
from _kalpy.util import CompressedMatrixWriter, SequentialBaseFloatMatrixReader
from kalpy.aligner import KalpyAligner
from kalpy.data import KaldiMapping
from kalpy.decoder.training_graphs import TrainingGraphCompiler
from kalpy.feat.cmvn import CmvnComputer
from kalpy.feat.fmllr import FmllrComputer
from kalpy.fstext.lexicon import LexiconCompiler
from kalpy.gmm.data import AlignmentArchive, CtmInterval
from kalpy.utterance import Segment
from kalpy.utterance import Utterance as KalpyUtterance
from montreal_forced_aligner._version import version as MFA_VERSION
from montreal_forced_aligner.corpus.classes import FileData
from montreal_forced_aligner.data import (
    BRACKETED_WORD,
    CUTOFF_WORD,
    LAUGHTER_WORD,
    OOV_WORD,
    SIL_WORD,
)
from montreal_forced_aligner.dictionary.mixins import (
    DEFAULT_BRACKETS,
    DEFAULT_CLITIC_MARKERS,
    DEFAULT_COMPOUND_MARKERS,
    DEFAULT_PUNCTUATION,
    DEFAULT_WORD_BREAK_MARKERS,
)
from montreal_forced_aligner.models import AcousticModel
from montreal_forced_aligner.online.alignment import tokenize_utterance_text
from montreal_forced_aligner.textgrid import export_textgrid
from montreal_forced_aligner.tokenization.simple import SimpleTokenizer

log = logging.getLogger("asa.mfa_worker")
# MFA 3.4.3 `mfa align` aligns with acoustic_scale 0.083333 (its kalpy.align log, "Align
# options"); kalpy's own default is 0.1.
ACOUSTIC_SCALE = 0.083333


class _Alignments(AlignmentArchive):
    """In-memory first-pass alignments, read by ``FmllrComputer`` as an alignment archive."""

    def __init__(self, alignments: dict[str, Any]) -> None:  # no archive file
        self._alignments = alignments

    def __getitem__(self, utterance_id: str) -> Any:
        return self._alignments[utterance_id]

    def close(self) -> None:  # nothing to close
        pass


def _stored_mfccs(computer: Any, segment: Segment) -> Any:
    """MFCCs as ``mfa align`` reads them back: lossily compressed into an archive."""
    with tempfile.TemporaryDirectory() as tmp:
        ark = f"ark:{tmp}/feats.ark"
        writer = CompressedMatrixWriter(ark)
        writer.Write("utt", computer.compute_mfccs_for_export(segment, compress=True))
        writer.Close()
        reader = SequentialBaseFloatMatrixReader(ark)
        mfccs = FloatMatrix(reader.Value())  # copy: the reader owns its buffer
        reader.Close()
    return mfccs


def _cleaned_intervals(word_intervals: list[Any], silence_phone: str) -> dict[str, list[Any]]:
    """Word and phone tiers as ``mfa align`` exports them with ``cleanup_textgrids`` on.

    Silence words and phones are dropped, as are zero-length intervals, and a word is joined
    to the previous one when either carries the clitic marker and the gap is under 20 ms.
    """
    clitic = DEFAULT_CLITIC_MARKERS[0]
    words: list[Any] = []
    phones: list[Any] = []
    for word in word_intervals:
        for ph in word.phones:
            if ph.label != silence_phone and ph.end > ph.begin:
                phones.append(CtmInterval(ph.begin, ph.end, ph.label))
        if word.label == SIL_WORD or word.end <= word.begin:
            continue
        if (
            words
            and word.begin - words[-1].end < 0.02
            and (words[-1].label.endswith(clitic) or word.label.startswith(clitic))
        ):
            words[-1] = CtmInterval(words[-1].begin, word.end, words[-1].label + word.label)
        else:
            words.append(CtmInterval(word.begin, word.end, word.label))
    return {"words": words, "phones": phones}


class Aligner:
    def __init__(self, acoustic_model: str) -> None:
        self.name = acoustic_model
        path = Path(acoustic_model)
        self.model = AcousticModel(
            path if path.exists() else AcousticModel.get_pretrained_path(acoustic_model)
        )
        self.parameters = self.model.parameters
        self.frame_shift = round(self.parameters["frame_shift"] / 1000, 4)  # as `mfa align`
        if self.model.language.name != "unknown":
            raise ValueError("the worker supports models without a language tokenizer only")
        if not self.model.meta["features"].get("uses_speaker_adaptation"):
            raise ValueError("the worker reproduces speaker-adapted (two-pass) models only")
        # Reading the GMMs takes ~1.6 s per object, so both are kept for the process lifetime;
        # only the lexicon-dependent parts are rebuilt per request.
        self._aligners: dict[tuple[int, int], KalpyAligner] = {}
        self._fmllr = FmllrComputer(
            self.model.alignment_model_path,
            self.model.model_path,
            [],
            fmllr_update_type="full",
            silence_weight=0.0,
            acoustic_scale=ACOUSTIC_SCALE,
        )

    def _aligner(self, lexicon: LexiconCompiler, beam: int, retry_beam: int) -> KalpyAligner:
        aligner = self._aligners.get((beam, retry_beam))
        if aligner is None or aligner.lexicon_compiler.silence_symbols != lexicon.silence_symbols:
            aligner = KalpyAligner(
                self.model,
                lexicon,
                beam=beam,
                retry_beam=retry_beam,
                acoustic_scale=ACOUSTIC_SCALE,
            )
            self._aligners[(beam, retry_beam)] = aligner
        else:  # same GMM aligners, new transcript lexicon
            aligner.lexicon_compiler = lexicon
            aligner.graph_compiler = TrainingGraphCompiler(
                self.model.model_path, self.model.tree_path, lexicon
            )
        return aligner

    def _lexicon(self, dictionary: Path) -> LexiconCompiler:
        p = self.parameters
        lexicon = LexiconCompiler(
            disambiguation=False,
            silence_probability=p["silence_probability"],
            initial_silence_probability=p["initial_silence_probability"],
            final_silence_correction=p["final_silence_correction"],
            final_non_silence_correction=p["final_non_silence_correction"],
            silence_phone=p["optional_silence_phone"],
            oov_phone=p["oov_phone"],
            position_dependent_phones=p["position_dependent_phones"],
            phones=p["non_silence_phones"],
            ignore_case=True,
        )
        lexicon.load_pronunciations(dictionary)
        lexicon.create_fsts()
        lexicon.clear()
        return lexicon

    def align_corpus(
        self, corpus_dir: Path, dictionary: Path, output_dir: Path, beam: int, retry_beam: int
    ) -> dict[str, Any]:
        lexicon = self._lexicon(dictionary)
        tokenizer = SimpleTokenizer(  # the defaults `mfa align_one` uses
            word_table=lexicon.word_table,
            word_break_markers=DEFAULT_WORD_BREAK_MARKERS,
            punctuation=DEFAULT_PUNCTUATION,
            clitic_markers=DEFAULT_CLITIC_MARKERS,
            compound_markers=DEFAULT_COMPOUND_MARKERS,
            brackets=DEFAULT_BRACKETS,
            laughter_word=LAUGHTER_WORD,
            oov_word=OOV_WORD,
            bracketed_word=BRACKETED_WORD,
            cutoff_word=CUTOFF_WORD,
            ignore_case=True,
        )
        aligner = self._aligner(lexicon, beam, retry_beam)
        self._fmllr.silence_phones = [
            lexicon.phone_table.find(self.parameters["optional_silence_phone"]),
            lexicon.phone_table.find(self.parameters["oov_phone"]),
        ]

        # speaker directory -> [(sample id, file, utterances)], as `mfa align` groups them
        speakers: dict[str, list[tuple[str, Any, list[KalpyUtterance]]]] = defaultdict(list)
        for wav in sorted(corpus_dir.rglob("*.wav")):
            lab = wav.with_suffix(".lab")
            file = FileData.parse_file(wav.stem, wav, lab if lab.exists() else None, "", 0)
            utterances = []
            for u in file.utterances:
                text = tokenize_utterance_text(u.text, lexicon, tokenizer, None)
                segment = Segment(wav, u.begin, u.end, u.channel)
                utt = KalpyUtterance(segment, text)
                utt.mfccs = _stored_mfccs(self.model.mfcc_computer, segment)
                utterances.append(utt)
            speakers[wav.parent.name].append((wav.stem, file, utterances))

        textgrids: dict[str, str] = {}
        failed: dict[str, str] = {}
        for speaker, files in speakers.items():
            all_utts = [u for _, _, utts in files for u in utts]
            cmvn = CmvnComputer().compute_cmvn_from_features([u.mfccs for u in all_utts])
            for u in all_utts:
                u.apply_cmvn(cmvn)
            ids = {id(u): f"{speaker}-{i}" for i, u in enumerate(all_utts)}

            first_pass: dict[str, Any] = {}
            for u in all_utts:
                try:
                    first_pass[ids[id(u)]] = aligner._align_utterance(u)
                except Exception as exc:  # noqa: BLE001 - reported per sample below
                    log.info("first pass failed for %s: %s", ids[id(u)], exc)
            transform = None
            if first_pass:
                features = {ids[id(u)]: u.generate_features(self.model) for u in all_utts}
                self._fmllr.spk2utt = KaldiMapping({speaker: list(first_pass)})
                transforms = dict(self._fmllr.compute_fmllr(features, _Alignments(first_pass)))
                transform = transforms.get(speaker)

            for sample_id, file, utts in files:
                word_intervals: list[Any] = []
                try:
                    if transform is None or not all(ids[id(u)] in first_pass for u in utts):
                        raise RuntimeError("first-pass alignment failed")
                    for u in utts:
                        result = aligner.align_utterance(u, fmllr_trans=transform)
                        word_intervals.extend(result.word_intervals)
                except Exception as exc:  # noqa: BLE001 - `mfa align` also skips the file
                    failed[sample_id] = str(exc)
                    continue
                target = output_dir / speaker / f"{sample_id}.TextGrid"
                target.parent.mkdir(parents=True, exist_ok=True)
                tiers = _cleaned_intervals(
                    word_intervals, self.parameters["optional_silence_phone"]
                )
                export_textgrid(
                    {speaker: tiers},
                    target,
                    file.wav_info.duration,
                    self.frame_shift,
                    output_format="long_textgrid",
                )
                textgrids[sample_id] = str(target)
        return {"mfa_version": MFA_VERSION, "textgrids": textgrids, "failed": failed}


def make_server(aligner: Aligner, port: int) -> ThreadingHTTPServer:
    """HTTP server on 127.0.0.1: a thread per request, one ``align_corpus`` at a time."""
    align_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path == "/health":
                self._reply(
                    200, {"ready": True, "mfa_version": MFA_VERSION, "acoustic_model": aligner.name}
                )
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path != "/align":
                self._reply(404, {"error": "not found"})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with align_lock:
                    start = time.perf_counter()
                    result = aligner.align_corpus(
                        Path(req["corpus_dir"]),
                        Path(req["dictionary"]),
                        Path(req["output_dir"]),
                        int(req["beam"]),
                        int(req["retry_beam"]),
                    )
                result["duration_seconds"] = round(time.perf_counter() - start, 3)
                self._reply(200, result)
            except Exception as exc:  # noqa: BLE001 - returned to the caller
                self._reply(500, {"error": str(exc), "traceback": traceback.format_exc()})

        def log_message(self, fmt: str, *args: Any) -> None:
            log.info(fmt, *args)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def serve(aligner: Aligner, port: int) -> None:
    make_server(aligner, port).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--acoustic-model", required=True)
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("ASA_MFA_WORKER_PORT") or 8765)
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    serve(Aligner(args.acoustic_model), args.port)


if __name__ == "__main__":
    main()
