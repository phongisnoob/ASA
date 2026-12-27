"""R01 and R02: a cached value must not survive a change of anything it was computed from."""

from __future__ import annotations

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("scipy")

from scripts.tests.test_xai import SEGMENTS, TARGET, encoder, models, wav  # noqa: E402, F401
from scripts.xai.attributions import _shuffled_copy  # noqa: E402
from scripts.xai_v2 import cache as c  # noqa: E402


@pytest.fixture
def trunk(encoder):  # noqa: F811
    return c.Trunk(copy.deepcopy(encoder), n_layers=2, device="cpu")


def _true(trunk, wav):  # noqa: F811
    x = ((wav - wav.mean()) / wav.std()).astype(np.float32)
    with torch.no_grad():
        return trunk.transformer(trunk.cnn(torch.from_numpy(x)[None]))


def _zero_data(trunk):
    trunk.layers[-1].feed_forward.output_dense.weight.data.zero_()


def _in_place(trunk):
    with torch.no_grad():
        trunk.layers[0].feed_forward.output_dense.weight.mul_(1.5)


def _permute(trunk):  # same sum and same norm as before
    trunk.layers[-1] = _shuffled_copy(trunk.layers[-1], torch.Generator().manual_seed(0))


def _positional_convolution(trunk):
    conv = trunk.pos_conv_embed.conv
    conv.weight = torch.randn_like(conv.weight)


def _cnn(trunk):
    next(trunk.feature_extractor.parameters()).data.mul_(-1)


@pytest.mark.parametrize("change", [_zero_data, _in_place, _permute, _positional_convolution, _cnn])
def test_hidden_follows_every_kind_of_weight_change(trunk, wav, change):  # noqa: F811
    before = trunk.hidden(wav)
    change(trunk)
    after = _true(trunk, wav)
    assert not torch.allclose(after, before, atol=1e-3)
    assert torch.allclose(trunk.hidden(wav), after, atol=1e-4)


def test_restored_weights_give_the_original_features(trunk, wav):  # noqa: F811
    before, digest = trunk.hidden(wav), c.weights_digest(trunk)
    layer = trunk.layers[-1]
    _permute(trunk)
    trunk.hidden(wav)
    trunk.layers[-1] = layer
    assert c.weights_digest(trunk) == digest
    assert torch.equal(trunk.hidden(wav), before)


def test_cache_is_still_used_while_the_weights_stay(trunk, wav, monkeypatch):  # noqa: F811
    first = trunk.hidden(wav)
    monkeypatch.setattr(trunk, "transformer", None)  # a second forward pass would fail
    assert torch.equal(trunk.hidden(wav), first)


def test_reset_parameters_does_not_touch_the_positional_convolution(trunk):
    """Why the plan demands an output check after every randomisation (phase_1_plan.md, 8)."""
    conv = trunk.pos_conv_embed.conv
    before = conv.weight.detach().clone()
    conv.reset_parameters()
    assert torch.equal(conv.weight, before)


def test_digest_sees_one_bit_a_swap_and_a_chunk_border(monkeypatch):
    monkeypatch.setattr(c, "CHUNK", 7)
    m = torch.nn.Linear(5, 4)
    seen = {c.weights_digest(m)}
    w = m.weight.data.view(-1)
    w[6], w[7] = w[7].clone(), w[6].clone()
    seen.add(c.weights_digest(m))
    w.view(torch.int32)[19] ^= 1
    seen.add(c.weights_digest(m))
    assert len(seen) == 3
    monkeypatch.setattr(c, "CHUNK", 1000)
    assert c.weights_digest(m) in seen  # the chunk size is not part of the digest


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "REPO", tmp_path)
    names = ("enc/model.bin", "enc/config.json", "head.pt", "op.json", "a.json", "a.wav", "run.py",
             "scripts/xai/adapters.py", "modules/m4/src/m4.py")  # fmt: skip
    for n in names:
        (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / n).write_bytes(f"{n}\nend\n".encode())
    args = {
        "encoder": tmp_path / "enc", "detectors": {"f": tmp_path / "head.pt"},
        "operating_points": {"f": tmp_path / "op.json"}, "alignments": [tmp_path / "a.json"],
        "audio": [tmp_path / "a.wav"], "donors": {"s": np.zeros(4, np.float32)},
        "code": [tmp_path / "run.py"], "device": "cpu", "settings": {"seed": 1},
    }  # fmt: skip
    return tmp_path, names, args


def test_fingerprint_changes_with_every_input(inputs):
    root, names, args = inputs
    prints = [c.fingerprint(c.run_inputs(**args))]
    for n in names:
        old = (root / n).read_bytes()
        (root / n).write_bytes(old + b"x")
        prints.append(c.fingerprint(c.run_inputs(**args)))
        (root / n).write_bytes(old)
    for change in ({"device": "cuda"}, {"settings": {"seed": 2}},
                   {"donors": {"s": np.ones(4, np.float32)}}):  # fmt: skip
        prints.append(c.fingerprint(c.run_inputs(**{**args, **change})))
    assert len(set(prints)) == len(names) + 4
    assert c.fingerprint(c.run_inputs(**args)) == prints[0]


def test_fingerprint_ignores_line_ends_of_code_only(inputs):
    root, _, args = inputs
    before = c.fingerprint(c.run_inputs(**args))
    code = root / "scripts/xai/adapters.py"
    code.write_bytes(code.read_bytes().replace(b"\n", b"\r\n"))
    assert c.fingerprint(c.run_inputs(**args)) == before


@pytest.mark.parametrize("name", ["encoder", "audio", "alignments", "settings", "device"])
def test_no_input_can_be_forgotten(inputs, name):
    _, _, args = inputs
    del args[name]
    with pytest.raises(TypeError):
        c.run_inputs(**args)


def test_empty_or_ambiguous_file_lists_are_refused(inputs):
    root, _, args = inputs
    with pytest.raises(ValueError, match="no files"):
        c.run_inputs(**{**args, "audio": []})
    with pytest.raises(ValueError, match="two files"):
        c.run_inputs(**{**args, "audio": [root / "a.wav", root / "a.wav"]})


def test_a_single_wrong_checksum_is_not_a_changed_weight(trunk, monkeypatch):
    """The GPU of this project returns a wrong checksum now and then for intact weights."""
    good, right = c._checksum, c.weights_digest(trunk)
    rng = np.random.default_rng(0)
    wrong = []

    def flaky(t):
        bad = rng.random() < 0.05  # far more often than measured
        wrong.append(bad)
        return good(t) + (int(rng.integers(1, 2**40)) if bad else 0)

    monkeypatch.setattr(c, "_checksum", flaky)
    assert {c.weights_digest(trunk) for _ in range(20)} == {right}
    assert {c.weights_digest(trunk, right) for _ in range(20)} == {right}
    assert sum(wrong) > 20
    _in_place(trunk)  # a real change is still seen, also against the known digest
    changed = c.weights_digest(trunk, right)
    assert changed != right and changed == c.weights_digest(trunk)
