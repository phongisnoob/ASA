from __future__ import annotations

import json
from pathlib import Path

from tools.paper1_text.check_passages import main as check_main
from tools.paper1_text.common import default_config_path
from tools.paper1_text.match_controls import main as controls_main
from tools.paper1_text.select_anchor_sentences import main as anchors_main

ROOT = Path(__file__).resolve().parents[3]
TOOL_DIR = ROOT / "tools" / "paper1_text"
FIXTURES = TOOL_DIR / "tests" / "fixtures"


def test_check_cli_writes_expected_synthetic_json_and_markdown(tmp_path):
    json_path = tmp_path / "check.json"
    markdown_path = tmp_path / "check.md"
    result = check_main(
        [
            "--passages",
            str(FIXTURES / "passages.synthetic.csv"),
            "--frequency",
            str(FIXTURES / "subtlex.synthetic.csv"),
            "--data-label",
            "synthetic",
            "--json-out",
            str(json_path),
            "--markdown-out",
            str(markdown_path),
        ]
    )
    assert result == 1  # expected: the fixture intentionally contains error-level violations
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["data_label"] == "synthetic"
    assert report["summary"]["passage_count"] == 19
    assert report["summary"]["error_count"] > 0
    assert report["summary"]["oov_word_count"] == 1
    assert report["summary"]["oov_rate_percent"] > 0
    assert {f"R{i}" for i in range(1, 10)} <= {issue["rule_id"] for issue in report["issues"]}
    assert len(report["manual_review_sentences"]) == 19
    assert (
        "| Passage | Sentence | Block | Rule | Severity | Word | Details |"
        in markdown_path.read_text(encoding="utf-8")
    )
    assert "Data label: **synthetic**" in markdown_path.read_text(encoding="utf-8")


def test_anchor_cli_writes_20_sentence_selection_and_rejection_table(tmp_path):
    json_path = tmp_path / "anchors.json"
    markdown_path = tmp_path / "anchors.md"
    result = anchors_main(
        [
            "--sentences",
            str(FIXTURES / "arctic_shared_100.synthetic.txt"),
            "--data-label",
            "synthetic",
            "--json-out",
            str(json_path),
            "--markdown-out",
            str(markdown_path),
        ]
    )
    assert result == 0
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["selected_count"] == 20
    assert len(report["rejected"]) == 80
    assert "Error groups" in markdown_path.read_text(encoding="utf-8")


def test_match_controls_cli_outputs_review_only_candidates(tmp_path):
    json_path = tmp_path / "controls.json"
    markdown_path = tmp_path / "controls.md"
    result = controls_main(
        [
            "--passages",
            str(FIXTURES / "passages.synthetic.csv"),
            "--frequency",
            str(FIXTURES / "subtlex.synthetic.csv"),
            "--data-label",
            "synthetic",
            "--json-out",
            str(json_path),
            "--markdown-out",
            str(markdown_path),
        ]
    )
    assert result == 0
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["status"] == "candidate_review_required"
    assert report["candidate_table"]
    assert report["data_label"] == "synthetic"
    assert "Spelling consistency metric: not supplied" in markdown_path.read_text(encoding="utf-8")


def test_default_real_input_config_reports_unset_paths(capsys):
    result = check_main(["--config", str(default_config_path())])
    captured = capsys.readouterr()
    assert result == 2
    assert "passages CSV/YAML" in captured.err
    assert "inputs.passages" in captured.err
