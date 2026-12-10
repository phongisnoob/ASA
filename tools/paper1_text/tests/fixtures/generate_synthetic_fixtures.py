"""Regenerate the explicitly synthetic CSV, SUBTLWF table, and shared-100 fixture."""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent

PASSAGES = [
    ("A1", "A1-01", "A", "The teacher reads the tiny book inside a quiet place."),
    ("A2", "A2-01", "A", "The teacher reads the blorf inside a quiet place."),
    ("B1", "B1-01", "B", "The teacher reads 5 small knife books in a bright room."),
    ("B2", "B2-01", "B", "The teacher don't read the tiny book in a quiet place."),
    ("B3", "B3-01", "B", "The singer has a red hat."),
    (
        "C1",
        "C1-01",
        "C",
        "The teacher reads the tiny book inside a quiet place while the kind singer waits by the "
        "door.",
    ),
    ("C2", "C2-01", "C", "The children take the bus stop every day after school."),
    ("E1", "E1-01", "E", "The xylophone made a bright sound in the room."),
    ("E2", "E2-01", "E", "The NASA team read a short note in the room."),
    ("F1", "F1-01", "F", "The night came after a long day in spring."),
    ("F2", "F2-01", "F", "The woman could hear a song at home."),
]

D1_ROWS = [
    ("I know the knight came with a bird."),
    ("The knife is beside the receipt on Monday."),
    ("The honest teacher knows the answer to a question."),
    ("The sword was on the island at home."),
    ("The choir sang a song at home today."),
    ("The aunt could hear a thought in a room."),
    ("The friend had enough time to write today."),
    ("The sign hung by the door at home."),
]

SUBJECTS = [
    "teacher",
    "singer",
    "father",
    "mother",
    "doctor",
    "player",
    "baby",
    "cow",
    "boy",
    "dog",
]
OBJECTS = [
    "cat",
    "book",
    "game",
    "picture",
    "music",
    "letter",
    "flower",
    "rabbit",
    "cookie",
    "story",
]
PLACES = [
    "garden",
    "kitchen",
    "room",
    "school",
    "park",
    "home",
    "yard",
    "farm",
    "beach",
    "mountain",
]
TARGET_WORDS = {"C2-01": "bus"}


def make_anchor_sentences() -> list[str]:
    sentences = [
        f"The {subject} sees a {obj} in the {place}."
        for subject, obj, place in product(SUBJECTS, OBJECTS, PLACES)
    ]
    return sentences[:100]


def make_frequency_rows(
    passages: list[tuple[str, str, str, str]], d1_rows: list[str], anchors: list[str]
) -> dict[str, int]:
    import re

    texts = [row[3] for row in passages] + d1_rows + anchors
    words = {
        token.casefold()
        for text in texts
        for token in re.findall(r"\d+|[A-Za-z]+(?:['’][A-Za-z]+)*", text)
    }
    words.update(
        {
            "sine",
            "fine",
            "line",
            "wine",
            "mine",
            "pine",
            "dine",
            "true",
            "rue",
            "trend",
            "friend",
            "life",
        }
    )
    return {word: (1 if word == "xylophone" else 100000) for word in sorted(words)}


def main() -> None:
    anchors = make_anchor_sentences()
    rows = PASSAGES + [
        ("D1", f"D1-{index:02d}", "D1", text) for index, text in enumerate(D1_ROWS, 1)
    ]
    with (HERE / "passages.synthetic.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["passage_id", "sentence_id", "text", "block", "target_word", "data_label"])
        for passage_id, sentence_id, block, text in rows:
            writer.writerow(
                [
                    passage_id,
                    sentence_id,
                    text,
                    block,
                    TARGET_WORDS.get(sentence_id, ""),
                    "synthetic",
                ]
            )
    with (HERE / "subtlex.synthetic.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Word", "SUBTLWF", "data_label"])
        for word, frequency in make_frequency_rows(PASSAGES, D1_ROWS, anchors).items():
            writer.writerow([word, frequency, "synthetic"])
    (HERE / "arctic_shared_100.synthetic.txt").write_text(
        "\n".join(anchors) + "\n", encoding="utf-8"
    )
    print(f"Wrote synthetic fixtures to {HERE}")


if __name__ == "__main__":
    main()
