import json
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict


def _flatten_squad_file(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)

    examples = []
    for article in payload["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                answers = qa["answers"]
                plausible_answers = qa.get("plausible_answers", [])
                examples.append(
                    {
                        "id": qa["id"],
                        "title": article["title"],
                        "context": paragraph["context"],
                        "question": qa["question"],
                        "answers": {
                            "text": [answer["text"] for answer in answers],
                            "answer_start": [
                                answer["answer_start"] for answer in answers
                            ],
                        },
                        "is_impossible": qa["is_impossible"],
                        "plausible_answers": {
                            "text": [answer["text"] for answer in plausible_answers],
                            "answer_start": [
                                answer["answer_start"] for answer in plausible_answers
                            ],
                        },
                    }
                )
    return examples


def load_squad_v2(data_dir: str | Path = "data/raw") -> DatasetDict:
    """Load local SQuAD v2 train and development JSON files."""
    data_path = Path(data_dir)
    train_examples = _flatten_squad_file(data_path / "train-v2.0.json")
    validation_examples = _flatten_squad_file(data_path / "dev-v2.0.json")

    return DatasetDict(
        {
            "train": Dataset.from_list(train_examples),
            "validation": Dataset.from_list(validation_examples),
        }
    )
