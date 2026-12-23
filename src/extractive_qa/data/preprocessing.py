from typing import Any

from transformers import PreTrainedTokenizerFast


def _cls_position(input_ids: list[int], tokenizer: PreTrainedTokenizerFast) -> int:
    cls_token_id = tokenizer.cls_token_id
    if cls_token_id is None:
        raise ValueError("The tokenizer must define a CLS token for QA labels.")
    try:
        return input_ids.index(cls_token_id)
    except ValueError as error:
        raise ValueError(
            "The tokenized feature does not contain a CLS token."
        ) from error


def preprocess_training_examples(
    examples: dict[str, list[Any]],
    tokenizer: PreTrainedTokenizerFast,
    max_length: int = 384,
    stride: int = 128,
) -> dict[str, Any]:
    """Tokenize training examples and create answer span labels."""
    questions = [question.strip() for question in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
        max_length=max_length,
        truncation="only_second",
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    offset_mapping = inputs.pop("offset_mapping")
    sample_mapping = inputs.pop("overflow_to_sample_mapping")
    cls_positions = [
        _cls_position(input_ids, tokenizer) for input_ids in inputs["input_ids"]
    ]
    start_positions = []
    end_positions = []

    for feature_index, offsets in enumerate(offset_mapping):
        sample_index = sample_mapping[feature_index]
        answer = examples["answers"][sample_index]
        sequence_ids = inputs.sequence_ids(feature_index)
        context_indices = [
            index for index, sequence_id in enumerate(sequence_ids) if sequence_id == 1
        ]
        cls_position = cls_positions[feature_index]

        if (
            examples.get("is_impossible", [False] * len(examples["answers"]))[
                sample_index
            ]
            or not answer["text"]
            or not context_indices
        ):
            start_positions.append(cls_position)
            end_positions.append(cls_position)
            continue

        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])
        context_start = context_indices[0]
        context_end = context_indices[-1]

        if offsets[context_start][0] > start_char or offsets[context_end][1] < end_char:
            start_positions.append(cls_position)
            end_positions.append(cls_position)
            continue

        token_start = context_start
        while token_start <= context_end and offsets[token_start][0] <= start_char:
            token_start += 1
        start_positions.append(token_start - 1)

        token_end = context_end
        while token_end >= context_start and offsets[token_end][1] >= end_char:
            token_end -= 1
        end_positions.append(token_end + 1)

    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs


def preprocess_validation_examples(
    examples: dict[str, list[Any]],
    tokenizer: PreTrainedTokenizerFast,
    max_length: int = 384,
    stride: int = 128,
) -> dict[str, Any]:
    """Tokenize validation examples and keep context offsets for postprocessing."""
    questions = [question.strip() for question in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
        max_length=max_length,
        truncation="only_second",
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = inputs.pop("overflow_to_sample_mapping")
    example_ids = []
    for feature_index, sample_index in enumerate(sample_mapping):
        example_ids.append(examples["id"][sample_index])
        sequence_ids = inputs.sequence_ids(feature_index)
        offsets = inputs["offset_mapping"][feature_index]
        inputs["offset_mapping"][feature_index] = [
            offset if sequence_id == 1 else None
            for offset, sequence_id in zip(offsets, sequence_ids, strict=True)
        ]

    inputs["example_id"] = example_ids
    return inputs
