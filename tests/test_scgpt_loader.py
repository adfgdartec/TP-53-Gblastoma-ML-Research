from __future__ import annotations

from models.scgpt_loader import _strict_missing_weights


def test_strict_checkpoint_allows_unused_classification_head_to_be_absent() -> None:
    missing = [
        "cls_decoder._decoder.0.weight",
        "cls_decoder.out_layer.bias",
        "encoder.embedding.weight",
    ]
    assert _strict_missing_weights(missing) == ["encoder.embedding.weight"]


def test_strict_checkpoint_still_rejects_other_missing_model_weights() -> None:
    assert _strict_missing_weights(["decoder.fc.0.weight"]) == ["decoder.fc.0.weight"]
