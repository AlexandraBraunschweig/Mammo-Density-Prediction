"""Model construction, head surgery and the CLI parser.

These run without the dataset and without pretrained weights, so they work in CI.
"""

import pytest

from mammo.config import IMAGE_SIZE, NUM_CLASSES

torch = pytest.importorskip("torch")

from mammo.models import (  # noqa: E402
    DensityClassifier,
    build_backbone,
    replace_head_with_identity,
)

FAMILIES = ["resnet18", "densenet121", "efficientnet_b0", "mobilenet_v3_small"]


def batch(n: int = 2):
    return torch.zeros(n, 3, *IMAGE_SIZE)


@pytest.mark.parametrize("backbone", FAMILIES)
def test_every_family_outputs_one_logit_per_grade(backbone):
    model = build_backbone(backbone, pretrained=False).eval()
    with torch.no_grad():
        assert model(batch()).shape == (2, NUM_CLASSES)


@pytest.mark.parametrize("backbone", FAMILIES)
def test_head_removal_exposes_a_wider_embedding(backbone):
    model = build_backbone(backbone, pretrained=False).eval()
    replace_head_with_identity(model, backbone)
    with torch.no_grad():
        embedding = model(batch())
    assert embedding.ndim == 2
    assert embedding.shape[1] > NUM_CLASSES


def test_unknown_backbone_is_rejected():
    with pytest.raises(ValueError):
        build_backbone("vgg11", pretrained=False)


def test_freezing_stops_backbone_gradients_but_not_the_head():
    model = build_backbone("resnet18", freeze=True, pretrained=False)
    assert not model.conv1.weight.requires_grad
    assert model.fc[1].weight.requires_grad


def test_epoch_cache_does_not_shadow_the_nn_module_buffer_dict():
    """`nn.Module` owns `_buffers`; the per-stage cache must not collide with it."""
    model = DensityClassifier(backbone="resnet18", pretrained=False)
    state = model.state_dict()
    assert any("running_mean" in key for key in state), "batch-norm buffers must survive"
    assert "predictions" not in model._buffers


def test_training_and_validation_caches_are_independent():
    """Lightning nests validation inside the training epoch; the caches must not clash."""
    model = DensityClassifier(backbone="resnet18", pretrained=False)
    sample = {
        "image": batch(),
        "label": torch.tensor([0, 1]),
        "study_id": torch.tensor([1, 1]),
        "image_id": torch.tensor([1, 2]),
    }
    model._collect("train", torch.rand(2, NUM_CLASSES), sample)
    model._reset_buffers("val")  # what on_validation_epoch_start does mid-epoch
    assert len(model._epoch_cache["train"]["predictions"]) == 1


def test_test_cache_keeps_the_identifiers_needed_to_join_metadata():
    model = DensityClassifier(backbone="resnet18", pretrained=False)
    sample = {
        "image": batch(),
        "label": torch.tensor([0, 1]),
        "study_id": torch.tensor([7, 7]),
        "image_id": torch.tensor([11, 12]),
    }
    model._reset_buffers("test")
    model._collect("test", torch.rand(2, NUM_CLASSES), sample)
    collected = model.collected()
    assert collected["image_ids"].tolist() == [11, 12]
    assert collected["study_ids"].tolist() == [7, 7]


def test_cli_parser_exposes_the_documented_commands():
    from mammo.cli import build_parser

    parser = build_parser()
    for command in ("train", "sweep", "predict", "embed", "grade", "analyse"):
        assert parser.parse_args([command] if command != "grade" else [command, "x.png"])


def test_cli_rejects_an_unsupported_backbone():
    from mammo.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--backbone", "vgg11"])
