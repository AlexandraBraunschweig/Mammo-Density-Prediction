"""Where does the network look?

Grad-CAM over the trained ResNet-50, on three kinds of case: confident correct grades,
the rare errors that miss by two grades, and the implant cases that `subgroups.py`
shows to be the model's weak spot.

A caveat worth stating up front: the inputs are 128x96, so the deepest convolutional
block has a 4x3 feature map. Grad-CAM there would be four blobs. The maps below come
from `layer3` (8x6) instead, which is still coarse - these are attention sketches, not
segmentations, and no clinical claim should rest on them.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from mammo.config import (
    CHECKPOINT,
    DENSITY_CLASSES,
)
from mammo.imaging import (
    load_image,
    to_model_input,
)
from mammo.metadata import (
    load_predictions,
    require,
)
from mammo.models import load_classifier
from mammo.plotting import (
    INK,
    INK_SECONDARY,
    NEGATIVE,
    POSITIVE,
    header,
    save_fig,
    setup_style,
    update_metrics,
)

SEED = 3
BACKBONE = "resnet50"


def build_model() -> torch.nn.Module:
    """Load the trained classifier and unwrap the torchvision backbone."""
    require(CHECKPOINT, "best_mammo_model.ckpt is needed for Grad-CAM (see README).")
    classifier = load_classifier(CHECKPOINT, backbone=BACKBONE)
    classifier.eval()
    return classifier.model


def grad_cam(model: torch.nn.Module, tensor: torch.Tensor, target: int) -> np.ndarray:
    activations, gradients = {}, {}

    def forward_hook(_module, _inp, out):
        activations["value"] = out

    handle = model.layer3.register_forward_hook(forward_hook)
    try:
        logits = model(tensor)
        score = logits[0, target]
        gradients["value"] = torch.autograd.grad(score, activations["value"])[0]
    finally:
        handle.remove()

    weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activations["value"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().numpy()
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    return cam


def choose_cases(df: pd.DataFrame) -> pd.DataFrame:
    """Six cases: two confident hits, two gross misses, two implants."""
    rng = np.random.default_rng(SEED)
    picks = []

    confident = df[df["correct"] & (df["confidence"] > 0.85)]
    for cls in [0, 3]:
        pool = confident[confident["target"] == cls]
        if len(pool):
            picks.append(pool.iloc[rng.integers(0, len(pool))].to_dict() | {"kind": "confident hit"})

    gross = df[(df["pred"] - df["target"]).abs() > 1]
    for _, row in gross.head(2).iterrows():
        picks.append(row.to_dict() | {"kind": "off by two grades"})

    implants = df[(df["implant"] == 1) & (~df["correct"])]
    for _, row in implants.head(2).iterrows():
        picks.append(row.to_dict() | {"kind": "implant, wrong"})

    return pd.DataFrame(picks)


def main() -> None:
    setup_style()
    header("Grad-CAM: where the model looks")
    model = build_model()
    df = load_predictions()
    cases = choose_cases(df)
    print(f"  rendering {len(cases)} cases")

    fig, axes = plt.subplots(2, len(cases), figsize=(2.05 * len(cases) + 0.6, 6.4),
                             gridspec_kw={"hspace": 0.05, "wspace": 0.05})
    if len(cases) == 1:
        axes = axes.reshape(2, 1)

    for col, case in enumerate(cases.itertuples()):
        image = load_image(case.study_id, case.image_id)
        tensor = to_model_input(image)
        cam = grad_cam(model, tensor, int(case.pred))

        truth = DENSITY_CLASSES[int(case.target)]
        predicted = DENSITY_CLASSES[int(case.pred)]
        colour = POSITIVE if case.target == case.pred else NEGATIVE

        ax = axes[0, col]
        ax.imshow(image, cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(
            f"true {truth} → predicted {predicted}\n{case.kind} · p={case.confidence:.2f}",
            fontsize=9,
            color=colour,
            loc="center",
            fontweight="normal",
            pad=6,
        )

        ax = axes[1, col]
        ax.imshow(image, cmap="gray")
        ax.imshow(cam, cmap="inferno", alpha=0.45)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    axes[0, 0].set_ylabel("input", fontsize=10, color=INK)
    axes[1, 0].set_ylabel("Grad-CAM (layer3)", fontsize=10, color=INK)
    for ax in (axes[0, 0], axes[1, 0]):
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])

    gross = df[(df["pred"] - df["target"]).abs() > 1]
    enrichment = float(gross["implant"].mean() / df["implant"].mean())

    fig.suptitle(
        "Grad-CAM over the trained ResNet-50",
        x=0.02,
        y=1.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.02,
        0.975,
        f"{int(gross['implant'].sum())} of the {len(gross)} two-grade errors in the whole test "
        f"set are implant cases - a {enrichment:.0f}x enrichment over their "
        f"{100 * df['implant'].mean():.0f}% share",
        ha="left",
        fontsize=9,
        color=INK_SECONDARY,
    )
    fig.text(
        0.02,
        -0.015,
        "The maps sit on the breast body rather than on any one structure; on the implant "
        "cases attention collects around the prosthesis boundary. At 8x6 feature resolution "
        "these are attention sketches, not segmentations.",
        ha="left",
        fontsize=8.5,
        color=INK_SECONDARY,
    )
    fig.subplots_adjust(top=0.90, bottom=0.02, left=0.06, right=0.99)
    save_fig(fig, "attention_maps")

    update_metrics(
        "error_analysis",
        {
            "gross_errors": int(len(gross)),
            "gross_errors_with_implant": int(gross["implant"].sum()),
            "implant_share_of_test_%": round(100 * float(df["implant"].mean()), 2),
            "implant_enrichment_in_gross_errors": round(enrichment, 1),
        },
    )


if __name__ == "__main__":
    main()
