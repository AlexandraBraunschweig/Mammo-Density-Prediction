"""Command line entry point: ``mammo <command>``.

    mammo train --backbone resnet50            fine-tune one backbone
    mammo sweep                                train several and promote the best
    mammo predict                              score the test set -> predictions.csv
    mammo embed                                penultimate features + projections
    mammo grade path/to/image.png              grade a single mammogram
    mammo analyse                              run the analysis suite
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import CHECKPOINT, SUPPORTED_BACKBONES, TrainConfig

DEFAULT_SWEEP = ["resnet50", "densenet201", "efficientnet_b3"]


def _add_train_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = TrainConfig()
    parser.add_argument("--epochs", type=int, default=defaults.max_epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--label-smoothing", type=float, default=defaults.label_smoothing)
    parser.add_argument("--patience", type=int, default=defaults.early_stopping_patience)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--cache-gib",
        type=float,
        default=defaults.cache_gib,
        help="shared RAM cache for decoded images; speeds up epochs after the first",
    )
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="single batch through train/val - checks the pipeline without training",
    )


def _config_from(args) -> TrainConfig:
    return TrainConfig(
        backbone=getattr(args, "backbone", "resnet50"),
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        early_stopping_patience=args.patience,
        freeze_backbone=args.freeze_backbone,
        seed=args.seed,
        cache_gib=args.cache_gib,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mammo",
        description="Breast density grading from screening mammograms.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="fine-tune a single backbone")
    train.add_argument("--backbone", default="resnet50", choices=SUPPORTED_BACKBONES)
    _add_train_arguments(train)

    sweep = sub.add_parser("sweep", help="train several backbones, promote the best")
    sweep.add_argument("--backbones", nargs="+", default=DEFAULT_SWEEP,
                       choices=SUPPORTED_BACKBONES)
    _add_train_arguments(sweep)

    predict = sub.add_parser("predict", help="score the test set")
    predict.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    predict.add_argument("--backbone", default="resnet50", choices=SUPPORTED_BACKBONES)
    predict.add_argument("--batch-size", type=int, default=256)
    predict.add_argument("--num-workers", type=int, default=4)
    predict.add_argument("--tta", type=int, default=0,
                         help="average over N augmentations (0 disables)")

    embed = sub.add_parser("embed", help="extract features and build projections")
    embed.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    embed.add_argument("--backbone", default="resnet50", choices=SUPPORTED_BACKBONES)
    embed.add_argument("--batch-size", type=int, default=256)
    embed.add_argument("--num-workers", type=int, default=4)
    embed.add_argument("--skip-projections", action="store_true")

    grade = sub.add_parser("grade", help="grade one or more mammogram files")
    grade.add_argument("images", nargs="+", type=Path)
    grade.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    grade.add_argument("--backbone", default="resnet50", choices=SUPPORTED_BACKBONES)
    grade.add_argument("--json", action="store_true", help="emit JSON instead of a table")

    analyse = sub.add_parser("analyse", help="run the analysis suite")
    analyse.add_argument("--only", nargs="+", help="run only these analyses by name")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "train":
        from .training import train_backbone

        result = train_backbone(_config_from(args), fast_dev_run=args.fast_dev_run)
        print(json.dumps(result, indent=2, default=str))

    elif args.command == "sweep":
        from .training import sweep

        results = sweep(args.backbones, _config_from(args), fast_dev_run=args.fast_dev_run)
        print(json.dumps(results, indent=2, default=str))

    elif args.command == "predict":
        from .inference import predict_test_set

        predict_test_set(
            checkpoint=args.checkpoint,
            backbone=args.backbone,
            tta=args.tta,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    elif args.command == "embed":
        from .inference import build_projections, extract_embeddings

        extract_embeddings(
            checkpoint=args.checkpoint,
            backbone=args.backbone,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        if not args.skip_projections:
            build_projections()

    elif args.command == "grade":
        from .inference import grade_image

        results = [
            grade_image(path, checkpoint=args.checkpoint, backbone=args.backbone)
            for path in args.images
        ]
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            print(f"{'grade':>6}  {'conf':>6}  {'expected':>8}  file")
            for result in results:
                print(
                    f"{result['grade']:>6}  {result['confidence']:>6.2f}  "
                    f"{result['expected_grade']:>8.2f}  {result['path']}"
                )

    elif args.command == "analyse":
        from .analysis_runner import run_all

        return run_all(only=args.only)

    return 0


if __name__ == "__main__":
    sys.exit(main())
