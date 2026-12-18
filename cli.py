from __future__ import annotations

import argparse
import sys

from face_exp_cli.commands import (
    check_environment,
    evaluate_command,
    inspect_dataset,
    predict_command,
    train_command
)


def add_shared_data_options(parser):

    parser.add_argument(
        "--data-root",
        default="Dataset"
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=224
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--imagenet-normalize",
        dest="imagenet_normalize",
        action="store_true"
    )

    group.add_argument(
        "--no-imagenet-normalize",
        dest="imagenet_normalize",
        action="store_false"
    )

    parser.set_defaults(imagenet_normalize=True)


def add_inference_options(parser):

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto"
    )

    parser.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false"
    )

    parser.set_defaults(amp=True)

    parser.add_argument(
        "--no-channels-last",
        dest="channels_last",
        action="store_false"
    )

    parser.set_defaults(channels_last=True)

    parser.add_argument(
        "--no-cudnn-benchmark",
        dest="cudnn_benchmark",
        action="store_false"
    )

    parser.set_defaults(cudnn_benchmark=True)


def build_parser():

    parser = argparse.ArgumentParser(
        prog="face-exp",
        description="ResNet18 Facial Expression Recognition CLI - V2"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # Environment check
    check = subparsers.add_parser("check")

    check.set_defaults(func=check_environment)

    # Dataset inspection
    inspect = subparsers.add_parser("inspect")

    add_shared_data_options(inspect)

    inspect.set_defaults(func=inspect_dataset)

    # Training
    train = subparsers.add_parser("train")

    add_shared_data_options(train)

    train.add_argument("--epochs", type=int, default=35)

    train.add_argument("--batch-size", type=int, default=32)

    train.add_argument("--workers", type=int, default=4)

    train.add_argument("--val-fraction", type=float, default=0.15)

    train.add_argument("--seed", type=int, default=42)

    train.add_argument("--backbone-lr", type=float, default=1e-4)

    train.add_argument("--head-lr", type=float, default=5e-4)

    train.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Legacy alias for --head-lr"
    )

    train.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4
    )

    train.add_argument(
        "--grad-clip",
        type=float,
        default=1.0
    )

    train.add_argument(
        "--label-smoothing",
        type=float,
        default=0.05
    )

    train.add_argument(
        "--class-weighting",
        choices=("sqrt-inverse", "inverse", "none"),
        default="sqrt-inverse"
    )

    train.add_argument(
        "--patience",
        type=int,
        default=8
    )

    train.add_argument(
        "--min-delta",
        type=float,
        default=0.001
    )

    train.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto"
    )

    train.add_argument(
        "--no-pretrained",
        action="store_true"
    )

    train.add_argument(
        "--output-dir",
        default="checkpoints_v2"
    )

    train.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false"
    )

    train.set_defaults(amp=True)

    train.add_argument(
        "--no-channels-last",
        dest="channels_last",
        action="store_false"
    )

    train.set_defaults(channels_last=True)

    train.add_argument(
        "--no-cudnn-benchmark",
        dest="cudnn_benchmark",
        action="store_false"
    )

    train.set_defaults(cudnn_benchmark=True)

    train.set_defaults(func=train_command)

    # Evaluation
    evaluate = subparsers.add_parser("evaluate")

    evaluate.add_argument(
        "--data-root",
        default="Dataset"
    )

    evaluate.add_argument(
        "--checkpoint",
        default="checkpoints_v2/best_model.pth"
    )

    evaluate.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    evaluate.add_argument(
        "--workers",
        type=int,
        default=4
    )

    add_inference_options(evaluate)

    evaluate.add_argument(
        "--output",
        default="logs_v2/confusion_matrix.csv"
    )

    evaluate.set_defaults(func=evaluate_command)

    # Prediction
    predict = subparsers.add_parser("predict")

    predict.add_argument(
        "--checkpoint",
        default="checkpoints_v2/best_model.pth"
    )

    predict.add_argument(
        "--image",
        required=True
    )

    predict.add_argument(
        "--top-k",
        type=int,
        default=7
    )

    predict.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto"
    )

    predict.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false"
    )

    predict.set_defaults(amp=True)

    predict.add_argument(
        "--no-channels-last",
        dest="channels_last",
        action="store_false"
    )

    predict.set_defaults(channels_last=True)

    predict.set_defaults(func=predict_command)

    return parser


def main(argv=None):

    parser = build_parser()

    args = parser.parse_args(argv)

    try:
        args.func(args)

    except KeyboardInterrupt:

        print("\nStopped by user.", file=sys.stderr)

        return 130

    except Exception as exc:

        print(
            f"ERROR: {exc}",
            file=sys.stderr
        )

        return 1

    return 0


if __name__ == "__main__":

    raise SystemExit(main())