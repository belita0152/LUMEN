"""Command-line options shared by the training scripts.

The defaults reproduce the published LUMEN recipe. Dataset-specific
options (paths, class weighting, batch size) are added by the scripts
in ``scripts/``.
"""
import argparse
import os

from .models.lumen import DEFAULT_VIEWS
from .operating_point import OBJECTIVES

BEST_METRICS = ("score_icbhi", "auroc_macro", "auprc_macro",
                "sensitivity_macro", "specificity_macro", "f1_macro",
                "accuracy")


def _views(text: str):
    views = [view.strip() for view in text.split(",") if view.strip()]
    unknown = sorted(set(views) - set(DEFAULT_VIEWS))
    if not views or unknown:
        raise argparse.ArgumentTypeError(
            f"views must be a comma-separated subset of {DEFAULT_VIEWS}")
    return views


def _optional_path(text: str):
    return None if text.strip().lower() in ("", "none") else text


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that do not depend on the dataset."""
    run = parser.add_argument_group("run")
    run.add_argument("--fold", type=int, default=1)
    run.add_argument("--save_dir", default=None,
                     help="output directory (default: "
                          "runs/<dataset>/fold<FOLD>)")
    run.add_argument("--model_name", default="lumen",
                     help="prefix of every output file")
    run.add_argument("--eval_only", action="store_true",
                     help="skip training and evaluate "
                          "<save_dir>/<model_name>_best.pt")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--device", default="cuda")
    run.add_argument("--gpus", default=None,
                     help="physical GPU ids, e.g. '0,1' "
                          "(sets CUDA_VISIBLE_DEVICES)")
    run.add_argument("--num_workers", type=int, default=5)
    run.add_argument("--preload", action="store_true",
                     help="read all waveforms into memory")
    run.add_argument("--max_train_batches", type=int, default=None,
                     help="debugging: stop every epoch early")
    run.add_argument("--max_eval_batches", type=int, default=None,
                     help="debugging: stop every evaluation early")

    model = parser.add_argument_group("model")
    model.add_argument("--views", type=_views, default=list(DEFAULT_VIEWS),
                       help="comma-separated views; drop one for the "
                            "view ablation")
    model.add_argument("--ast_pretrained", type=_optional_path,
                       default="pretrained/audioset_16_16_0.4422.pth",
                       help="AudioSet AST checkpoint; 'none' = random "
                            "initialisation")
    model.add_argument("--ast_grad_ckpt",
                       action=argparse.BooleanOptionalAction, default=True,
                       help="gradient checkpointing in the AST blocks "
                            "(less memory, slower)")
    model.add_argument("--dropout", type=float, default=0.1)
    model.add_argument("--no_denoise", action="store_true",
                       help="ablation: build the model without the "
                            "Denoising U-Net")

    optim = parser.add_argument_group("optimisation")
    optim.add_argument("--epochs", type=int, default=20)
    optim.add_argument("--lr", type=float, default=1e-4,
                       help="learning rate of the denoiser, tails and head")
    optim.add_argument("--ast_lr", type=float, default=2e-5,
                       help="learning rate of the AST encoder")
    optim.add_argument("--weight_decay", type=float, default=1e-4)
    optim.add_argument("--warmup_epochs", type=int, default=0)
    optim.add_argument("--grad_clip", type=float, default=5.0)
    optim.add_argument("--amp", action="store_true",
                       help="mixed precision (the published runs use "
                            "full precision)")

    loss = parser.add_argument_group("loss")
    loss.add_argument("--w_cls", type=float, default=1.0)
    loss.add_argument("--w_rec", type=float, default=1.0)
    loss.add_argument("--w_l1", type=float, default=1.0)
    loss.add_argument("--w_stft", type=float, default=0.7)

    noise = parser.add_argument_group("noise injection")
    noise.add_argument("--noise_aug", action=argparse.BooleanOptionalAction,
                       default=None,
                       help="mix background noise into the training "
                            "input (default: on iff the denoiser is on)")
    noise.add_argument("--augmentation", type=float, default=1.0,
                       help="share of training samples that receive noise")
    noise.add_argument("--snr_min", type=float, default=0.0)
    noise.add_argument("--snr_max", type=float, default=15.0)
    noise.add_argument("--eval_snr", type=float, default=5.0,
                       help="SNR of the denoising quality check")

    val = parser.add_argument_group("validation protocol (5:1:4)")
    val.add_argument("--validation_fraction", type=float, default=1.0 / 6.0,
                     help="share of outer-train recordings held out")
    val.add_argument("--validation_seed", type=int, default=42)
    val.add_argument("--validation_trials", type=int, default=5000)
    val.add_argument("--validation_balance_tolerance", type=float,
                     default=0.05)
    val.add_argument("--best_metric", default="score_icbhi",
                     choices=BEST_METRICS,
                     help="validation metric that selects the checkpoint")
    val.add_argument("--early_stopping_patience", type=int, default=0,
                     help="0 disables early stopping")
    val.add_argument("--early_stopping_min_delta", type=float, default=0.0)

    op = parser.add_argument_group("operating point")
    op.add_argument("--op_bias", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="also report test results with a per-class "
                         "decision bias tuned on validation")
    op.add_argument("--op_objective", default="sensitivity_macro",
                    choices=OBJECTIVES)
    op.add_argument("--op_n_se_drop", type=float, default=3.0,
                    help="allowed drop of validation Normal sensitivity "
                         "(percentage points)")
    op.add_argument("--op_bias_min", type=float, default=-1.0)
    op.add_argument("--op_bias_max", type=float, default=2.0)
    op.add_argument("--op_bias_step", type=float, default=0.25)


def finalize_arguments(parser: argparse.ArgumentParser, args,
                       dataset: str):
    """Validate the common options and fill dependent defaults."""
    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    if args.fold < 1:
        parser.error("--fold must be >= 1")
    if not 0.0 <= args.augmentation <= 1.0:
        parser.error("--augmentation must be in [0, 1]")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation_fraction must be in (0, 1)")
    if args.validation_trials < 1:
        parser.error("--validation_trials must be >= 1")
    if not 0.0 < args.validation_balance_tolerance < 1.0:
        parser.error("--validation_balance_tolerance must be in (0, 1)")
    if args.early_stopping_patience < 0:
        parser.error("--early_stopping_patience must be >= 0")
    if args.early_stopping_min_delta < 0:
        parser.error("--early_stopping_min_delta must be >= 0")
    if args.save_dir is None:
        args.save_dir = os.path.join("runs", dataset, f"fold{args.fold}")
    return args
