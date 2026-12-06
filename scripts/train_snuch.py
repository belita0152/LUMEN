"""Train LUMEN on the SNUCH paediatric lung-sound dataset (5 classes).

    python scripts/train_snuch.py --fold 1 --gpus 0,1

Evaluate a trained checkpoint again without training:

    python scripts/train_snuch.py --fold 1 --eval_only

See ``lumen/data/snuch.py`` for the expected data layout and
``python scripts/train_snuch.py --help`` for all options.
"""
import argparse
import os

from lumen.cli import add_common_arguments, finalize_arguments
from lumen.data.snuch import CLASS_NAMES, build_snuch_datasets
from lumen.data.splits import save_split
from lumen.trainer import Trainer, set_seed


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train LUMEN on SNUCH (train/validation/test 5:1:4).")
    data = parser.add_argument_group("SNUCH data")
    data.add_argument("--data_root", default="data/snuch",
                      help="root of the paths below")
    data.add_argument("--wave_dir", default=None,
                      help="10 s segments (default: <data_root>/10s_repeat)")
    data.add_argument("--label_dir", default=None,
                      help="label workbooks (default: <data_root>/labels)")
    data.add_argument("--split_manifest", default=None,
                      help="fold,sample_id,split CSV (default: "
                           "<data_root>/split_manifest.csv)")
    data.add_argument("--noise_bank", default=None,
                      help="default: <data_root>/noise_bank_fold<FOLD>.npz")
    add_common_arguments(parser)
    train = parser.add_argument_group("SNUCH recipe")
    train.add_argument("--batch_size", type=int, default=32)
    train.add_argument("--use_class_weight",
                       action=argparse.BooleanOptionalAction, default=True,
                       help="inverse-frequency class weights in the "
                            "cross-entropy")
    train.add_argument("--stft_fmax_hz", type=float, default=4000.0,
                       help="upper frequency of the STFT reconstruction "
                            "loss (<= 0: full band)")
    args = parser.parse_args(argv)
    args.num_classes = len(CLASS_NAMES)
    root = args.data_root
    if args.wave_dir is None:
        args.wave_dir = os.path.join(root, "10s_repeat")
    if args.label_dir is None:
        args.label_dir = os.path.join(root, "labels")
    if args.split_manifest is None:
        args.split_manifest = os.path.join(root, "split_manifest.csv")
    if args.noise_bank is None:
        args.noise_bank = os.path.join(
            root, f"noise_bank_fold{args.fold}.npz")
    return finalize_arguments(parser, args, dataset="snuch")


def main(argv=None):
    args = get_args(argv)
    set_seed(args.seed)
    train, validation, test, rows, score = build_snuch_datasets(args)
    print(f"[data] fold={args.fold} "
          f"train={len(train):,}/{len(train.sample_ids)} recordings "
          f"validation={len(validation):,}/{len(validation.sample_ids)} "
          f"test={len(test):,}/{len(test.sample_ids)} "
          f"split_score={score:.6f}")
    print(f"[class counts] train={train.class_counts} "
          f"validation={validation.class_counts} test={test.class_counts}")
    save_split(args.save_dir, args.fold, rows,
               {"train": train, "validation": validation, "test": test},
               args.num_classes)
    Trainer(args, train, validation, test, CLASS_NAMES).run()


if __name__ == "__main__":
    main()
