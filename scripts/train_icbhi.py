"""Train LUMEN on ICBHI 2017 (4 classes; ``--drop_both`` gives 3).

Run ``scripts/prepare_icbhi.py`` and ``scripts/build_noise_bank_icbhi.py``
first, then:

    python scripts/train_icbhi.py --fold 1 --gpus 0,1   # official 60/40
    python scripts/train_icbhi.py --fold 2 --gpus 0,1   # patient-disjoint

The ICBHI recipe differs from SNUCH in three settings: batch size 16,
no class weights, and a 2 kHz limit on the STFT reconstruction loss.
"""
import argparse
import os

import pandas as pd

from lumen.cli import add_common_arguments, finalize_arguments
from lumen.data.icbhi import (CLASS_NAMES, FOLD_DESCRIPTION,
                              build_icbhi_datasets, write_fold_manifest)
from lumen.data.splits import save_split
from lumen.trainer import Trainer, set_seed


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train LUMEN on ICBHI 2017 (train/validation/test "
                    "5:1:4).")
    data = parser.add_argument_group("ICBHI data")
    data.add_argument("--data_root", default="data/icbhi",
                      help="output root of scripts/prepare_icbhi.py")
    data.add_argument("--manifest", default=None,
                      help="cycle manifest (default: "
                           "<data_root>/manifest.csv)")
    data.add_argument("--wave_dir", default=None,
                      help="10 s segments (default: <data_root>/10s_repeat)")
    data.add_argument("--split_manifest", default=None,
                      help="fold,sample_id,split CSV (default: "
                           "<data_root>/split_manifest_icbhi.csv)")
    data.add_argument("--noise_bank", default=None,
                      help="default: "
                           "<data_root>/noise_bank_icbhi_fold<FOLD>.npz")
    data.add_argument("--drop_both", action="store_true",
                      help="drop the Both class (3-class task)")
    add_common_arguments(parser)
    train = parser.add_argument_group("ICBHI recipe")
    train.add_argument("--batch_size", type=int, default=16)
    train.add_argument("--use_class_weight",
                       action=argparse.BooleanOptionalAction, default=False,
                       help="inverse-frequency class weights in the "
                            "cross-entropy")
    train.add_argument("--stft_fmax_hz", type=float, default=2000.0,
                       help="upper frequency of the STFT reconstruction "
                            "loss (<= 0: full band)")
    args = parser.parse_args(argv)
    if args.fold not in FOLD_DESCRIPTION:
        parser.error("--fold must be 1 (official 60/40 split) or 2 "
                     "(patient-disjoint re-split)")
    args.num_classes = 3 if args.drop_both else 4
    root = args.data_root
    if args.manifest is None:
        args.manifest = os.path.join(root, "manifest.csv")
    if args.wave_dir is None:
        args.wave_dir = os.path.join(root, "10s_repeat")
    if args.split_manifest is None:
        args.split_manifest = os.path.join(root, "split_manifest_icbhi.csv")
    if args.noise_bank is None:
        args.noise_bank = os.path.join(
            root, f"noise_bank_icbhi_fold{args.fold}.npz")
    return finalize_arguments(parser, args, dataset="icbhi")


def main(argv=None):
    args = get_args(argv)
    set_seed(args.seed)
    if (not os.path.exists(args.split_manifest)
            and os.path.exists(args.manifest)):
        write_fold_manifest(pd.read_csv(args.manifest), args.split_manifest)
        print(f"[icbhi] wrote fold manifest {args.split_manifest}")
    train, validation, test, rows, score = build_icbhi_datasets(args)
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
