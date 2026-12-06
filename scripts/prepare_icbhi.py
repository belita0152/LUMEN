"""Prepare ICBHI 2017 for training.

    python scripts/prepare_icbhi.py --icbhi_root /path/to/ICBHI/raw

``--icbhi_root`` must contain ``ICBHI_final_database/`` (the ``.wav``
and ``.txt`` files) and the official split file ``train_test.txt``.

Outputs under ``--out`` (default ``data/icbhi``):

    manifest.csv              one row per respiratory cycle
    split_manifest_icbhi.csv  fold, sample_id, split
                              (fold 1 = official, fold 2 = patient-disjoint)
    10s_repeat/<recording>_c<idx>_<label>.wav
                              each cycle resampled to 16 kHz mono and
                              repeat-padded to 10 s
"""
import argparse
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from lumen.data.audio import SAMPLE_RATE, repeat_pad
from lumen.data.icbhi import (add_patient_split, build_manifest,
                              segment_file_name, write_fold_manifest)

_WORKER = {}


def _init_worker(wave_dir: str, subtype: str, skip_existing: bool) -> None:
    _WORKER.update(wave_dir=Path(wave_dir), subtype=subtype,
                   skip_existing=skip_existing)


def _process_recording(payload):
    """Cut all cycles of one recording; the audio is decoded once.

    Returns:
        ``(segments written, segments skipped, error messages)``.
    """
    import librosa

    file_name, wav_path, cycles = payload
    wave_dir = _WORKER["wave_dir"]
    n_written = n_skipped = 0
    errors = []
    if _WORKER["skip_existing"]:
        pending = []
        for cycle in cycles:
            stem = segment_file_name(cycle["segment_id"], cycle["label"])
            if (wave_dir / f"{stem}.wav").exists():
                n_skipped += 1
            else:
                pending.append(cycle)
        cycles = pending
        if not cycles:
            return n_written, n_skipped, errors
    try:
        waveform, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    except Exception as error:
        return 0, n_skipped, [f"{file_name}: cannot read audio ({error})"]
    waveform = np.asarray(waveform, dtype=np.float32)

    for cycle in cycles:
        stem = segment_file_name(cycle["segment_id"], cycle["label"])
        first = max(0, int(round(float(cycle["start_time"]) * SAMPLE_RATE)))
        last = min(len(waveform),
                   int(round(float(cycle["end_time"]) * SAMPLE_RATE)))
        segment = waveform[first:last]
        if len(segment) == 0:
            errors.append(f"{stem}: empty slice")
            continue
        sf.write(str(wave_dir / f"{stem}.wav"), repeat_pad(segment),
                 SAMPLE_RATE, subtype=_WORKER["subtype"])
        n_written += 1
    return n_written, n_skipped, errors


def write_segments(manifest: pd.DataFrame, wave_dir: Path, *,
                   subtype: str = "PCM_16", workers: int = 4,
                   skip_existing: bool = False) -> None:
    """Write the 10 s segment of every cycle in the manifest."""
    wave_dir.mkdir(parents=True, exist_ok=True)
    columns = ["segment_id", "label", "start_time", "end_time"]
    payloads = [
        (file_name, str(group.wav_path.iloc[0]),
         group[columns].to_dict("records"))
        for file_name, group in manifest.groupby("file_name", sort=True)]
    init_args = (str(wave_dir), subtype, skip_existing)
    started = time.time()
    n_written = n_skipped = 0
    errors = []

    def collect(results):
        nonlocal n_written, n_skipped
        for index, (written, skipped, messages) in enumerate(results, 1):
            n_written += written
            n_skipped += skipped
            errors.extend(messages)
            if index % 20 == 0 or index == len(payloads):
                print(f"\r  [{index:>4}/{len(payloads)}] segments "
                      f"{n_written:>6,}  {time.time() - started:5.0f} s",
                      end="", flush=True)

    if workers <= 1:
        _init_worker(*init_args)
        collect(map(_process_recording, payloads))
    else:
        method = "spawn" if sys.platform == "darwin" else "fork"
        context = multiprocessing.get_context(method)
        with context.Pool(workers, initializer=_init_worker,
                          initargs=init_args) as pool:
            collect(pool.imap_unordered(_process_recording, payloads,
                                        chunksize=4))
    print(f"\nrecordings {len(payloads):,}  written {n_written:,}  "
          f"skipped {n_skipped:,}")
    if errors:
        print(f"errors: {len(errors)}")
        for message in errors[:15]:
            print(f"    {message}")


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="ICBHI raw data -> cycle manifest and 10 s segments.")
    parser.add_argument("--icbhi_root", type=Path, required=True,
                        help="folder with ICBHI_final_database/ and "
                             "train_test.txt")
    parser.add_argument("--audio_dir", type=Path, default=None,
                        help="default: <icbhi_root>/ICBHI_final_database")
    parser.add_argument("--split_file", type=Path, default=None,
                        help="default: <icbhi_root>/train_test.txt")
    parser.add_argument("--out", type=Path, default=Path("data/icbhi"))
    parser.add_argument("--test_ratio", type=float, default=0.4,
                        help="test share of the patient-disjoint split")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed of the patient-disjoint split")
    parser.add_argument("--subtype", default="PCM_16",
                        choices=["PCM_16", "PCM_24", "FLOAT"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip_existing", action="store_true",
                        help="resume: keep segments that already exist")
    parser.add_argument("--manifest_only", action="store_true",
                        help="write the manifests but no audio")
    args = parser.parse_args(argv)
    if args.audio_dir is None:
        args.audio_dir = args.icbhi_root / "ICBHI_final_database"
    if args.split_file is None:
        args.split_file = args.icbhi_root / "train_test.txt"
    return args


def main(argv=None):
    args = get_args(argv)
    manifest = build_manifest(args.audio_dir, args.split_file)
    if len(manifest) == 0:
        raise RuntimeError(f"no annotated recording in {args.audio_dir}")
    manifest = add_patient_split(manifest, test_ratio=args.test_ratio,
                                 seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out / "manifest.csv", index=False)
    fold_manifest = write_fold_manifest(
        manifest, args.out / "split_manifest_icbhi.csv")
    print(f"cycles {len(manifest):,}  recordings "
          f"{manifest.file_name.nunique():,}  patients "
          f"{manifest.patient_id.nunique():,}")
    print(pd.crosstab(manifest.label, manifest.split.fillna("<none>"),
                      margins=True))
    print(f"saved {args.out / 'manifest.csv'} and {fold_manifest}")
    if not args.manifest_only:
        write_segments(manifest, args.out / "10s_repeat",
                       subtype=args.subtype, workers=args.workers,
                       skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
