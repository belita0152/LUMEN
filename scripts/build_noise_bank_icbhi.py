"""Build the ICBHI noise bank of one split.

Same principle as the SNUCH bank: clips are cut from the *training*
recordings outside every annotated cycle.

    python scripts/build_noise_bank_icbhi.py --fold 1
    python scripts/build_noise_bank_icbhi.py --fold 1 --dry_run

ICBHI annotations are back-to-back (the end of one cycle is the start
of the next), so about 94 % of a recording is covered by cycles and
only short stretches at its two ends remain. The clips are therefore
0.5 s long by default instead of the 2 s used for SNUCH; longer clips
would leave too few of them.

Output: ``<data_root>/noise_bank_icbhi_fold<FOLD>.npz``.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lumen.data.icbhi import write_fold_manifest
from lumen.data.noise_extraction import (
    SAMPLE_RATE, background_intervals, candidate_starts, clip_record,
    filter_clips, save_noise_bank, select_clips)
from lumen.data.splits import read_fold_ids


def extract(manifest: pd.DataFrame, train_ids, args):
    """Cut background clips from every training recording.

    Returns:
        ``(clips or None, metadata, recordings without clips, seconds
        of background)``. With ``--dry_run`` no audio is read and only
        the achievable number of clips is counted.
    """
    import librosa

    clip_samples = int(round(args.clip_sec * SAMPLE_RATE))
    hop_samples = max(1, int(round(args.hop_sec * SAMPLE_RATE)))
    rng = np.random.default_rng(args.seed)
    by_recording = dict(tuple(manifest.groupby("file_name")))
    clips, rows, empty_ids = [], [], []
    background_sec = 0.0
    for index, sample_id in enumerate(train_ids, start=1):
        cycles = by_recording.get(sample_id)
        if cycles is None:
            continue
        total_sec = float(cycles.wav_duration.iloc[0])
        gaps = background_intervals(
            list(zip(cycles.start_time, cycles.end_time)), total_sec,
            args.edge_margin_sec,
            min_gap_sec=max(args.clip_sec, args.edge_margin_sec))
        background_sec += sum(end - start for start, end in gaps)
        starts = candidate_starts(gaps, clip_samples, hop_samples)
        if not starts:
            empty_ids.append(sample_id)
            continue
        if args.dry_run:
            n_clips = min(len(starts), args.max_per_id)
            rows.extend([{"sample_id": sample_id}] * n_clips)
            continue

        wav_path = Path(cycles.wav_path.iloc[0])
        try:
            waveform, _ = librosa.load(str(wav_path), sr=SAMPLE_RATE,
                                       mono=True)
        except Exception as error:
            print(f"  [skip] {sample_id}: cannot read audio ({error})")
            continue
        waveform = np.asarray(waveform, dtype=np.float32)
        selected = select_clips(waveform, starts, clip_samples,
                                args.max_per_id, rng)
        for start, clip, rms, peak in selected:
            clips.append(clip)
            rows.append(clip_record(
                sample_id, wav_path, start, clip_samples, rms, peak,
                n_cycles=len(cycles), recording_sec=round(total_sec, 6),
                original_sr=int(cycles.orig_sr.iloc[0]),
                source_kind="icbhi_cycle_complement"))
        if not selected:
            empty_ids.append(sample_id)
        if index % 100 == 0 or index == len(train_ids):
            print(f"  [{index:>4}/{len(train_ids)}] clips so far: "
                  f"{len(rows):,}")

    meta = pd.DataFrame(rows)
    if args.dry_run:
        return None, meta, empty_ids, background_sec
    if not clips:
        raise RuntimeError(
            "no background clip found; lower --clip_sec or "
            "--edge_margin_sec")
    return np.stack(clips), meta, empty_ids, background_sec


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build the ICBHI noise bank of one split.")
    parser.add_argument("--fold", type=int, default=1, choices=(1, 2),
                        help="1 = official 60/40, 2 = patient-disjoint")
    parser.add_argument("--data_root", type=Path, default=Path("data/icbhi"),
                        help="output root of scripts/prepare_icbhi.py")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="default: <data_root>/manifest.csv")
    parser.add_argument("--split_manifest", type=Path, default=None,
                        help="default: <data_root>/split_manifest_icbhi.csv")
    parser.add_argument("--audio_dir", type=Path, default=None,
                        help="raw ICBHI_final_database; needed when the "
                             "paths stored in the manifest have moved")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: "
                             "<data_root>/noise_bank_icbhi_fold<FOLD>.npz")
    parser.add_argument("--clip_sec", type=float, default=0.5)
    parser.add_argument("--hop_sec", type=float, default=0.25)
    parser.add_argument("--max_per_id", type=int, default=32,
                        help="maximum number of clips per recording")
    parser.add_argument("--edge_margin_sec", type=float, default=0.05)
    parser.add_argument("--rms_low_pct", type=float, default=1.0)
    parser.add_argument("--rms_high_pct", type=float, default=99.0)
    parser.add_argument("--max_peak", type=float, default=0.99)
    parser.add_argument("--max_crest_db", type=float, default=None,
                        help="drop clips with a larger crest factor")
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--dry_run", action="store_true",
                        help="only count the clips; read no audio")
    args = parser.parse_args(argv)
    if args.manifest is None:
        args.manifest = args.data_root / "manifest.csv"
    if args.split_manifest is None:
        args.split_manifest = args.data_root / "split_manifest_icbhi.csv"
    if args.out is None:
        args.out = args.data_root / f"noise_bank_icbhi_fold{args.fold}.npz"
    return args


def main(argv=None):
    args = get_args(argv)
    manifest = pd.read_csv(args.manifest)
    first_wav = Path(str(manifest.wav_path.iloc[0]))
    if not first_wav.exists() and args.audio_dir is not None:
        manifest["wav_path"] = [
            str(args.audio_dir / f"{name}.wav")
            for name in manifest.file_name]
    if not args.split_manifest.exists():
        write_fold_manifest(manifest, args.split_manifest)
    train_ids, test_ids = read_fold_ids(args.split_manifest, args.fold)
    print(f"fold {args.fold}: train {len(train_ids):,} / test "
          f"{len(test_ids):,} recordings | clip {args.clip_sec:g} s, hop "
          f"{args.hop_sec:g} s, at most {args.max_per_id} per recording")

    clips, meta, empty_ids, background_sec = extract(
        manifest, train_ids, args)
    if args.dry_run:
        n_sources = meta.sample_id.nunique() if len(meta) else 0
        print(f"[dry run] background available: "
              f"{background_sec / 60:.1f} min")
        print(f"[dry run] clips: {len(meta):,} = "
              f"{len(meta) * args.clip_sec / 60:.1f} min from "
              f"{n_sources} of {len(train_ids)} recordings")
        print(f"[dry run] recordings without background: "
              f"{len(empty_ids):,}")
        return

    n_extracted = len(meta)
    clips, meta, removed = filter_clips(
        clips, meta, rms_low_pct=args.rms_low_pct,
        rms_high_pct=args.rms_high_pct, max_peak=args.max_peak,
        max_crest_db=args.max_crest_db)
    config = {key: (str(value) if isinstance(value, Path) else value)
              for key, value in vars(args).items()}
    config.update(dataset="ICBHI", target_sr=SAMPLE_RATE)
    source_ids = save_noise_bank(
        args.out, clips, meta, fold=args.fold, train_ids=train_ids,
        test_ids=test_ids, manifest_path=args.split_manifest,
        source_kind="icbhi_cycle_complement", config=config)

    print(f"clips extracted / kept : {n_extracted:,} / {len(meta):,} "
          f"(removed: {removed})")
    print(f"source recordings      : {len(source_ids):,} of "
          f"{len(train_ids):,}")
    print(f"total length           : "
          f"{len(meta) * args.clip_sec / 60:.1f} min")
    if empty_ids:
        print(f"recordings without background: {len(empty_ids):,}")
    print(f"saved                  : {args.out}")


if __name__ == "__main__":
    main()
