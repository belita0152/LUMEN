"""Build the SNUCH noise bank of one fold.

Noise clips are cut from the full-length *training* recordings, outside
every cycle annotated in the label workbook:

    python scripts/build_noise_bank_snuch.py --fold 1 \\
        --wav_dir data/snuch/wav --label_dir data/snuch/labels

Inputs:
    <wav_dir>/**/<sample_id>.wav        full recordings
    <label_dir>/<sample_id> - *.xlsx    cycle start / end times
    <split_manifest>                    fold, sample_id, split

Output: ``<data_root>/noise_bank_fold<FOLD>.npz``.
"""
import argparse
import hashlib
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import soundfile as sf

from lumen.data.noise_extraction import (
    SAMPLE_RATE, background_intervals, candidate_starts, clip_record,
    filter_clips, save_noise_bank, select_clips)
from lumen.data.snuch import CYCLE_SHEET_NAMES, index_label_files
from lumen.data.splits import read_fold_ids

START_COLUMNS = ("cycle_start_time", "start_time", "cycle_start", "start")
END_COLUMNS = ("cycle_end_time", "end_time", "cycle_end", "end")


def _identical_files(paths: Sequence[Path]) -> bool:
    """True if all files have the same size and SHA-256 digest."""
    if len({path.stat().st_size for path in paths}) != 1:
        return False
    digests = set()
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digests.add(digest.digest())
    return len(digests) == 1


def index_wav_files(wav_dir: Path) -> Dict[str, Path]:
    """Map ``sample_id`` to its full recording.

    If a recording exists more than once, the copy inside the folder
    named after the recording date is used; otherwise the copies must
    be byte-identical.
    """
    if not wav_dir.is_dir():
        raise FileNotFoundError(f"recording directory not found: {wav_dir}")
    candidates: Dict[str, List[Path]] = {}
    for path in sorted(wav_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".wav":
            candidates.setdefault(path.stem.strip(), []).append(path)
    if not candidates:
        raise RuntimeError(f"no .wav file under {wav_dir}")

    wav_paths, unresolved = {}, {}
    for sample_id, paths in candidates.items():
        if len(paths) == 1:
            wav_paths[sample_id] = paths[0]
            continue
        recording_date = sample_id.split("_", 1)[0]
        in_date_folder = [
            path for path in paths
            if recording_date in path.relative_to(wav_dir).parts[:-1]]
        if len(in_date_folder) == 1:
            wav_paths[sample_id] = in_date_folder[0]
        elif _identical_files(paths):
            wav_paths[sample_id] = sorted(paths)[0]
        else:
            unresolved[sample_id] = [str(path) for path in paths]
    if unresolved:
        raise RuntimeError(
            f"ambiguous duplicate recordings: {unresolved}")
    return wav_paths


def _pick_column(columns, candidates: Sequence[str]):
    normalized = {str(column).strip().lower(): column for column in columns}
    for name in candidates:
        if name.lower() in normalized:
            return normalized[name.lower()]
    return None


def read_cycle_intervals(workbook_path: Path) -> List[Tuple[float, float]]:
    """All annotated cycles ``(start, end)`` in seconds, any label."""
    workbook = pd.ExcelFile(workbook_path)
    sheets = [name for name in CYCLE_SHEET_NAMES
              if name in workbook.sheet_names]
    sheets += [name for name in workbook.sheet_names if name not in sheets]
    for sheet in sheets:
        try:
            frame = workbook.parse(sheet)
        except Exception:
            continue
        start_column = _pick_column(frame.columns, START_COLUMNS)
        end_column = _pick_column(frame.columns, END_COLUMNS)
        if start_column is None or end_column is None:
            continue
        intervals = []
        for start, end in frame[[start_column, end_column]].itertuples(
                index=False, name=None):
            if pd.isna(start) or pd.isna(end):
                continue
            start, end = float(start), float(end)
            if math.isfinite(start) and math.isfinite(end) and end > start:
                intervals.append((start, end))
        return sorted(intervals)
    raise RuntimeError(f"no cycle time columns in {workbook_path}")


def load_recording(path: Path) -> Tuple[np.ndarray, int]:
    """Mono float32 waveform at 16 kHz and the original sampling rate."""
    waveform, sample_rate = sf.read(str(path), always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise RuntimeError(f"empty or invalid recording: {path}")
    if int(sample_rate) != SAMPLE_RATE:
        import librosa
        waveform = librosa.resample(
            waveform, orig_sr=int(sample_rate),
            target_sr=SAMPLE_RATE).astype(np.float32)
    return waveform, int(sample_rate)


def extract(train_ids, wav_paths, label_paths, args):
    """Cut background clips from every training recording."""
    clip_samples = int(round(args.clip_sec * SAMPLE_RATE))
    hop_samples = int(round(args.hop_sec * SAMPLE_RATE))
    rng = np.random.default_rng(args.seed)
    clips, rows, empty_ids = [], [], []
    for index, sample_id in enumerate(train_ids, start=1):
        wav_path = Path(wav_paths[sample_id])
        waveform, original_rate = load_recording(wav_path)
        total_sec = len(waveform) / SAMPLE_RATE
        cycles = read_cycle_intervals(Path(label_paths[sample_id]))
        gaps = background_intervals(
            cycles, total_sec, args.edge_margin_sec,
            min_gap_sec=max(args.min_gap_sec, args.clip_sec))
        starts = candidate_starts(gaps, clip_samples, hop_samples)
        selected = select_clips(waveform, starts, clip_samples,
                                args.max_per_id, rng)
        for start, clip, rms, peak in selected:
            clips.append(clip)
            rows.append(clip_record(
                sample_id, wav_path.resolve(), start, clip_samples, rms,
                peak, n_cycles=len(cycles),
                recording_sec=round(total_sec, 6),
                original_sr=original_rate,
                source_kind="full_recording_wav"))
        if not selected:
            empty_ids.append(sample_id)
        if index % 25 == 0 or index == len(train_ids):
            print(f"  [{index:>3}/{len(train_ids)}] {sample_id}  "
                  f"clips so far: {len(clips):,}")
    if not clips:
        raise RuntimeError(
            "no background clip found; check the cycle times and "
            "--clip_sec / --edge_margin_sec")
    return np.stack(clips), pd.DataFrame(rows), empty_ids


def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build the SNUCH noise bank of one fold.")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--data_root", type=Path, default=Path("data/snuch"))
    parser.add_argument("--wav_dir", type=Path, default=None,
                        help="full recordings (default: <data_root>/wav)")
    parser.add_argument("--label_dir", type=Path, default=None,
                        help="default: <data_root>/labels")
    parser.add_argument("--split_manifest", type=Path, default=None,
                        help="default: <data_root>/split_manifest.csv")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: <data_root>/noise_bank_fold<FOLD>.npz")
    parser.add_argument("--clip_sec", type=float, default=2.0)
    parser.add_argument("--hop_sec", type=float, default=None,
                        help="spacing of clip candidates (default: "
                             "clip_sec, i.e. no overlap)")
    parser.add_argument("--max_per_id", type=int, default=8,
                        help="maximum number of clips per recording")
    parser.add_argument("--edge_margin_sec", type=float, default=0.1)
    parser.add_argument("--min_gap_sec", type=float, default=0.5)
    parser.add_argument("--rms_low_pct", type=float, default=1.0)
    parser.add_argument("--rms_high_pct", type=float, default=99.0)
    parser.add_argument("--max_peak", type=float, default=0.99)
    parser.add_argument("--max_crest_db", type=float, default=None,
                        help="drop clips with a larger crest factor")
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.hop_sec is None:
        args.hop_sec = args.clip_sec
    if args.clip_sec <= 0 or args.hop_sec <= 0:
        parser.error("--clip_sec and --hop_sec must be positive")
    if args.max_per_id < 1:
        parser.error("--max_per_id must be >= 1")
    if not 0 <= args.rms_low_pct < args.rms_high_pct <= 100:
        parser.error("RMS percentiles need 0 <= low < high <= 100")
    if args.wav_dir is None:
        args.wav_dir = args.data_root / "wav"
    if args.label_dir is None:
        args.label_dir = args.data_root / "labels"
    if args.split_manifest is None:
        args.split_manifest = args.data_root / "split_manifest.csv"
    if args.out is None:
        args.out = args.data_root / f"noise_bank_fold{args.fold}.npz"
    return args


def main(argv=None):
    args = get_args(argv)
    if args.out.exists() and not args.overwrite:
        raise FileExistsError(
            f"{args.out} exists; pass --overwrite to replace it")
    manifest_path = args.split_manifest.resolve()
    train_ids, test_ids = read_fold_ids(manifest_path, args.fold)
    wav_paths = index_wav_files(args.wav_dir.resolve())
    label_paths = index_label_files(args.label_dir.resolve())
    missing_wav = [i for i in train_ids if i not in wav_paths]
    missing_label = [i for i in train_ids if i not in label_paths]
    if missing_wav or missing_label:
        raise RuntimeError(
            f"training recordings without audio: {missing_wav}; "
            f"without labels: {missing_label}")
    print(f"fold {args.fold}: train {len(train_ids)} / test "
          f"{len(test_ids)} recordings | clip {args.clip_sec:g} s, hop "
          f"{args.hop_sec:g} s, at most {args.max_per_id} per recording")

    clips, meta, empty_ids = extract(train_ids, wav_paths, label_paths, args)
    n_extracted = len(meta)
    clips, meta, removed = filter_clips(
        clips, meta, rms_low_pct=args.rms_low_pct,
        rms_high_pct=args.rms_high_pct, max_peak=args.max_peak,
        max_crest_db=args.max_crest_db)
    config = {key: (str(value) if isinstance(value, Path) else value)
              for key, value in vars(args).items()}
    config.update(source_kind="full_recording_wav", target_sr=SAMPLE_RATE)
    source_ids = save_noise_bank(
        args.out, clips, meta, fold=args.fold, train_ids=train_ids,
        test_ids=test_ids, manifest_path=manifest_path,
        source_kind="full_recording_wav", config=config)

    print(f"clips extracted / kept : {n_extracted:,} / {len(meta):,} "
          f"(removed: {removed})")
    print(f"source recordings      : {len(source_ids):,} of "
          f"{len(train_ids):,}")
    print(f"total length           : "
          f"{len(meta) * args.clip_sec / 60:.1f} min")
    if empty_ids:
        print(f"recordings without background: {len(empty_ids)}")
    print(f"saved                  : {args.out}")


if __name__ == "__main__":
    main()
