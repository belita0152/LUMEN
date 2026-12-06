"""Training and evaluation loop shared by all datasets.

Protocol (train / validation / test = 5:1:4):

1. Train with background noise mixed into the input. The denoiser
   reconstructs the clean waveform and the classifier predicts the
   label from the denoised waveform.
2. After every epoch evaluate on validation and keep the checkpoint
   with the best validation metric.
3. Evaluate the test split once with the kept checkpoint.
4. Optionally search a per-class decision bias on validation and apply
   it to the test predictions (reported separately as "calibrated").
"""
import json
import random
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data.noise_bank import NoiseBank, verify_noise_bank
from .data.splits import read_fold_ids
from .losses import LumenLoss
from .metrics import classification_metrics, metrics_to_csv, print_final_table
from .models import LUMEN, LumenConfig
from .operating_point import biased_predictions, search_class_bias
from .optim import build_optimizer, build_scheduler, describe_groups
from .signal import energy_ratio_db, mix_at_snr, si_sdr


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _grad_scaler(enabled: bool):
    if hasattr(torch.amp, "GradScaler"):  # torch >= 2.3
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class Trainer:
    """Train LUMEN on one fold and report validation / test results.

    Args:
        args: Parsed command-line options (see ``lumen.cli``).
        train_dataset, validation_dataset, test_dataset: Datasets that
            yield ``(waveform [1, T], label)`` and expose ``sample_ids``,
            ``class_counts`` and ``class_weights(num_classes)``.
        class_names: Class names in label order.
    """

    def __init__(self, args, train_dataset, validation_dataset,
                 test_dataset, class_names: Sequence[str]):
        self.args = args
        self.class_names = list(class_names)[:args.num_classes]
        self.device = torch.device(
            args.device if torch.cuda.is_available() else "cpu")
        self.save_dir = Path(args.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Noise is injected whenever the denoiser is trained, unless
        # --noise_aug / --no-noise_aug says otherwise.
        self.denoise = not args.no_denoise
        self.noise_aug = (self.denoise if args.noise_aug is None
                          else bool(args.noise_aug))
        self.need_noise = self.denoise or self.noise_aug
        if self.denoise and not self.noise_aug:
            print("[warn] the denoiser is on but no noise is injected: "
                  "its input equals its target, so it learns the identity")

        pin_memory = self.device.type == "cuda"
        self.train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            drop_last=True, num_workers=args.num_workers,
            pin_memory=pin_memory)
        self.validation_loader = DataLoader(
            validation_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin_memory)
        self.test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin_memory)

        self.noise_bank = None
        if self.need_noise:
            heldout_ids = (set(validation_dataset.sample_ids)
                           | set(test_dataset.sample_ids))
            self.noise_bank = self._load_noise_bank(heldout_ids)

        self.model_config = LumenConfig(
            num_classes=args.num_classes, views=tuple(args.views),
            dropout=args.dropout, use_denoiser=self.denoise,
            ast_pretrained=args.ast_pretrained,
            ast_grad_checkpoint=args.ast_grad_ckpt)
        self.core = LUMEN(self.model_config).to(self.device)
        self.model: nn.Module = self.core
        if self.device.type == "cuda" and torch.cuda.device_count() > 1:
            print(f"[model] DataParallel on {torch.cuda.device_count()} GPUs")
            self.model = nn.DataParallel(self.core)
        n_params = sum(p.numel() for p in self.core.parameters())
        print(f"[model] {self.core.trunk.describe()}")
        print(f"[model] views={self.core.views} "
              f"head_input={self.core.classifier.head_input_dim} "
              f"params={n_params:,}")

        class_weights = None
        if args.use_class_weight:
            class_weights = train_dataset.class_weights(args.num_classes)
        stft_fmax_hz = args.stft_fmax_hz
        if stft_fmax_hz is not None and stft_fmax_hz <= 0:
            stft_fmax_hz = None
        self.loss_fn = LumenLoss(
            class_weights=class_weights, use_denoiser=self.denoise,
            w_rec=args.w_rec, w_cls=args.w_cls, w_l1=args.w_l1,
            w_stft=args.w_stft, stft_fmax_hz=stft_fmax_hz).to(self.device)

        self.optimizer = build_optimizer(
            self.core, lr=args.lr, ast_lr=args.ast_lr,
            weight_decay=args.weight_decay)
        self.scheduler = build_scheduler(
            self.optimizer, args.epochs, warmup_epochs=args.warmup_epochs)
        print(f"[optim] {describe_groups(self.optimizer)} | warmup "
              f"{args.warmup_epochs} + cosine, {args.epochs} epochs")
        self.amp = self.device.type == "cuda" and args.amp
        self.scaler = _grad_scaler(self.amp)
        self._last_scores = None
        self._last_preds = None

    # ------------------------------------------------------------- setup
    def _load_noise_bank(self, heldout_ids) -> NoiseBank:
        args = self.args
        if not Path(args.noise_bank).exists():
            raise FileNotFoundError(
                f"noise bank not found: {args.noise_bank}; build it with "
                "scripts/build_noise_bank_*.py")
        train_ids, test_ids = read_fold_ids(args.split_manifest, args.fold)
        verify_noise_bank(args.noise_bank, args.fold, train_ids, test_ids)
        bank = NoiseBank(args.noise_bank, seed=args.seed)
        # The bank comes from the outer train split; drop the clips of
        # the recordings that were moved to validation.
        bank.exclude_sources(heldout_ids)
        leaked = bank.check_leakage(heldout_ids)
        if leaked:
            raise RuntimeError(
                f"noise bank leaks {len(leaked)} validation/test "
                f"recordings: {leaked[:10]}")
        return bank

    # ------------------------------------------------------------- noise
    def _mix_noise(self, clean: torch.Tensor, snr_db=None):
        """Return ``(noisy waveform, noise)`` for a clean batch."""
        batch, _, n_samples = clean.shape
        noise = torch.as_tensor(
            self.noise_bank.sample(n_samples, batch=batch),
            dtype=torch.float32, device=clean.device).unsqueeze(1)
        if snr_db is None:
            span = self.args.snr_max - self.args.snr_min
            snr_db = (torch.rand(batch, device=clean.device) * span
                      + self.args.snr_min)
        return mix_at_snr(clean, noise, snr_db), noise

    def _apply_noise_ratio(self, clean: torch.Tensor,
                           noisy: torch.Tensor) -> torch.Tensor:
        """Keep the noisy input for a share ``augmentation`` of samples."""
        ratio = float(self.args.augmentation)
        if ratio >= 1.0:
            return noisy
        if ratio <= 0.0:
            return clean
        use_noisy = torch.rand(clean.size(0), 1, 1,
                               device=clean.device) < ratio
        return torch.where(use_noisy, noisy, clean)

    # ------------------------------------------------------------- train
    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        args = self.args
        self.model.train()
        total = total_rec = total_cls = 0.0
        n_seen = 0
        predictions, labels = [], []
        for batch_index, (data, target) in enumerate(self.train_loader, 1):
            self.optimizer.zero_grad(set_to_none=True)
            clean = data.to(torch.float32).to(self.device, non_blocking=True)
            y = target.long().to(self.device, non_blocking=True)
            if self.noise_aug:
                with torch.no_grad():
                    noisy, _ = self._mix_noise(clean)
                    x_in = self._apply_noise_ratio(clean, noisy)
            else:
                x_in = clean
            with torch.autocast(device_type=self.device.type,
                                enabled=self.amp):
                x_hat, logits = self.model(x_in)
                loss, loss_rec, loss_cls = self.loss_fn(
                    x_hat, clean, logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite loss at epoch {epoch}, batch {batch_index}")
            self.scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                # Under AMP a non-finite step is skipped by the scaler.
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), args.grad_clip,
                    error_if_nonfinite=not self.amp)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            batch_size = clean.size(0)
            predictions.append(logits.detach().float().argmax(dim=1).cpu())
            labels.append(y.cpu())
            total += float(loss.detach()) * batch_size
            total_rec += float(loss_rec.detach()) * batch_size
            total_cls += float(loss_cls.detach()) * batch_size
            n_seen += batch_size
            if (args.max_train_batches
                    and batch_index >= args.max_train_batches):
                break
        self.scheduler.step()

        n_seen = max(n_seen, 1)
        out = {"train_loss": total / n_seen, "train_rec": total_rec / n_seen,
               "train_cls": total_cls / n_seen}
        if labels:
            metrics = classification_metrics(
                torch.cat(predictions).numpy(), torch.cat(labels).numpy(),
                num_classes=args.num_classes)
            print(f"[train {epoch:03d}] loss={out['train_loss']:.4f} "
                  f"acc={metrics['accuracy'] * 100:.2f} "
                  f"f1={metrics['f1_macro'] * 100:.2f} "
                  f"se={metrics['sensitivity_macro'] * 100:.2f} "
                  f"sp={metrics['specificity_macro'] * 100:.2f} "
                  f"icbhi={metrics['score_icbhi'] * 100:.2f} "
                  f"(se {metrics['se_icbhi'] * 100:.2f} / "
                  f"sp {metrics['sp_icbhi'] * 100:.2f})")
            out.update({f"train_cls_{key}": value
                        for key, value in metrics.items()
                        if np.isscalar(value)})
        return out

    # -------------------------------------------------------------- eval
    @torch.inference_mode()
    def evaluate(self, loader, tag: str):
        """Evaluate on clean inputs; also measure denoising at a fixed SNR.

        Returns ``(scalar results, classification metrics)``. The random
        state is saved and restored, and the evaluation noise is always
        drawn from the same seed, so evaluating does not change what the
        next training epoch sees.
        """
        args = self.args
        self.model.eval()
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = (torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None)
        bank_rng = self.noise_bank.rng if self.need_noise else None
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        if self.need_noise:
            self.noise_bank.rng = np.random.default_rng(args.seed)

        sums = {"cls_loss": 0.0}
        if self.denoise:
            sums.update(si_sdr_in=0.0, si_sdr_out=0.0, l1=0.0,
                        identity_si_sdr=0.0)
        suppression = retention = 0.0
        n_seen = n_batches = 0
        predictions, labels, probabilities = [], [], []
        for batch_index, (data, target) in enumerate(loader, 1):
            clean = data.to(torch.float32).to(self.device, non_blocking=True)
            y = target.long().to(self.device, non_blocking=True)
            x_identity, logits = self.model(clean)
            batch_size = clean.size(0)
            sums["cls_loss"] += (
                float(self.loss_fn.criterion(logits, y)) * batch_size)
            n_seen += batch_size
            predictions.append(logits.argmax(dim=1).cpu())
            labels.append(y.cpu())
            probabilities.append(torch.softmax(logits.float(), dim=1).cpu())
            if self.denoise:
                snr = torch.full((batch_size,), args.eval_snr,
                                 device=self.device)
                noisy, noise = self._mix_noise(clean, snr_db=snr)
                x_hat, _ = self.model(noisy)
                sums["si_sdr_in"] += (
                    si_sdr(noisy, clean).mean().item() * batch_size)
                sums["si_sdr_out"] += (
                    si_sdr(x_hat, clean).mean().item() * batch_size)
                sums["l1"] += (x_hat - clean).abs().mean().item() * batch_size
                suppression += energy_ratio_db(self.core.dunet, noise)
                retention += -energy_ratio_db(self.core.dunet, clean)
                sums["identity_si_sdr"] += (
                    si_sdr(x_identity, clean).mean().item() * batch_size)
                n_batches += 1
            if args.max_eval_batches and batch_index >= args.max_eval_batches:
                break

        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        if self.need_noise:
            self.noise_bank.rng = bank_rng

        results = {key: value / max(n_seen, 1)
                   for key, value in sums.items()}
        if self.denoise:
            results["si_sdri"] = results["si_sdr_out"] - results["si_sdr_in"]
            results["noise_suppression_db"] = suppression / max(n_batches, 1)
            results["signal_retention_db"] = retention / max(n_batches, 1)
        y_pred = torch.cat(predictions).numpy()
        y_true = torch.cat(labels).numpy()
        y_prob = torch.cat(probabilities).numpy()
        self._last_scores = (y_prob, y_true)
        self._last_preds = y_pred
        metrics = classification_metrics(
            y_pred, y_true, num_classes=args.num_classes, probs=y_prob)
        results.update({f"cls_{key}": value
                        for key, value in metrics.items()
                        if not isinstance(value, list)})

        head = f"[{tag}] "
        print(head
              + f"acc={metrics['accuracy'] * 100:.2f} "
                f"f1={metrics['f1_macro'] * 100:.2f} "
                f"se={metrics['sensitivity_macro'] * 100:.2f} "
                f"sp={metrics['specificity_macro'] * 100:.2f} "
                f"icbhi={metrics['score_icbhi'] * 100:.2f} "
                f"auroc={metrics['auroc_macro']:.3f} "
                f"auprc={metrics['auprc_macro']:.3f}")
        if self.denoise:
            print(" " * len(head)
                  + f"si-sdri={results['si_sdri']:+.2f} dB "
                    f"noise_supp={results['noise_suppression_db']:+.2f} dB "
                    f"sig_retain={results['signal_retention_db']:+.2f} dB "
                    f"identity={results['identity_si_sdr']:+.1f} dB")
        return results, metrics

    # --------------------------------------------------------------- run
    def _calibrated_test(self, val_probs, val_labels, test_probs,
                         test_labels) -> None:
        """Search the class bias on validation, apply it once to test."""
        args = self.args
        grid = np.arange(args.op_bias_min, args.op_bias_max + 1e-9,
                         args.op_bias_step)
        bias, info = search_class_bias(
            val_probs, val_labels, classes=list(range(1, args.num_classes)),
            objective=args.op_objective, n_se_drop=args.op_n_se_drop,
            grid=grid)
        base, final = info["base"], info["final"]
        print("\n" + "=" * 78)
        print(f"OPERATING POINT (bias searched on validation, objective "
              f"{args.op_objective}, Normal Se may drop "
              f"{args.op_n_se_drop:g} points)")
        print("  bias: " + ", ".join(
            f"{name[0]}={value:+.2f}"
            for name, value in zip(self.class_names, bias)))
        print(f"  validation {args.op_objective}: "
              f"{base[args.op_objective] * 100:.2f} -> "
              f"{final[args.op_objective] * 100:.2f}")
        print("=" * 78)

        # Probabilities are passed unchanged: AUROC / AUPRC stay the same.
        metrics = classification_metrics(
            biased_predictions(test_probs, bias), test_labels,
            num_classes=args.num_classes, probs=test_probs)
        name = f"{args.model_name}_calibrated"
        print_final_table(metrics, self.class_names, name)
        metrics_to_csv(metrics, self.save_dir / f"{name}_final_table.csv",
                       self.class_names)
        with open(self.save_dir / f"{name}_bias.json", "w",
                  encoding="utf-8") as handle:
            json.dump({"bias": dict(zip(self.class_names, bias.tolist())),
                       "objective": args.op_objective,
                       "n_se_drop": args.op_n_se_drop,
                       "val_before": base[args.op_objective],
                       "val_after": final[args.op_objective]},
                      handle, ensure_ascii=False, indent=2)

    def _save_checkpoint(self, path: Path, epoch: int, best: float) -> None:
        torch.save({"model": self.core.state_dict(),
                    "args": vars(self.args),
                    "denoise": self.denoise,
                    "noise_aug": self.noise_aug,
                    "epoch": epoch,
                    "select_on": "validation",
                    "best_metric": self.args.best_metric,
                    "best_value": best}, path)

    def run(self):
        args = self.args
        name = args.model_name
        key = f"val_cls_{args.best_metric}"
        checkpoint_path = self.save_dir / f"{name}_best.pt"
        results, best, best_epoch, stale_epochs = [], -1e9, -1, 0
        n_epochs = args.epochs
        print(f"[protocol] checkpoint selected by validation "
              f"{args.best_metric}; test evaluated once at the end")

        if args.eval_only:
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"--eval_only needs a checkpoint: {checkpoint_path}")
            saved = torch.load(checkpoint_path, map_location="cpu",
                               weights_only=True)
            best_epoch, best = int(saved["epoch"]), float(saved["best_value"])
            n_epochs = 0
            print(f"[eval_only] using {checkpoint_path} (epoch {best_epoch})")

        for epoch in range(1, n_epochs + 1):
            row = {"epoch": epoch, **self.train_one_epoch(epoch)}
            validation, _ = self.evaluate(self.validation_loader,
                                          tag=f"val {epoch:03d}")
            row.update({f"val_{k}": v for k, v in validation.items()})
            results.append(row)
            if row[key] > best + args.early_stopping_min_delta:
                best, best_epoch, stale_epochs = row[key], epoch, 0
                self._save_checkpoint(checkpoint_path, epoch, best)
            else:
                stale_epochs += 1
            if (args.early_stopping_patience > 0
                    and stale_epochs >= args.early_stopping_patience):
                print(f"[early stop] no validation improvement for "
                      f"{stale_epochs} epochs; best epoch {best_epoch}")
                break

        if not args.eval_only:
            pd.DataFrame(results).to_csv(
                self.save_dir / f"{name}_metrics.csv", index=False,
                encoding="utf-8-sig")
        if best_epoch < 0:
            print("[warn] no epoch was run; nothing to report")
            return results

        saved = torch.load(checkpoint_path, map_location=self.device,
                           weights_only=True)
        self.core.load_state_dict(saved["model"])
        print("\n" + "=" * 78)
        print(f"FINAL: epoch {best_epoch} (validation {args.best_metric} = "
              f"{best * 100:.2f}), single test evaluation")
        print("=" * 78)
        self.evaluate(self.validation_loader, tag="best val")
        val_probs, val_labels = self._last_scores
        np.savez_compressed(
            self.save_dir / f"{name}_best_val_scores.npz",
            probs=val_probs, labels=val_labels, epoch=best_epoch,
            class_names=np.array(self.class_names))
        _, test_metrics = self.evaluate(self.test_loader, tag="test")
        test_probs, test_labels = self._last_scores
        np.savez_compressed(
            self.save_dir / f"{name}_best_scores.npz",
            probs=test_probs, labels=test_labels, epoch=best_epoch,
            class_names=np.array(self.class_names),
            best_metric=args.best_metric, best_value=best,
            selection_split="validation")
        print_final_table(test_metrics, self.class_names, name)
        metrics_to_csv(test_metrics, self.save_dir / f"{name}_final_table.csv",
                       self.class_names)
        if args.op_bias:
            self._calibrated_test(val_probs, val_labels, test_probs,
                                  test_labels)
        print(f"saved to {self.save_dir}")
        return results
