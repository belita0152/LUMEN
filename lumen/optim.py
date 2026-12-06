"""Optimizer parameter groups and learning-rate schedule."""
import math

import torch
import torch.nn as nn


def _no_weight_decay(name: str, param: torch.Tensor) -> bool:
    """Biases, norms, tokens and position embeddings are not decayed."""
    return (param.ndim <= 1 or name.endswith("cls_token")
            or name.endswith("dist_token") or "pos_embed" in name)


def build_optimizer(model: nn.Module, lr: float, ast_lr: float,
                    weight_decay: float) -> torch.optim.Optimizer:
    """AdamW with a smaller learning rate for the pretrained AST.

    Groups: ``ast`` / ``ast_nodecay`` (``ast_lr``), ``dunet`` and
    ``classifier`` (``lr``). Frozen parameters are left out.
    """
    groups = []

    def add_group(name, params, group_lr, group_decay):
        params = [p for p in params if p.requires_grad]
        if params:
            groups.append({"params": params, "lr": group_lr,
                           "weight_decay": group_decay, "name": name})

    vit = model.trunk.vit
    decay, no_decay = [], []
    for name, param in vit.named_parameters():
        (no_decay if _no_weight_decay(name, param) else decay).append(param)
    add_group("ast", decay, ast_lr, weight_decay)
    add_group("ast_nodecay", no_decay, ast_lr, 0.0)

    vit_ids = {id(p) for p in vit.parameters()}
    dunet = getattr(model, "dunet", None)
    dunet_ids = ({id(p) for p in dunet.parameters()}
                 if dunet is not None else set())
    add_group("dunet",
              [p for p in model.parameters() if id(p) in dunet_ids],
              lr, weight_decay)
    add_group("classifier",
              [p for p in model.parameters()
               if id(p) not in dunet_ids and id(p) not in vit_ids],
              lr, weight_decay)
    if not groups:
        raise RuntimeError("no trainable parameters")
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer: torch.optim.Optimizer, epochs: int,
                    warmup_epochs: int = 0):
    """Per-epoch schedule: linear warm-up, then cosine decay to zero.

    With ``warmup_epochs=0`` the values equal
    ``CosineAnnealingLR(T_max=epochs)``.
    """
    epochs = max(1, int(epochs))
    warmup = max(0, min(int(warmup_epochs), epochs - 1))

    def factor(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / warmup
        span = max(1, epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup) / span))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def describe_groups(optimizer: torch.optim.Optimizer) -> str:
    return ", ".join(
        f"{group.get('name', index)} lr={group['lr']:.2e} "
        f"wd={group['weight_decay']:g} "
        f"({sum(p.numel() for p in group['params']):,})"
        for index, group in enumerate(optimizer.param_groups))
