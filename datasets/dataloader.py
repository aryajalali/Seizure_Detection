from torch.utils.data import DataLoader, ConcatDataset, Subset, random_split
import torch
# from datasets import DATASET_REGISTRY 
from datasets.registry import DATASET_REGISTRY


def get_split(cfg):
    splits = cfg.dataset.splits
    exp = next(s for s in splits if s.experiment_id == cfg.experiment_id)

    target = list(exp.target)
    source = list(exp.source)

    if cfg.dataset.split_val_from_source:
        return source, None, target
    else:
        return source, list(exp.valid), target


def _balance_and_split(combined, datasets, cfg):
    """80/20 split carved from source patients (SWEC-style)."""
    try:
        labels = torch.cat([torch.as_tensor(ds.labels) for ds in datasets])
    except AttributeError:
        labels = torch.tensor([combined[i][1] for i in range(len(combined))])

    ictal_idx     = (labels == 1).nonzero(as_tuple=True)[0]
    non_ictal_idx = (labels == 0).nonzero(as_tuple=True)[0]

    rng  = torch.Generator().manual_seed(cfg.training.seed)
    perm = torch.randperm(len(non_ictal_idx), generator=rng)[:len(ictal_idx)]

    balanced_idx = torch.cat([ictal_idx, non_ictal_idx[perm]])
    balanced_ds  = Subset(combined, balanced_idx.tolist())

    val_len  = int(0.2 * len(balanced_ds))
    train_ds, val_ds = random_split(
        balanced_ds,
        [len(balanced_ds) - val_len, val_len],
        generator=rng
    )

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Balanced {len(ictal_idx)}:{len(ictal_idx)}")
    return train_ds, val_ds


def build_dataloader(cfg):
    dataset_class = DATASET_REGISTRY[cfg.dataset.name]
    source_ids, valid_ids, target_ids = get_split(cfg)
    batch_size = cfg.training.batch_size

    # --- Test loader (always) ---
    test_datasets = [dataset_class(pid, cfg, is_train=False) for pid in target_ids]
    test_loader   = DataLoader(ConcatDataset(test_datasets), batch_size=batch_size, shuffle=False)

    # --- Train/Val loaders ---
    source_datasets = [dataset_class(pid, cfg, is_train=True) for pid in source_ids]
    source_combined = ConcatDataset(source_datasets)

    if valid_ids is None:
        # SWEC: carve val out of source
        train_ds, val_ds = _balance_and_split(source_combined, source_datasets, cfg)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    else:
        # MAYO/FNUSA: explicit val patients
        train_ds     = source_combined
        valid_datasets = [dataset_class(pid, cfg, is_train=True) for pid in valid_ids]
        val_loader   = DataLoader(ConcatDataset(valid_datasets), batch_size=batch_size, shuffle=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    return train_loader, val_loader, test_loader