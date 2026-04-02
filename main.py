from __future__ import annotations
import random
import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from tqdm import tqdm
import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate

from datasets import build_dataloader
from exp_settings import get_experiment
from utils.io import save_results_csv
from utils.metrics import Metrics

import os

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, total_samples = 0.0, 0
    all_true, all_pred = [], []

    for x, y in tqdm(loader, desc="Batches", leave=False):
        x, y = x.to(device, dtype=torch.float32), y.to(device, dtype=torch.long)
        
        if is_train: optimizer.zero_grad()
        with torch.set_grad_enabled(is_train):
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        all_true.extend(y.cpu().tolist())
        all_pred.extend(torch.argmax(logits, dim=1).cpu().tolist())

    return total_loss / max(1, total_samples), all_true, all_pred

def calculate_ratio(dataloader):
    pos = sum((y == 1).sum().item() for _, y in tqdm(dataloader, desc="Calculating Positive Samples", leave=False))
    neg = sum((y == 0).sum().item() for _, y in tqdm(dataloader, desc="Calculating Negative Samples", leave=False))
    return pos / neg if neg > 0 else 1.0

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:

    seed_everything(cfg.training.seed)
    if not torch.cuda.is_available() and cfg.device != "cpu":
        print(f"Warning: CUDA not available, falling back to CPU. Training may be significantly slower.")
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    
    # exp = get_experiment(cfg.test_patient_id)

    train_loader, val_loader, test_loader = build_dataloader(cfg)

    # 3. Model (Hydra instantiates based on _target_)
    model = instantiate(cfg.model).to(device)


    ckpt_dir = os.path.join(cfg.checkpoint.path, f"EX{cfg.experiment_id:02d}")
    ckpt_path = os.path.join(ckpt_dir, "best_model.pt")

    if cfg.checkpoint.enabled:
        os.makedirs(ckpt_dir, exist_ok=True)

    train_ratio = calculate_ratio(train_loader)
    val_ratio = calculate_ratio(val_loader)
    test_ratio = calculate_ratio(test_loader)

    print(f"Positive to Negative Ratio in Training Set: {train_ratio:.4f}")
    print(f"Positive to Negative Ratio in Validation Set: {val_ratio:.4f}")
    print(f"Positive to Negative Ratio in Test Set: {test_ratio:.4f}")

    criterion = nn.CrossEntropyLoss(weight=torch.Tensor([train_ratio, 1.0]).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate, weight_decay=1e-5)
    metrics = Metrics(positive_label=cfg.metrics.positive_label, zero_division=cfg.metrics.zero_division)

    best_val_f1 = None
    best_state = None

    if cfg.checkpoint.load and os.path.exists(ckpt_path):
        print(f"Loading checkpoint from {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        if cfg.checkpoint.load:
            print(f"No checkpoint found at {ckpt_path}. Starting training from scratch.")
        best_val_f1 = -1.0

        for epoch in range(1, cfg.training.epochs + 1):
            train_loss, y_t, y_p = run_epoch(model, train_loader, criterion, device, optimizer)
            train_scores = metrics.evaluate(y_t, y_p)

            val_f1 = 0.0
            if val_loader:
                _, y_vt, y_vp = run_epoch(model, val_loader, criterion, device)
                val_scores = metrics.evaluate(y_vt, y_vp)
                val_f1 = val_scores["f1_score"]

            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_state = deepcopy(model.state_dict())
                if cfg.checkpoint.enabled:
                    torch.save(best_state, ckpt_path)
                    print(f"Saved new best model with F1: {best_val_f1:.4f} at {ckpt_path}")
            
            print(f"Epoch {epoch} | Train F1: {train_scores['f1_score']:.4f} | Val F1: {val_f1:.4f}")

        model.load_state_dict(best_state) 

    if cfg.two_step.active:
        print("\n--- Running Two-Step Inference on Test Set ---")
        model._calculate_threshold(test_loader) 


    test_loss, y_tt, y_tp = run_epoch(model, test_loader, criterion, device)

    # if model.total_count > 0:
    #     pct = 100.0 * model.gated_count / model.total_count
    #     print(f"Gated: {model.gated_count}/{model.total_count} ({pct:.1f}%)")

    test_scores = metrics.evaluate(y_tt, y_tp, metadata=None)

    # test_scores['gated_percentage'] = pct if model.total_count > 0 else 0.0
    
    print(f"\nFinal Test Results for Experiment {cfg.experiment_id}:")
    print(f"F1: {test_scores['f1_score']:.4f} | Acc: {test_scores['accuracy']:.4f}")


    if best_val_f1 is not None:
        test_scores['best_val_f1'] = best_val_f1

    save_results_csv(
        all_results=[test_scores],
        avg_results=test_scores,
        std_results={k: 0.0 for k in test_scores},
        output_path=f"{cfg.results_path}/experiment_{cfg.experiment_id}.csv",
        cfg=cfg,
    )

if __name__ == "__main__":
    main()