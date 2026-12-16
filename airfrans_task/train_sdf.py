import os
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
import wandb
import pyoche as pch
import hydra
from omegaconf import DictConfig, OmegaConf
from torch_geometric.loader import DataLoader

# allow imports of your project
import sys
sys.path.append(str(Path(__file__).parents[1]))
import airfrans as af
from dataset import SDFDataset, subsample_dataset
from src.utils_training import graph_outer_step
from src.load_models import create_inr_instance
from geometry import encode_geometries


@hydra.main(config_path=".", config_name="config_sdf.yaml")
def main(cfg: DictConfig) -> None:
    os.environ["WANDB__SERVICE_WAIT"] = "300"
    # —── Setup wandb and device
    wandb.init(
        project=cfg.wandb.project,
        config=OmegaConf.to_container(cfg, resolve=True)
    )
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_default_dtype(torch.float32)

    # ───── Create timestamped results directory ─────────────────────────────────
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    base = Path(cfg.output_dir)
    results_dir = base / 'trainings' / f"training_sdf_{timestamp}"
    results_dir.mkdir(parents=True, exist_ok=True)

    # save config for reproducibility
    with open(results_dir / 'config.yaml', 'w') as f:
        yaml.dump(OmegaConf.to_container(cfg, resolve=True), f)

    # —── Data loading
    train_data, train_names = af.dataset.load(root=cfg.dataset.root_path, task=cfg.dataset.task, train=True)
    test_data, test_names = af.dataset.load(root=cfg.dataset.root_path, task=cfg.dataset.task, train=False)
    train_dataset = SDFDataset(train_data, train_names, is_train=True)
    test_dataset = SDFDataset(test_data, test_names, is_train=False, coef_norm=train_dataset.coef_norm)
    train_ds = train_dataset.processed_dataset
    test_ds = test_dataset.processed_dataset
    n_train = len(train_ds)
    n_test  = len(test_ds)

    # —── Build INR model
    inr_model = create_inr_instance(
        cfg,
        input_dim  = cfg.inr.input_dim,
        output_dim = cfg.inr.output_dim,
        device     = device
    )
    inr_model.to(device)

    # —── Optimizer & hyper‐lr for alpha
    alpha_in = nn.Parameter(torch.Tensor([cfg.optim.lr_code]).to(device))
    optimizer = torch.optim.AdamW([
        {"params": inr_model.parameters()},
        {"params": alpha_in, "lr": cfg.optim.meta_lr_code, "weight_decay": 0},
    ], lr=cfg.optim.lr_inr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.99,
        patience=200, verbose=True, min_lr=1e-5
    )

    # —── Training loop
    best_val = float('inf')
    for epoch in tqdm(range(cfg.optim.epochs), desc="Epoch"):
        # --- TRAIN ---
        inr_model.train()
        train_loss = 0.0

        train_loader = DataLoader(
            subsample_dataset(train_ds, cfg.optim.num_points),
            batch_size=cfg.optim.batch_size,
            shuffle=True
        )

        for batch in train_loader:
            batch = batch.to(device)
            batch.modulations = torch.zeros(
                cfg.optim.batch_size, cfg.inr.latent_dim, device=device
            )

            out = graph_outer_step(
                inr_model, batch,
                cfg.optim.inner_steps,
                alpha_in,
                is_train=True
            )
            loss = out["loss"]
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_value_(inr_model.parameters(), clip_value=1.0)
            optimizer.step()

            train_loss += loss.item() * batch.num_graphs

        avg_train = train_loss / n_train
        wandb.log({"epoch": epoch, "train_loss": avg_train})

        # --- VALIDATION every 5 epochs ---
        if epoch % 5 == 0:
            inr_model.train()
            val_loss = 0.0

            val_loader = DataLoader(
                subsample_dataset(test_ds, cfg.optim.num_points),
                batch_size=cfg.optim.batch_size, shuffle=False
            )
            
            for batch in val_loader:
                batch = batch.to(device)
                batch.modulations = torch.zeros(
                    cfg.optim.batch_size, cfg.inr.latent_dim, device=device
                )
                out = graph_outer_step(
                    inr_model, batch,
                    cfg.optim.inner_steps,
                    alpha_in,
                    is_train=False
                )
                val_loss += out["loss"].item() * batch.num_graphs

            avg_val = val_loss / n_test
            wandb.log({"epoch": epoch, "val_loss": avg_val})
            scheduler.step(avg_val)

            # save best model checkpoint
            if avg_val < best_val:
                best_val = avg_val
                torch.save(
                    {
                        "epoch": epoch,
                        "cfg": OmegaConf.to_container(cfg, resolve=True),
                        "coef_norm": train_dataset.coef_norm,
                        "inr_in": inr_model.state_dict(),
                        "alpha_in": alpha_in.detach().cpu(),
                        "optimizer": optimizer.state_dict(),
                    },
                    results_dir / "best_inr.pt"
                )

    # —── Extract & Save Modulations from best model (by case name) ─────────
    mod_dir = results_dir / 'modulations'
    mod_dir.mkdir(exist_ok=True)
    for split, data, names in (('train', train_data, train_names), ('test', test_data, test_names)):
        latents = encode_geometries(results_dir / "best_inr.pt", data, device=device)
        np.savez(mod_dir / f"{cfg.dataset.task}_{split}_{cfg.inr.latent_dim}.npz", names=names, latents=latents)
        print(f"Saved {split} modulations {latents.shape}")

    # —── Finish wandb
    wandb.finish()



if __name__ == "__main__":
    main()
