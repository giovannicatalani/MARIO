import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader
from dataset import SDFDataset
from src.load_models import load_inr
from src.utils_training import graph_outer_step


def encode_geometries(sdf_checkpoint, data_list, device="cuda"):
    """
    Geometry latents (n_cases, latent_dim) of the raw AirfRANS cases data_list, fitted by the inner loop of the
    trained SDF encoder saved in sdf_checkpoint (best_inr.pt of train_sdf.py, which stores its config and normalization).
    """
    ckpt = torch.load(sdf_checkpoint, map_location=device, weights_only=False)
    cfg = OmegaConf.create(ckpt["cfg"])
    model = load_inr(ckpt["inr_in"], cfg, cfg.inr.input_dim, cfg.inr.output_dim, device=device)
    dataset = SDFDataset(data_list, None, is_train=False, coef_norm=ckpt["coef_norm"])
    latents = []
    for batch in DataLoader(dataset.processed_dataset, batch_size=1, shuffle=False):
        batch = batch.to(device)
        batch.modulations = torch.zeros(1, cfg.inr.latent_dim, device=device)
        out = graph_outer_step(model, batch, cfg.optim.inner_steps, ckpt["alpha_in"].to(device), is_train=False)
        latents.append(out["modulations"].detach().cpu().numpy())
    return np.concatenate(latents, axis=0)
