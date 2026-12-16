import os
import sys
import glob
import numpy as np
import torch
from pathlib import Path
from scipy.stats import spearmanr
from torch_geometric.loader import DataLoader
sys.path.append(str(Path(__file__).parents[1]))
import airfrans as af
from dataset import AirfransFlowDataset
from geometry import encode_geometries
from src.load_models import load_inr


def evaluate(run_dir, root_path=None, device="cuda"):
    """
    Evaluates a train.py run on the test split, on the full meshes, with the AirfRANS metrics (Bonnet et al. 2023):
    MSE of the normalized u_x, u_y, p, nu_t and surface p, mean relative error of C_D and C_L and their Spearman
    correlations. Everything is read from the checkpoint (config, normalization, SDF encoder path, relative to run_dir
    when not absolute): the test geometry latents are fitted again by the SDF encoder. Predictions (physical units)
    are saved in run_dir.
    """
    ckpt_path = [f for f in glob.glob(os.path.join(run_dir, "*.pt")) if not f.endswith("predictions.pt")][0]
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg, coef_norm = ckpt["cfg"], ckpt["coef_norm"]
    root_path = root_path or cfg.dataset.root_path
    sdf_checkpoint = os.path.join(run_dir, cfg.dataset.sdf_checkpoint)  # relative paths are relative to run_dir
    print(f"Checkpoint of epoch {ckpt['epoch']}")

    test_data, test_names = af.dataset.load(root=root_path, task=cfg.dataset.task, train=False)
    latents = encode_geometries(sdf_checkpoint, test_data, device=device)
    test_ds = AirfransFlowDataset(test_data, test_names, geom_latents=latents, mode="test", coef_norm=coef_norm)
    model = load_inr(ckpt["inr_in"], cfg, cfg.inr.in_dim, cfg.inr.out_dim, device=device)

    fields = ["Velocity-x", "Velocity-y", "Pressure", "Turbulent-viscosity"]
    mean = np.array([coef_norm["output"]["mean"][f] for f in fields])
    std = np.array([coef_norm["output"]["std"][f] for f in fields])
    preds, mse, surf_mse, coefs = [], [], [], []
    with torch.no_grad():
        for graph, name in zip(DataLoader(test_ds, batch_size=1, shuffle=False), test_ds.data_names):
            graph = graph.to(device)
            pred = model.modulated_forward(graph.input, graph.cond[graph.batch])
            err = ((pred - graph.output) ** 2).cpu().numpy()
            mse.append(err.mean(0))
            surf_mse.append(err[graph.is_airfoil.bool().cpu().numpy(), 2].mean())

            field = pred.cpu().numpy().astype("float64") * std + mean
            preds.append(field)
            sim = af.Simulation(root=root_path, name=name)
            sim.velocity, sim.pressure, sim.nu_t = field[:, :2], field[:, 2:3], field[:, 3:4]
            (cd, *_), (cl, *_) = sim.force_coefficient()
            (cd_true, *_), (cl_true, *_) = sim.force_coefficient(reference=True)
            coefs.append([cd, cl, cd_true, cl_true])

    mse, coefs = np.mean(mse, 0), np.array(coefs)
    rel = np.mean(np.abs(coefs[:, :2] - coefs[:, 2:]) / np.abs(coefs[:, 2:]), 0)
    print("MSE (x1e-2)  u_x {:.3f}  u_y {:.3f}  p {:.3f}".format(*mse[:3] * 1e2))
    print("MSE (x1e-1)  nu_t {:.3f}  p_surf {:.3f}".format(mse[3] * 10, np.mean(surf_mse) * 10))
    print("C_D {:.3f}  C_L {:.3f}  rho_D {:.3f}  rho_L {:.3f}".format(
        *rel, spearmanr(coefs[:, 0], coefs[:, 2])[0], spearmanr(coefs[:, 1], coefs[:, 3])[0]))

    save_path = os.path.join(run_dir, "test_predictions.pt")
    torch.save({"names": test_ds.data_names, "fields_pred": preds}, save_path)
    print(f"Saved predictions to {save_path}")


if __name__ == "__main__":
    # python evaluate.py <run dir> [<dataset root>]
    evaluate(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None,
             "cuda" if torch.cuda.is_available() else "cpu")
