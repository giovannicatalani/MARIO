# Airfrans Task

This folder contains the training pipeline for the Airfrans Dataset using MARIO architecture.

---


## Workflow Overview

1. **SDF Encoder Training** (`train_sdf.py`)

   * Configured via `config_sdf.yaml`
   * Learns a latent geometry representation by fitting the signed distance function of each airfoil.
   * Saves `trainings/training_sdf_<timestamp>/best_inr.pt`, which also stores its config and normalization, so that
     it can encode any new geometry. The latents of the train and test cases are also saved (with the case names)
     under `modulations/`, for inspection only.

2. **Flow Model Training** (`train.py`)

   * Configured via `config_out.yaml`; set `dataset.sdf_checkpoint` to the `best_inr.pt` of step 1.
   * The geometry latents of the train and test cases are fitted by the SDF encoder at the start of training.
   * The checkpoint stores the config and the normalization coefficients.

3. **Evaluation** (`evaluate.py`)

   * Needs only the run folder of step 2 (and the dataset): the test geometries are encoded again with the SDF
     encoder recorded in the checkpoint.
   * Reports the AirfRANS metrics on the full test meshes: MSE of the normalized $u_x$, $u_y$, $p$, $\nu_t$ and
     surface $p$, mean relative error of $C_D$ and $C_L$, and their Spearman correlations $\rho_D$, $\rho_L$.

---

## Usage

```bash
cd airfrans_task
python train_sdf.py dataset.root_path=<dataset> output_dir=<output folder>
python train.py dataset.root_path=<dataset> dataset.sdf_checkpoint=<output folder>/trainings/training_sdf_<timestamp>/best_inr.pt
python evaluate.py trainings/training_result_<timestamp> [<dataset>]
```

* **Outputs:** checkpoint, loss curves and test predictions under `trainings/training_result_<timestamp>/`.

### Override Parameters

You can override any Hydra parameter on the command line. For example:

```bash
# Change batch size and latent dimension
python train_sdf.py optim.batch_size=8 inr.latent_dim=32

# Change learning rate and Fourier feature scales of the flow model
python train.py optim.lr_inr=5e-4 inr.scale=[0.5]
```

---

## Pretrained Checkpoints (scarce task)

`asset/` contains a trained SDF encoder (`asset/sdf/best_inr.pt`) and flow model (`asset/flow/model.pt`) for the
scarce task, trained with `config_sdf.yaml` and `config_out.yaml` (Fourier feature scale 0.5, 2000 epochs). They can be
evaluated directly:

```bash
python evaluate.py asset/flow <dataset>
```

---

## Data

Data can be obtained by installing the `airfrans` package (`airfrans.dataset.download`).
