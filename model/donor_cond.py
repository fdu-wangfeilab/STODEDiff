"""
Donor condition for Dataset 2 (DLPFC, 12 sections from three donors).

Sections are indexed 0-11 (0-3: Br5292, 4-7: Br5595, 8-11: Br8100), and the held-out
section is specified by this index (process/data.py::load_remove_slice). The sections of
each donor are modeled as a separate trajectory, and donor identity is provided as a
condition. Condition vector per location: (x, y, t, d_1, d_2, d_3)
    x, y : normalized spatial coordinates
    t    : section index within the donor (0-3)
    d_k  : one-hot donor indicator

The modules of STODEDiff are reused:
    * VAE encoder/decoder: the donor indicator is concatenated with the coordinates.
    * LDM (Cell_Unet_SP): (x, y, t) keep the original positional encoding; the donor
      indicator is mapped by a linear layer and added to the coordinate embedding.
    * Neural ODE: drift network unchanged; each donor has its own trajectory, and every
      training iteration samples one donor.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from model.diff_model import Cell_Unet_SP, positional_encoding, maybe_drop_cond
from model.diff_train import normal_train_stDiff_oneV5SP
from process.data import get_data_loader_oneV5SP

N_DONORS = 3
SEC_PER_DONOR = 4


# ---------------------------------------------------------------- data
def add_donor_info(adata):
    """Add the donor and the within-donor section index derived from the section index 0-11."""
    s = adata.obs['slice'].astype(int).values
    adata.obs['donor'] = s // SEC_PER_DONOR
    adata.obs['t_within'] = s % SEC_PER_DONOR
    return adata


def make_donor_cond(adata):
    onehot = np.eye(N_DONORS, dtype=np.float32)[adata.obs['donor'].values.astype(int)]
    t = adata.obs['t_within'].values.astype(np.float32).reshape(-1, 1)
    return np.hstack([adata.obsm['spatial'].astype(np.float32), t, onehot])


def load_data_donorCond(adata, batch_size=128, threeD=True):
    """Same output as process/data.py::load_data_spCond, with the donor condition."""
    X = adata.X
    if not isinstance(X, np.ndarray):
        X = X.toarray()
    cond = make_donor_cond(adata)
    ds = TensorDataset(torch.tensor(np.asarray(X, dtype=np.float32)), torch.tensor(cond))
    train_loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return adata, train_loader, test_loader, cond


def _section(arr, slices, s):
    return arr[slices == s]


def build_donor_trajs(latent_all, cond_all, slices, test_slices):
    """One trajectory per donor, consisting of the training sections of that donor."""
    trajs = []
    for d in range(N_DONORS):
        secs = [d * SEC_PER_DONOR + k for k in range(SEC_PER_DONOR)
                if d * SEC_PER_DONOR + k not in test_slices]
        trajs.append({
            'data': [torch.FloatTensor(_section(latent_all, slices, s)) for s in secs],
            'tps': [float(s % SEC_PER_DONOR) for s in secs],
            'labels': torch.FloatTensor(np.stack([_section(cond_all, slices, s) for s in secs])),
        })
        print("donor", d, "train sections", secs)
    return trajs


def donor_predict_inputs(latent_all, cond_all, slices, test_slice):
    """Inputs for prediction from the first section of the donor of the test section."""
    d = test_slice // SEC_PER_DONOR
    secs = [d * SEC_PER_DONOR + k for k in range(SEC_PER_DONOR)]
    traj = [torch.FloatTensor(_section(latent_all, slices, s)) for s in secs]
    labels = torch.FloatTensor(np.stack([_section(cond_all, slices, s) for s in secs]))
    tps = torch.FloatTensor(list(range(SEC_PER_DONOR)))
    return traj, tps, labels, test_slice % SEC_PER_DONOR


# ---------------------------------------------------------------- LDM
class DonorCell_Unet_SP(Cell_Unet_SP):
    """Cell_Unet_SP with an additional donor embedding added to the coordinate embedding."""

    def __init__(self, n_donors, **kwargs):
        super().__init__(**kwargs)
        self.n_donors = n_donors
        self.donor_embed = nn.Linear(n_donors, self.hidden_num[0])

    def forward(self, x_input, t, y=None, y2=None, condi_flag=None, p1=None, **kwargs):
        # identical to Cell_Unet_SP.forward except for the donor embedding
        t = t.to(self.device)
        x_input = x_input.to(self.device)
        emb = self.time_embedding(t)

        if y is not None:
            y = y.to(self.device).float()
            y_emb = self.cond_embed(y)
            emb = emb + y_emb
        if condi_flag == None and y2 != None:
            y2 = maybe_drop_cond(y2, drop_prob=p1)
        if y2 is not None:
            y2 = y2.to(self.device).float()
            coord, donor = y2[:, :3], y2[:, 3:]
            y2_emb = self.xy_embed(positional_encoding(coord, B=10)) + self.donor_embed(donor)
        else:
            y2_emb = torch.zeros((x_input.shape[0], self.hidden_num[0]), device=self.device)
        x = x_input.float()

        history = []
        for layer, attn, se, adaln in zip(self.layers, self.attn_blocks, self.se_blocks, self.adalns):
            x = layer(x, emb)
            x = adaln(x, y2_emb)
            history.append(x)
        history.pop()
        for layer, attn, se, adaln in zip(self.reverse_layers, self.reverse_attn, self.reverse_se, self.reverse_adalns):
            x = layer(x, emb)
            x = adaln(x, y2_emb)
            x = x + history.pop()

        x = self.out1(x)
        x = self.norm_out(x)
        x = self.act(x)
        x = self.out2(x)
        return x


def donor_diffusion_train(train_x, train_cond_latent, train_cond, n_donors, device, diffusion_path,
                          latent_dim=128, num_epoch=600):
    """Same settings as model/diff_train.py::diffusion_train, with DonorCell_Unet_SP."""
    lr = 0.00016046744893538737
    diffusion_step = 1500
    batch_size = 2048
    save_dir = 'ckpt/diff/' + diffusion_path
    os.makedirs(save_dir, exist_ok=True)
    save_path_prefix = os.path.join(save_dir, 'stDiff1.pt')

    gene_num = train_x.shape[1]
    mask = np.ones((gene_num,), dtype='float32')
    mask[list(range(gene_num))] = 0

    train_dataloader = get_data_loader_oneV5SP(
        data_ary=train_x, cond1=train_cond_latent, cond2=train_cond,
        batch_size=batch_size, is_shuffle=True)

    seed = 1202
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = DonorCell_Unet_SP(n_donors=n_donors, input_dim=gene_num, hidden_num=[512, 512, 256, 128],
                              dropout=0.1, latent_dim=latent_dim, device=device)
    model.to(device)
    model.train()
    if not os.path.isfile(save_path_prefix):
        normal_train_stDiff_oneV5SP(model, vae=None, dataloader=train_dataloader, lr=lr,
                                    num_epoch=num_epoch, diffusion_step=diffusion_step, device=device,
                                    pred_type='noise', mask=mask, p1=0.3)
        torch.save(model.state_dict(), save_path_prefix)
    else:
        model.load_state_dict(torch.load(save_path_prefix, map_location=device))
    return model


# ---------------------------------------------------------------- ODE
def donor_ode_train(latent_ode_model, donor_trajs, epochs, iters, batch_size, lr, cfg=True, w=2):
    """
    Multi-donor version of model/ode_model.py::diffOdeSP_VAESP_time_Train_randomStart.

    donor_trajs: list of dicts (see build_donor_trajs), one per donor.
    In every iteration one donor is sampled, then a random start section of that donor;
    the per-iteration computation and loss are identical to the original function.
    """
    loss_list = []
    optimizer = torch.optim.Adam(params=latent_ode_model.parameters(), lr=lr, betas=(0.95, 0.99))
    latent_ode_model.train()
    n_donors = len(donor_trajs)
    for e in range(epochs):
        epoch_pbar = tqdm(range(iters), desc="[ Epoch {} ]".format(e + 1))
        for _ in epoch_pbar:
            optimizer.zero_grad()
            d = np.random.randint(0, n_donors)
            train_data = donor_trajs[d]['data']
            labels = donor_trajs[d]['labels']
            tps_abs = donor_trajs[d]['tps']
            start_idx = np.random.randint(0, len(tps_abs) - 1)
            train_tps = torch.FloatTensor([i - tps_abs[start_idx] for i in tps_abs])

            recon_obs, _, _, latent_seq, _ = latent_ode_model(
                train_data, train_tps, batch_size=batch_size, labels=labels, cfg=cfg, w=w, start_idx=start_idx)

            encoder_latent_seq = []
            for i in range(len(train_data)):
                sel = latent_ode_model.model_index
                out = latent_ode_model.diffReconstruct([train_data[i][sel, :]], [labels[i][sel]], cfg, w)
                encoder_latent_seq.append(out[0][0])

            true_obs = torch.stack([tp[latent_ode_model.model_index, :].to(recon_obs.device)
                                    for tp in train_data], dim=1)
            mse_loss = F.mse_loss(recon_obs, true_obs)
            latent_true = torch.stack(encoder_latent_seq, dim=1)
            latent_mse_loss = F.mse_loss(latent_true, latent_seq)
            loss = mse_loss + latent_mse_loss
            epoch_pbar.set_postfix({"donor": d, "recon_mse": "{:.3f}".format(mse_loss.item()),
                                    "latent_mse": "{:.3f}".format(latent_mse_loss.item())})
            loss.backward()
            optimizer.step()
            loss_list.append([loss.item(), mse_loss.item(), latent_mse_loss.item()])
    return latent_ode_model, loss_list
