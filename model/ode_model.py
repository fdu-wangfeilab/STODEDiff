import torch
from tqdm import tqdm
import numpy as np
from model.layer import *
from model.diff_solver import ODE
from model.dynamic_model import *

# =============================================


def constructdiff_OdeSP_VAESP_time_Model_randomStart(
        n_genes, latent_dim,
        enc_latent_list=None, dec_latent_list=None, drift_latent_size=[64],
        latent_enc_act="none", latent_dec_act="relu", drift_act="relu",
        ode_method="euler", diffusion_model=None, vae_model = None, device = None
):
    '''
    Construct scNODE model.
    :param n_genes (int): Number of genes.
    :param latent_dim (int): Latent diemension.
    :param enc_latent_list (None or list): VAE encoder hidden layer size. Either None indicates no hidden layers or a
                                           list of integers representing size of every hidden layers.
    :param dec_latent_list (None or list): VAE decoder hidden layer size. Either None indicates no hidden layers or a
                                           list of integers representing size of every hidden layers.
    :param drift_latent_size (None or list): ODE solver drift network hidden layer size. Either None indicates no hidden
                                             layers or a list of integers representing size of every hidden layers.
    :param latent_enc_act (str): Activation function for VAE encoder.
    :param latent_dec_act (str): Activation function for VAE decoder.
    :param drift_act (str): Activation function for ODE solver drift network.
    :param ode_method (str): ODE solver method. Default as "euler". See torchdiffeq documentation for more details.
    :return: (torch.Model) scNODE model.
    '''
    latent_encoder = LinearVAENetSPCond(
        input_dim=n_genes, latent_size_list=enc_latent_list, output_dim=latent_dim, act_name=latent_enc_act
    )  # VAE encoder
    obs_decoder = LinearNetSP(
        input_dim=latent_dim, latent_size_list=dec_latent_list, output_dim=n_genes, act_name=latent_dec_act
    )  # VAE decoder
    diff_decoder = diffusion_model
    diffeq_drift_net = LinearNet(
        input_dim=latent_dim, latent_size_list=drift_latent_size, output_dim=latent_dim, act_name=drift_act
    )  # drift network
    diffeq_decoder = ODE(
        input_dim=latent_dim, drift_net=diffeq_drift_net, ode_method=ode_method
    )  # ODE solver
    latent_ode_model = diff_ODESP_VAESP_time_model_randomStart(
        input_dim=n_genes,
        latent_dim=latent_dim,
        output_dim=n_genes,
        latent_encoder=latent_encoder,
        diffeq_decoder=diffeq_decoder,
        obs_decoder=obs_decoder,
        diff_decoder=diff_decoder,
        vae_model = vae_model,
        device = device
    )
    return latent_ode_model

def diffOdeSP_VAESP_time_Train_randomStart(
        train_data, train_tps, latent_ode_model, latent_coeff, epochs,
        iters, batch_size, lr, pretrain_iters=200, pretrain_lr=1e-3, kl_coeff=0.0, labels = None,
        cfg=False, w=1, baseStart = False
):
    '''
    Train scNODE model.
    :param train_data (list of torch.FloatTensor): Expression matrices at all training timepoints.
    :param train_tps (torch.FloatTensor): A list of training timepoints indices.
    :param latent_ode_model (torch.Model): scNODE model.
    :param latent_coeff (float): Regularization coefficient (beta).
    :param epochs (int): Training epochs.
    :param iters (int): Number of iterations in each epoch.
    :param batch_size (int): Batch size.
    :param lr (float): Learning rate. We recommend using a small learning rate, e.g., 1e-3.
    :param pretrain_iters (int): Number of pre-training iterations.
    :param pretrain_lr (float): Pre-training learning rate. We recommend using a small learning rate, e.g., 1e-3.
    :return:
        (torch.Model) Trained scNODE model.
        (list) Training Loss at each iteration.
        (torch.FloatTensor): Reconstructed expression at training timepoints.
        (torch.dist.Normal): VAE latent distribution.
        (torch.FloatTensor): Latent variables at training timepoints.
    '''
    # Pre-training the VAE component

    blur = 0.05
    scaling = 0.5
    loss_list = []
    optimizer = torch.optim.Adam(params=latent_ode_model.parameters(), lr=lr, betas=(0.95, 0.99))
    latent_ode_model.train()
    for e in range(epochs):
        epoch_pbar = tqdm(range(iters), desc="[ Epoch {} ]".format(e + 1))
        for t in epoch_pbar:
            optimizer.zero_grad()
            
            # *************************** new file *********************
            if baseStart == True:
                start_idx = 0
                start_tp = 0
            else:
                start_idx = np.random.randint(0, len(train_tps) - 1)
                start_tp = train_tps[start_idx]

            train_tps = [i-start_tp for i in train_tps]
            train_tps = torch.FloatTensor(train_tps)
                
            recon_obs, vae_recon_obs, first_time_true_batch, latent_seq, selected_indices_list = latent_ode_model(
                train_data, train_tps, batch_size=batch_size, labels = labels, cfg=cfg, w=w, start_idx = start_idx)

            encoder_latent_seq = []
            for i in range(len(train_data)):  # loop over the training sections
                # 1. number of locations in this section
                each = train_data[i]
                n_samples = each.shape[0]
                
                # 2. all indices
                all_indices = np.arange(n_samples)
                
                # 3. randomly select a batch of indices
                # selected_indices = np.random.choice(
                selected_indices = latent_ode_model.model_index
                
                # 4. select the corresponding locations
                selected_samples = each[selected_indices, :]
                selected_labels = labels[i][selected_indices]
                
                # 5. wrap as a list (model input)
                input_data = [selected_samples]
                input_labels = [selected_labels]
                
                # 6. reconstruction
                reconstruction_output = latent_ode_model.diffReconstruct(input_data, input_labels, cfg, w)
                
                # 7. take the output
                latent_representation = reconstruction_output[0][0]
                
                # 8. append to the list
                encoder_latent_seq.append(latent_representation)
            # # -----

            t_data = [torch.FloatTensor(t).to(recon_obs.device) for t in train_data]
            ot_loss = torch.tensor(0.0, device=recon_obs.device)
            
            # MSE loss
            true_obs = torch.stack([
                timepoint[latent_ode_model.model_index, :].to(recon_obs.device) for timepoint in t_data
            ], dim=1)  # [batch_size, timepoints, genes
            mse_loss = F.mse_loss(recon_obs, true_obs)

            latent_true = torch.stack(encoder_latent_seq, dim=1)
            latent_mse_loss = F.mse_loss(latent_true, latent_seq) 

            vae_ot_loss = mse_loss
            # Dynamic regularization: Difference between encoder latent and DE latent
            dynamic_reg = torch.tensor(0.0, device=recon_obs.device) 
            loss = ot_loss + latent_coeff * dynamic_reg
            if(vae_ot_loss != None):
                loss = loss + vae_ot_loss
            else:
                vae_ot_loss = 0
            if(latent_mse_loss != None):
                loss = loss + latent_mse_loss
            else:
                latent_mse_loss = 0
            epoch_pbar.set_postfix(
                {"Loss": "{:.3f} | OT={:.3f}, recon_mse={:.3f}, Dynamic_Reg={:.3f}, latent_mse={:.3f}".format(loss, ot_loss, vae_ot_loss,dynamic_reg, latent_mse_loss)})
            loss.backward()
            optimizer.step()
            loss_list.append([loss.item(), ot_loss.item(), dynamic_reg.item()])
    return latent_ode_model, loss_list, recon_obs, None, latent_seq


def diffOdeSP_VAESP_time_Predict(latent_ode_model, traj_data, tps, n_cells, labels):
    '''
    scNODE predicts expressions.
    :param latent_ode_model (torch.Model): scNODE model.
    :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
    :param tps (torch.FloatTensor): A list of timepoints to predict.
    :param n_cells (int): The number of cells to predict at each timepoint.
    :param batch_size (None or int): Either None indicates predicting in a whole or an integer representing predicting
                                     batch-wise to save computational costs. Default as None.
    :return: (torch.FloatTensor) Predicted expression with the shape of (# cells, # tps, # genes).
    '''
    latent_ode_model.eval()
    with torch.no_grad():
        _, latent_pred, all_pred_data, vae_all_pred_data = latent_ode_model.time_predict(traj_data, tps, n_cells=n_cells, labels=labels)
    return latent_pred, None 
