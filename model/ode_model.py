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
    # latent_encoder = None
    # obs_decoder = None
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

def constructdiff_OdeSP_VAESP_time_Model_baseStart(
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
    # diffeq_drift_net = LinearNetwithT(
        input_dim=latent_dim, latent_size_list=drift_latent_size, output_dim=latent_dim, act_name=drift_act
    )  # drift network
    # diffeq_decoder = ODEwithT(
    diffeq_decoder = ODE(
        input_dim=latent_dim, drift_net=diffeq_drift_net, ode_method=ode_method
    )  # ODE solver
    latent_ode_model = diff_ODESP_VAESP_time_model_baseStart(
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

def constructdiff_OdeSP_VAESP_time_Model_baseStart_2model(
        n_genes, latent_dim,
        enc_latent_list=None, dec_latent_list=None, drift_latent_size=[64],
        latent_enc_act="none", latent_dec_act="relu", drift_act="relu",
        ode_method="euler", diffusion_model_forward=None, diffusion_model_backward=None, vae_model = None, device = None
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
    diff_decoder_forward = diffusion_model_forward
    diff_decoder_backward = diffusion_model_backward
    diffeq_drift_net_forward = LinearNet(
    # diffeq_drift_net = LinearNetwithT(
        input_dim=latent_dim, latent_size_list=drift_latent_size, output_dim=latent_dim, act_name=drift_act
    )  # drift network
    diffeq_drift_net_backward = LinearNet(
    # diffeq_drift_net = LinearNetwithT(
        input_dim=latent_dim, latent_size_list=drift_latent_size, output_dim=latent_dim, act_name=drift_act
    )  # drift network
    diffeq_decoder_forward = ODE(
        input_dim=latent_dim, drift_net=diffeq_drift_net_forward, ode_method=ode_method
    )  # ODE solver
    diffeq_decoder_backward = ODE(
        input_dim=latent_dim, drift_net=diffeq_drift_net_backward, ode_method=ode_method
    )  # ODE solver
    latent_ode_model_forward = diff_ODESP_VAESP_time_model_baseStart(
        input_dim=n_genes,
        latent_dim=latent_dim,
        output_dim=n_genes,
        latent_encoder=latent_encoder,
        diffeq_decoder=diffeq_decoder_forward,
        obs_decoder=obs_decoder,
        diff_decoder=diff_decoder_forward,
        vae_model = vae_model,
        device = device
    )
    latent_ode_model_backward = diff_ODESP_VAESP_time_model_baseStart(
        input_dim=n_genes,
        latent_dim=latent_dim,
        output_dim=n_genes,
        latent_encoder=latent_encoder,
        diffeq_decoder=diffeq_decoder_backward,
        obs_decoder=obs_decoder,
        diff_decoder=diff_decoder_backward,
        vae_model = vae_model,
        device = device
    )
    return latent_ode_model_forward, latent_ode_model_backward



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
                # selected_indices = selected_indices_list[i]
                n_samples = each.shape[0]
                
                # 2. all indices
                all_indices = np.arange(n_samples)
                
                # 3. randomly select a batch of indices
                # replace=True: sampling with replacement (n_samples < batch_size)
                # replace=False: sampling without replacement (n_samples >= batch_size)
                # selected_indices = np.random.choice(
                #     all_indices, 
                #     size=batch_size, 
                #     replace=(n_samples < batch_size)
                # )
                selected_indices = latent_ode_model.model_index
                
                # 4. select the corresponding locations
                selected_samples = each[selected_indices, :]
                # if i>=1:
                    # i=i+1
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
            # t_data = [torch.FloatTensor(t[latent_ode_model.model_index]).to(recon_obs.device) for t in train_data]
            ot_loss = torch.tensor(0.0, device=recon_obs.device)
            # ot_loss = SinkhornLoss(t_data, recon_obs, blur=blur, scaling=scaling, batch_size=200)
            
            # MSE loss
            true_obs = torch.stack([
                timepoint[latent_ode_model.model_index, :].to(recon_obs.device) for timepoint in t_data
            ], dim=1)  # [batch_size, timepoints, genes
            # true_obs = torch.stack(t_data, dim=1)
            mse_loss = F.mse_loss(recon_obs, true_obs)
            # true_obs_list = []

            latent_true = torch.stack(encoder_latent_seq, dim=1)
            # latent_mse_loss = None
            latent_mse_loss = F.mse_loss(latent_true, latent_seq) 

            vae_ot_loss = mse_loss
            # Dynamic regularization: Difference between encoder latent and DE latent
            dynamic_reg = torch.tensor(0.0, device=recon_obs.device) 
            # dynamic_reg = SinkhornLoss(encoder_latent_seq, latent_seq, blur=blur, scaling=scaling, batch_size=None)
            # loss = 0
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
    # latent_ODE model prediction
    # latent_ode_model.eval()
    # with torch.no_grad():
    #     recon_obs, first_latent_dist, _, latent_seq, _ = latent_ode_model(train_data, train_tps, batch_size=None, labels = labels)
    # return latent_ode_model, loss_list, recon_obs, first_latent_dist, latent_seq
    return latent_ode_model, loss_list, recon_obs, None, latent_seq


def diffOdeSP_VAESP_time_Train_baseStart(
        train_data, train_tps, latent_ode_model, latent_coeff, epochs,
        iters, batch_size, lr, pretrain_iters=200, pretrain_lr=1e-3, kl_coeff=0.0, labels = None,
        cfg=False, w=1, baseStart = [0]
):


    loss_list = []
    optimizer = torch.optim.Adam(params=latent_ode_model.parameters(), lr=lr, betas=(0.95, 0.99))
    latent_ode_model.train()
    for e in range(epochs):
        epoch_pbar = tqdm(range(iters), desc="[ Epoch {} ]".format(e + 1))
        # *************************** new file *********************
        # start_idx = np.random.randint(0, len(train_tps) - 1)
        # start_idx = np.random.choice(baseStart)
        # start_tp = train_tps[start_idx]
        # # relative time points
        # train_tps_relative = [i - start_tp for i in train_tps]  # e.g. [-3, -2, -1, 0, 2, 3, 4]
        # zero_idx = train_tps_relative.index(0)
        
        # positive_indices = [i for i, t in enumerate(train_tps_relative) if t >= 0]
        # new_train_data = [train_data[i] for i in positive_indices]
        # new_train_tps_relative = [train_tps_relative[i] for i in positive_indices]
        # train_data = new_train_data
        # labels = labels[zero_idx:]

        # # train_tps = torch.FloatTensor(train_tps)
        # train_tps = torch.FloatTensor(new_train_tps_relative)

        for t in epoch_pbar:
            optimizer.zero_grad()

            # random start section
            # di = np.random.choice(["forward", "backward"])
            # di = np.random.choice(["backward"])
            di = np.random.choice(["forward"])
            # start_idx = np.random.randint(0, len(train_tps))
            start_idx = np.random.randint(0, len(train_tps) - 1)
            # start_idx = 0
            # start_idx = np.random.randint(1, len(train_tps) - 1)
            start_tp = train_tps[start_idx]
            # cell_idx = np.random.choice(np.arange(train_data[0].shape[0]), size = batch_size, replace = (train_data[0].shape[0] < batch_size))

            # forward part (from start_idx onwards)
            if (start_idx < len(train_tps) - 1 and di == "forward") or start_idx == 0:  # if not the last point
            # if (start_idx < len(train_tps) - 1) or start_idx == 0:  # if not the last point
                # forward time points
                forward_tps = train_tps[start_idx:]
                # forward_tps_rel = [tp - start_tp for tp in forward_tps]  # relative time [0, 1, 2, ...]
                # forward_tps_tensor = torch.FloatTensor(forward_tps_rel)
                forward_tps_tensor = torch.FloatTensor(forward_tps)
                
                # forward data
                forward_data = train_data[start_idx:]
                forward_labels = labels[start_idx:]

                tmp_data= forward_data
                tmp_labels = forward_labels
                tmp_tps = forward_tps

            # # backward part (before start_idx)
            # if (start_idx > 0 and di == "backward") or start_idx == len(train_tps)-1:  # if not the first point
            # if (start_idx > 0) or start_idx == len(train_tps)-1:  # if not the first point
            #     # backward time points (reversed)
            #     # backward_tps = train_tps[:start_idx+1].flip(0)  # reversed, from start_idx back to 0
            #     # backward_tps_rel = [tp - start_tp for tp in backward_tps]  # relative time [0, -1, -2, ...]
            #     # backward_tps_tensor = torch.FloatTensor(backward_tps_rel)
            #     # backward_tps_tensor = torch.FloatTensor(backward_tps)
            #     backward_tps_tensor = forward_tps_tensor.flip(0)
                
            #     # backward data (reversed)
            #     # backward_data = train_data[:start_idx+1][::-1]
            #     # backward_labels = labels[:start_idx+1].flip(0)
            #     backward_data = forward_data[::-1]
            #     backward_labels = forward_labels.flip(0)
                
            #     tmp_data= backward_data
            #     tmp_labels =backward_labels 
                # tmp_tps = backward_tps 

            # prediction
            recon_results = {}
            mse_loss_forward = None
            mse_loss_backward = None
            latent_mse_loss_forward = None
            latent_mse_loss_backward = None

            # forward prediction
            if (start_idx < len(train_tps) - 1 and di == "forward") or start_idx == 0:
            # if (start_idx < len(train_tps) - 1) or start_idx == 0:
                recon_obs_forward, vae_recon_obs_forward, first_time_true_batch_forward, \
                latent_seq_forward, selected_indices_list_forward, divergence = latent_ode_model(
                    forward_data, forward_tps_tensor, batch_size=batch_size, 
                    # labels=forward_labels, cfg=cfg, w=w, start_idx=0, cell_idx = cell_idx  # start index is 0
                    labels=forward_labels, cfg=cfg, w=w, start_idx=0
                )
                recon_results['forward'] = {
                    'recon_obs': recon_obs_forward,
                    'vae_recon_obs': vae_recon_obs_forward,
                    'first_time_true_batch': first_time_true_batch_forward,
                    'latent_seq': latent_seq_forward,
                    'selected_indices_list': selected_indices_list_forward,
                    # 'tps': forward_tps_rel,
                    'data': forward_data
                }
                # ======== forward latent ==============
                encoder_latent_seq_forward = []
                for i in range(len(forward_data)):  # loop over the training sections
                    each = forward_data[i]
                    n_samples = each.shape[0]
                    
                    all_indices = np.arange(n_samples)
                    selected_indices = latent_ode_model.model_index
                    selected_samples = each[selected_indices, :]
                    selected_labels = forward_labels[i][selected_indices]
                    input_data = [selected_samples]
                    input_labels = [selected_labels]
                    reconstruction_output = latent_ode_model.diffReconstruct(input_data, input_labels, cfg, w)
                    latent_representation = reconstruction_output[0][0]
                    encoder_latent_seq_forward.append(latent_representation)
                t_data_forward = [torch.FloatTensor(t).to(recon_obs_forward.device) for t in forward_data]
                # forward MSE loss
                true_obs_forward = torch.stack([
                    timepoint[latent_ode_model.model_index, :].to(recon_obs_forward.device) for timepoint in t_data_forward
                ], dim=1)  # [batch_size, timepoints, genes
                mse_loss_forward = F.mse_loss(recon_obs_forward, true_obs_forward)
                # forward latent MSE loss
                latent_true_forward = torch.stack(encoder_latent_seq_forward, dim=1)
                latent_mse_loss_forward = F.mse_loss(latent_true_forward, latent_seq_forward) 

            # # backward prediction
            # if (start_idx > 0 and di == "backward") or start_idx == len(train_tps)-1:
            # if (start_idx > 0 ) or start_idx == len(train_tps)-1:
            #     recon_obs_backward, vae_recon_obs_backward, first_time_true_batch_backward, \
            #     latent_seq_backward, selected_indices_list_backward,divergence = latent_ode_model(
            #         backward_data, backward_tps_tensor, batch_size=batch_size, 
            #         labels=backward_labels, cfg=cfg, w=w, start_idx=0, cell_idx = cell_idx  # start index is 0
            #         # labels=backward_labels, cfg=cfg, w=w, start_idx=0
            #     )
            #     recon_results['backward'] = {
            #         'recon_obs': recon_obs_backward,
            #         'vae_recon_obs': vae_recon_obs_backward,
            #         'first_time_true_batch': first_time_true_batch_backward,
            #         'latent_seq': latent_seq_backward,
            #         'selected_indices_list': selected_indices_list_backward,
            #         # 'tps': backward_tps_rel,
            #         'data': backward_data
            #     }
                
            #                     # ============== backward latent ==============
            #     encoder_latent_seq_backward = []
            #     for i in range(len(backward_data)):  # loop over the training sections
            #         each = backward_data[i]
            #         n_samples = each.shape[0]
                    
            #         all_indices = np.arange(n_samples)
            #         selected_indices = latent_ode_model.model_index
            #         selected_samples = each[selected_indices, :]
            #         selected_labels = backward_labels[i][selected_indices]
            #         input_data = [selected_samples]
            #         input_labels = [selected_labels]
            #         reconstruction_output = latent_ode_model.diffReconstruct(input_data, input_labels, cfg, w)
            #         latent_representation = reconstruction_output[0][0]
            #         encoder_latent_seq_backward.append(latent_representation)
            #     t_data_backward = [torch.FloatTensor(t).to(recon_obs_backward.device) for t in backward_data]
            #     # backward MSE loss
            #     true_obs_backward = torch.stack([
            #         timepoint[latent_ode_model.model_index, :].to(recon_obs_backward.device) for timepoint in t_data_backward
            #     ], dim=1)  # [batch_size, timepoints, genes
            #     mse_loss_backward = F.mse_loss(recon_obs_backward, true_obs_backward)
            #     # backward latent MSE loss
            #     latent_true_backward = torch.stack(encoder_latent_seq_backward, dim=1)
            #     latent_mse_loss_backward = F.mse_loss(latent_true_backward, latent_seq_backward) 

            # combine results
            # combined_results = combine_predictions(recon_results, start_idx, len(train_tps))
            # if "forward" in recon_results:
                # combined_results = recon_results['forward']
            # elif "backward" in recon_results:
                # combined_results = recon_results["backward"]
            # else: 
                # continue
            
            # recon_obs = combined_results['recon_obs']  # reconstructed observations
            # latent_seq = combined_results['latent_seq']  # latent sequence
            if "forward" in recon_results:
                forward_recon_obs = recon_results['forward']['recon_obs']
                forward_latent_seq = recon_results['forward']['latent_seq']
            if "backward" in recon_results:
                backward_recon_obs = recon_results['backward']['recon_obs']
                backward_latent_seq = recon_results['backward']['latent_seq']
                
            
            # recon_obs, vae_recon_obs, first_time_true_batch, latent_seq, selected_indices_list = latent_ode_model(
            #     train_data, train_tps, batch_size=batch_size, labels = labels, cfg=cfg, w=w, start_idx = 0)

            # encoder_latent_seq = []
            # # for i in range(len(train_data)):  # loop over the training sections
            # for i in range(len(tmp_data)):  # loop over the training sections
            #     # 1. number of locations in this section
            #     # each = train_data[i]
            #     each = tmp_data[i]
            #     n_samples = each.shape[0]
                
            #     # 2. all indices
            #     all_indices = np.arange(n_samples)
            #     selected_indices = latent_ode_model.model_index
            #     # 4. select the corresponding locations
            #     selected_samples = each[selected_indices, :]
            #     # selected_labels = labels[i][selected_indices]
            #     selected_labels = tmp_labels[i][selected_indices]
            #     # 5. wrap as a list (model input)
            #     input_data = [selected_samples]
            #     input_labels = [selected_labels]
            #     # 6. reconstruction
            #     reconstruction_output = latent_ode_model.diffReconstruct(input_data, input_labels, cfg, w)
            #     # 7. take the output
            #     latent_representation = reconstruction_output[0][0]
            #     # 8. append to the list
            #     encoder_latent_seq.append(latent_representation)

            # # t_data = [torch.FloatTensor(t).to(recon_obs.device) for t in train_data]
            # t_data = [torch.FloatTensor(t).to(recon_obs.device) for t in tmp_data]
            # ot_loss = torch.tensor(0.0, device=recon_obs.device)


        
            # ot_loss = torch.tensor(0.0, device=recon_obs_backward.device)

            # ============================= 
            # lambda_trace = 1  # regularization strength
            # loss_trace = torch.mean(divergence**2)
            # ot_loss = lambda_trace * loss_trace
            
            
            vae_ot_loss = None
            latent_mse_loss = None

            if mse_loss_backward != None:   
                ot_loss =  mse_loss_backward
            else:
                ot_loss = torch.tensor(0.0, device=recon_obs_forward.device) 
            if mse_loss_forward != None:
                mse_loss = mse_loss_forward
            else:
                mse_loss = torch.tensor(0.0, device=train_data[0].device) 
            if latent_mse_loss_forward != None:
                latent_mse_loss = latent_mse_loss_forward
            else:
                latent_mse_loss = torch.tensor(0.0, device=train_data[0].device) 
            if latent_mse_loss_backward != None:
                dynamic_reg = latent_mse_loss_backward
            else:
                dynamic_reg = torch.tensor(0.0, device=recon_obs_forward.device) 
            


            vae_ot_loss = mse_loss
            loss = ot_loss + dynamic_reg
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
            recon_obs = recon_obs_forward
            latent_seq = latent_seq_forward
            
            

            # # MSE loss
            # true_obs = torch.stack([
            #     timepoint[latent_ode_model.model_index, :].to(recon_obs.device) for timepoint in t_data
            # ], dim=1)  # [batch_size, timepoints, genes
            # mse_loss = F.mse_loss(recon_obs, true_obs)

            # latent_true = torch.stack(encoder_latent_seq, dim=1)
            # latent_mse_loss = F.mse_loss(latent_true, latent_seq) 

            # vae_ot_loss = mse_loss
            # dynamic_reg = torch.tensor(0.0, device=recon_obs.device) 
            # loss = ot_loss + latent_coeff * dynamic_reg
            # if(vae_ot_loss != None):
            #     loss = loss + vae_ot_loss
            # else:
            #     vae_ot_loss = 0
            # if(latent_mse_loss != None):
            #     loss = loss + latent_mse_loss
            # else:
            #     latent_mse_loss = 0
            # epoch_pbar.set_postfix(
            #     {"Loss": "{:.3f} | OT={:.3f}, recon_mse={:.3f}, Dynamic_Reg={:.3f}, latent_mse={:.3f}".format(loss, ot_loss, vae_ot_loss,dynamic_reg, latent_mse_loss)})
            # loss.backward()
            # optimizer.step()
            # loss_list.append([loss.item(), ot_loss.item(), dynamic_reg.item()])
    # latent_ODE model prediction
    # latent_ode_model.eval()
    # with torch.no_grad():
    #     recon_obs, first_latent_dist, _, latent_seq, _ = latent_ode_model(train_data, train_tps, batch_size=None, labels = labels)
    # return latent_ode_model, loss_list, recon_obs, first_latent_dist, latent_seq
    return latent_ode_model, loss_list, recon_obs, None, latent_seq

def diffOdeSP_VAESP_time_Train_baseStart_2model(
        train_data, train_tps, latent_ode_model_forward,latent_ode_model_backward, latent_coeff, epochs,
        iters, batch_size, lr, pretrain_iters=200, pretrain_lr=1e-3, kl_coeff=0.0, labels = None,
        cfg=False, w=1, baseStart = [0]
):

    loss_list_forward = []
    optimizer = torch.optim.Adam(params=latent_ode_model_forward.parameters(), lr=lr, betas=(0.95, 0.99))
    latent_ode_model_forward.train()
    for e in range(epochs):
        epoch_pbar = tqdm(range(iters), desc="[ forward Epoch {} ]".format(e + 1))
        for t in epoch_pbar:
            optimizer.zero_grad()

            # random start section
            # di = np.random.choice(["forward", "backward"])
            # di = np.random.choice(["backward"])
            di = np.random.choice(["forward"])
            # start_idx = np.random.randint(0, len(train_tps))
            start_idx = np.random.randint(0, len(train_tps) - 1)
            # start_idx = 0
            # start_idx = np.random.randint(1, len(train_tps) - 1)
            start_tp = train_tps[start_idx]

            # forward part (from start_idx onwards)
            if (start_idx < len(train_tps) - 1 and di == "forward") or start_idx == 0:  # if not the last point
            # if (start_idx < len(train_tps) - 1) or start_idx == 0:  # if not the last point
                # forward time points
                forward_tps = train_tps[start_idx:]
                forward_tps_tensor = torch.FloatTensor(forward_tps)
                # forward data
                forward_data = train_data[start_idx:]
                forward_labels = labels[start_idx:]

                tmp_data= forward_data
                tmp_labels = forward_labels
                tmp_tps = forward_tps

                recon_obs_forward, vae_recon_obs_forward, first_time_true_batch_forward, \
                latent_seq_forward, selected_indices_list_forward, divergence = latent_ode_model_forward(
                    forward_data, forward_tps_tensor, batch_size=batch_size, 
                    # labels=forward_labels, cfg=cfg, w=w, start_idx=0, cell_idx = cell_idx  # start index is 0
                    labels=forward_labels, cfg=cfg, w=w, start_idx=0
                )

                # ======== forward latent ==============
                encoder_latent_seq_forward = []
                for i in range(len(forward_data)):  # loop over the training sections
                    each = forward_data[i]
                    n_samples = each.shape[0]
                    
                    all_indices = np.arange(n_samples)
                    selected_indices = latent_ode_model_forward.model_index
                    selected_samples = each[selected_indices, :]
                    selected_labels = forward_labels[i][selected_indices]
                    input_data = [selected_samples]
                    input_labels = [selected_labels]
                    reconstruction_output = latent_ode_model_forward.diffReconstruct(input_data, input_labels, cfg, w)
                    latent_representation = reconstruction_output[0][0]
                    encoder_latent_seq_forward.append(latent_representation)
                t_data_forward = [torch.FloatTensor(t).to(recon_obs_forward.device) for t in forward_data]
                # forward MSE loss
                true_obs_forward = torch.stack([
                    timepoint[latent_ode_model_forward.model_index, :].to(recon_obs_forward.device) for timepoint in t_data_forward
                ], dim=1)  # [batch_size, timepoints, genes
                mse_loss_forward = F.mse_loss(recon_obs_forward, true_obs_forward)
                # forward latent MSE loss
                latent_true_forward = torch.stack(encoder_latent_seq_forward, dim=1)
                latent_mse_loss_forward = F.mse_loss(latent_true_forward, latent_seq_forward) 


            mse_loss = mse_loss_forward
            latent_mse_loss = latent_mse_loss_forward

            loss = mse_loss + latent_mse_loss

            epoch_pbar.set_postfix(
                {"Forward Loss": "{:.3f} | recon_mse={:.3f},  latent_mse={:.3f}".format(loss, mse_loss, latent_mse_loss)})
            loss.backward()
            optimizer.step()
            loss_list_forward.append([loss.item(), mse_loss.item(), latent_mse_loss.item()])
    # ======================== backward
    # loss_list_backward = []
    # optimizer = torch.optim.Adam(params=latent_ode_model_backward.parameters(), lr=lr, betas=(0.95, 0.99))
    # latent_ode_model_backward.train()
    # for e in range(epochs):
    #     epoch_pbar = tqdm(range(iters), desc="[ backward Epoch {} ]".format(e + 1))
    #     for t in epoch_pbar:
    #         optimizer.zero_grad()
    #         di = np.random.choice(["backward"])
    #         start_idx = np.random.randint(1, len(train_tps))
    #         start_tp = train_tps[start_idx]

    #         # # backward part (before start_idx)
    #         if (start_idx > 0 and di == "backward") or start_idx == len(train_tps)-1:  # if not the first point
    #             # backward time points (reversed)
    #             backward_tps = train_tps[:start_idx+1].flip(0)  # reversed, from start_idx back to 0
    #             backward_tps_tensor = torch.FloatTensor(backward_tps)
                
    #             # backward data (reversed)
    #             backward_data = train_data[:start_idx+1][::-1]
    #             backward_labels = labels[:start_idx+1].flip(0)

    #             recon_obs_backward, vae_recon_obs_backward, first_time_true_batch_backward, \
    #             latent_seq_backward, selected_indices_list_backward,divergence = latent_ode_model_backward(
    #                 backward_data, backward_tps_tensor, batch_size=batch_size, 
    #                 # labels=backward_labels, cfg=cfg, w=w, start_idx=0, cell_idx = cell_idx  # start index is 0
    #                 labels=backward_labels, cfg=cfg, w=w, start_idx=0
    #             )
                
    #             # ============== backward latent ==============
    #             encoder_latent_seq_backward = []
    #             for i in range(len(backward_data)):  # loop over the training sections
    #                 each = backward_data[i]
    #                 n_samples = each.shape[0]
                    
    #                 selected_indices = latent_ode_model_backward.model_index
    #                 selected_samples = each[selected_indices, :]
    #                 selected_labels = backward_labels[i][selected_indices]
    #                 input_data = [selected_samples]
    #                 input_labels = [selected_labels]
    #                 reconstruction_output = latent_ode_model_backward.diffReconstruct(input_data, input_labels, cfg, w)
    #                 latent_representation = reconstruction_output[0][0]
    #                 encoder_latent_seq_backward.append(latent_representation)
    #             t_data_backward = [torch.FloatTensor(t).to(recon_obs_backward.device) for t in backward_data]
    #             # backward MSE loss
    #             true_obs_backward = torch.stack([
    #                 timepoint[latent_ode_model_backward.model_index, :].to(recon_obs_backward.device) for timepoint in t_data_backward
    #             ], dim=1)  # [batch_size, timepoints, genes
    #             mse_loss_backward = F.mse_loss(recon_obs_backward, true_obs_backward)
    #             # backward latent MSE loss
    #             latent_true_backward = torch.stack(encoder_latent_seq_backward, dim=1)
    #             latent_mse_loss_backward = F.mse_loss(latent_true_backward, latent_seq_backward) 

    #         mse_loss = mse_loss_backward
    #         latent_mse_loss = latent_mse_loss_backward

    #         loss = mse_loss + latent_mse_loss

    #         epoch_pbar.set_postfix(
    #             {"Backward Loss": "{:.3f} | recon_mse={:.3f},  latent_mse={:.3f}".format(loss, mse_loss, latent_mse_loss)})
    #         loss.backward()
    #         optimizer.step()
    #         loss_list_backward.append([loss.item(), mse_loss.item(), latent_mse_loss.item()])                   


    return latent_ode_model_forward, latent_ode_model_backward


def diffTrueLatent(latent_ode_model, true_data, tps):
    t_data = [torch.FloatTensor(t) for t in true_data]
    latent = [latent_ode_model.vae_model.encode(t) for t in t_data]
    return latent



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
        # _, latent_pred, all_pred_data = latent_ode_model.predict(traj_data, tps, n_cells=n_cells, labels=labels)
        # _, latent_pred, all_pred_data, vae_all_pred_data = latent_ode_model.time_predict_diff_numV2(traj_data, tps, n_cells=n_cells, labels=labels)
        _, latent_pred, all_pred_data, vae_all_pred_data = latent_ode_model.time_predict(traj_data, tps, n_cells=n_cells, labels=labels)
        # all_pred_data = all_pred_data.cpu().detach().numpy()  # (# cells, # tps, # genes)
    return latent_pred, None 

def diffOdeSP_VAESP_time_baseSlice_Predict(latent_ode_model, traj_data, tps, n_cells, labels, base_slice):
    '''
    Prediction from base_slice.
    '''
    latent_ode_model.eval()
    with torch.no_grad():
        _, latent_pred, all_pred_data, vae_all_pred_data = latent_ode_model.time_predict_adj_time(traj_data, tps, n_cells=n_cells, labels=labels, base_slice=base_slice)
    return latent_pred, None 

def diffOdeSP_VAESP_time_baseSlice_Predict_v2(latent_ode_model, traj_data, tps, n_cells, labels, base_slice, direction = "forward"):
    '''
    Prediction from base_slice.
    '''
    latent_ode_model.eval()
    with torch.no_grad():
        _, latent_pred, all_pred_data, vae_all_pred_data = latent_ode_model.time_predict_adj_time_baseSlice(traj_data, tps, n_cells=n_cells, labels=labels, base_slice=base_slice, direction = direction)
    return latent_pred, None 

def diffOdeSP_VAESP_time_baseSlice_Predict_baseStart(latent_ode_model, traj_data, tps, n_cells, labels, base_slice):
    '''
    Prediction from base_slice.
    '''
    latent_ode_model.eval()
    with torch.no_grad():
        _, latent_pred, all_pred_data, vae_all_pred_data = latent_ode_model.time_predict_adj_time_baseStart(traj_data, tps, n_cells=n_cells, labels=labels, base_slice=base_slice)
    return latent_pred, None 



