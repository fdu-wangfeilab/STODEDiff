import torch
import torch.nn as nn
import torch.distributions as dist
import numpy as np

from model.diff_model import *
from model.diff_scheduler import NoiseScheduler
from model.diff_train import *
from model.diff_sample import *
from process.data import *

# ===========================================


   
class diff_ODESP_VAESP_time_model_randomStart(nn.Module):
    '''
    scNODE model.
    '''
    def __init__(self, input_dim, latent_dim, output_dim, latent_encoder, diffeq_decoder, 
                 obs_decoder, diff_decoder, vae_model,device):
        '''
        Initialize scNODE model.
        :param input_dim (int): Input space size.
        :param latent_dim (int): Latent space size.
        :param output_dim (int): Output space size.
        :param latent_encoder (LinearVAENet): VAE encoder.
        :param diffeq_decoder (ODE): Differential equation solver.
        :param obs_decoder (LinearNet): VAE decoder.
        '''
        super(diff_ODESP_VAESP_time_model_randomStart, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.device = device
        # -----
        assert isinstance(latent_encoder, LinearVAENetSPCond)
        self.latent_encoder = latent_encoder
        self.diffeq_decoder = diffeq_decoder
        self.obs_decoder = obs_decoder
        self.diff_decoder = diff_decoder
        self.vae_model = vae_model
        self.cell_index = None


    def forward(self, data, tps, batch_size=None, labels = None, cfg=False, w=1, start_idx = 0):
        '''
        scNODE generative process.
        :param data (list of torch.FloatTensor): A list of cell-by-gene expression matrices at every timepoint.
        :param tps (torch.FloatTensor): A list of timepoints to predict.
        :param batch_size (int or None): The batch size (default is None).
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (batch size, # tps, # genes)
        '''
        first_tp_data = data[start_idx]
        first_label = labels[start_idx]
        if batch_size is not None:
            cell_idx = np.random.choice(np.arange(first_tp_data.shape[0]), size = batch_size, replace = (first_tp_data.shape[0] < batch_size))
            first_tp_data = first_tp_data[cell_idx, :]
            first_label = first_label[cell_idx]
            self.model_index = cell_idx
            
        
        first_latent_sample = self.vae_model.encode(first_tp_data, first_label)

        latent_seq = self.diffeq_decoder(first_latent_sample, tps) # B T=train K tensor

        B, T, K = latent_seq.shape

        # ------------------------------------
        selected_indices_list = []
        if batch_size is not None:
            selected = torch.stack([labels[i][cell_idx] for i in range(len(labels))], dim=0) # TODO 1  # shape: (4, index_num)
        else:
            selected = torch.stack([labels[i] for i in range(len(labels))], dim =1 )
        # selected list[ batch * 3  ]
        labels = selected.reshape(B * T, labels.shape[-1])  # (B*T, K)
        
        latent_value = latent_seq.reshape(B*T, self.latent_dim) # B*T K tensor
        recon_obs =  self.ddim_impute(latent_value, self.device, labels, cfg, w)# (batch size, # tps, # genes)
        recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        vae_recon_obs = None
        return recon_obs, vae_recon_obs, first_tp_data, latent_seq, selected_indices_list
    
    def ddim_impute(self,noise_data, device, labels, cfg, w):

        diffusion_step = 1500
        batch_size = 2048 #2048 

        # hyperparameters
        # mask
        model = self.diff_decoder
        cell_num = noise_data.shape[0]
        gene_num = self.output_dim
        
        mask = torch.zeros(gene_num, dtype=torch.float32, device=device)


        seed = 1202
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        

        diffusion_step = diffusion_step

        gt = torch.rand(cell_num, gene_num, device=device)
        noise_scheduler = NoiseScheduler(
            num_timesteps=diffusion_step,
            beta_schedule='cosine'
        )
        

        test_dataloader = get_data_loader_oneV4SP(
            data_ary=gt,
            cond1 = noise_data,
            cond2 = labels,
            batch_size=batch_size,  # 33 1024    994 512
            is_shuffle=False)

        # sample
        imputation = ddim_sample_stDiffV4SP(model,
                                        eta = 0.5,
                                    device=device,
                                    dataloader=test_dataloader,
                                    noise_scheduler=noise_scheduler,
                                    mask=mask,
                                    gt=gt,
                                    sample_steps=10,
                                    num_step=diffusion_step,#(diffusion_step) // 2, # diffusion_step,
                                    sample_shape=(cell_num, gene_num),
                                    is_condi=True,
                                    sample_intermediate=diffusion_step,#(diffusion_step) // 2,#diffusion_step,
                                    model_pred_type='noise',
                                    is_classifier_guidance=cfg,
                                    omega=w)

        return imputation 



    def time_predict(self, traj_data, tps_to_predict, n_cells, labels): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Case of different numbers of cells per section.
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        first_tp_data = traj_data[0]
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[0])
        repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        return first_latent_sample, latent_seq, None, None # NOTE: also return the list of latent variables

    def diffReconstruct(self, data, labels, cfg, w):
        '''
        Compute latent variables corresponding to a list of expression matrices.
        :param data (list of torch.FloatTensor): A list of cell-by-gene expression matrices at every timepoint.
        :return:
            (list of np.ndarray) A list of latent variables obtained from VAE encoding.
            (list of np.ndarray) A list of VAE reconstructed data.
        '''
        latent_list = []
        recons_list = []
        for t  in list(range(0, len(data))):
            t_data = data[t]
            t_labels = labels[t]
            latent_sample = self.vae_model.encode(t_data, t_labels)
            # Convert latent variables (at all timepoints) back to the gene space
            t_labels = torch.FloatTensor(t_labels)
            # vae decoder
            recon_obs =  self.vae_model.decoder(latent_sample, t_labels)# (batch size, # tps, # genes)
            latent_list.append(latent_sample)
            recons_list.append(recon_obs)
        return latent_list, recons_list

    def _sampleGaussian(self, mean, std):
        '''
        Sampling with the re-parametric trick.
        '''
        d = dist.normal.Normal(torch.Tensor([0.]), torch.Tensor([1.]))
        r = d.sample(mean.size()).squeeze(-1)
        x = r * std.float() + mean.float()
        return x
    def computeDrift(self, traj_data, tps_to_predict, labels):
        '''
        Compute drifts corresponding to a list of latent variables.
        :param latent_var (torch.FloatTensor): Latent variable.
        :return: (list of torch.FloatTensor) Drift.
        '''
        first_tp_data = traj_data[0]
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[0])
        first_latent_sample = self._sampleGaussian(first_latent_mean, first_latent_std)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        drift_seq = []
        for i, t in enumerate(tps_to_predict):
            states_at_t = latent_tmp[:, i, :]  # shape: (batch_size, state_dim)
            drift_at_t = self.diffeq_decoder.net.forwardWithTime(t, states_at_t)
            drift_seq.append(drift_at_t)
            
        drift = torch.stack(drift_seq, dim=1)    
        delta_z = latent_tmp[:, 1:, :] - latent_tmp[:, :-1, :]
        dt = tps_to_predict[1:] - tps_to_predict[:-1]

        approx = drift[:, :-1, :] * dt.view(1, -1, 1)

        cos_sim = F.cosine_similarity(delta_z, approx, dim=-1)
        print(cos_sim.mean(), cos_sim.std())
        return drift 
    def encodeBatch(
            self, 
            dataloader, 
            device='cuda', 
            out='latent', 
            batch_id=None,
            return_idx=False, 
            eval=False
        ):
        """
        Inference
        
        Parameters
        ----------
        dataloader
            An iterable over the given dataset for inference.
        device
            'cuda' or 'cpu' for . Default: 'cuda'.
        out
            The inference layer for output. If 'latent', output latent feature z. If 'impute', output imputed gene expression matrix. Default: 'latent'. 
        batch_id
            If None, use batch 0 decoder to infer for all samples. Else, use the corresponding decoder according to the sample batch id to infer for each sample.
        return_idx
            Whether return the dataloader sample index. Default: False.
        eval
            If True, set the model to evaluation mode. If False, set the model to train mode. Default: False.
        
        Returns
        -------
        Inference layer and sample index (if return_idx=True).
        """
        if eval:
            self.eval()
        else:
            self.train()
        indices = np.zeros(dataloader.dataset.shape[0])
        if out == 'latent':
            output = np.zeros((dataloader.dataset.shape[0], self.latent_dim))
            
            for x,y,idx in dataloader:
                x = x.float()
                
                latent_mean, latent_std = self.latent_encoder(x)
                z = self._sampleGaussian(latent_mean, latent_std)
                output[idx] = z.detach().cpu().numpy()
                indices[idx] = idx

        if return_idx:
            return output, indices
        else:
            return output
from torch.autograd import grad as torch_grad
