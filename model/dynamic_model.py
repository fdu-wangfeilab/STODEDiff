import torch
import torch.nn as nn
import torch.distributions as dist
import numpy as np

from model.layer import  LinearVAENet
from model.diff_model import *
from model.diff_scheduler import NoiseScheduler
from model.diff_train import *
from model.diff_sample import *
from process.data import *
# from model.layer import *

# ===========================================


   
class diff_ODESP_time_model(nn.Module):
    '''
    scNODE model.
    '''
    def __init__(self, input_dim, latent_dim, output_dim, latent_encoder, diffeq_decoder, obs_decoder, diff_decoder, vae_model,device):
        '''
        Initialize scNODE model.
        :param input_dim (int): Input space size.
        :param latent_dim (int): Latent space size.
        :param output_dim (int): Output space size.
        :param latent_encoder (LinearVAENet): VAE encoder.
        :param diffeq_decoder (ODE): Differential equation solver.
        :param obs_decoder (LinearNet): VAE decoder.
        '''
        super(diff_ODESP_time_model, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.device = device
        # -----
        assert isinstance(latent_encoder, LinearVAENet)
        self.latent_encoder = latent_encoder
        self.diffeq_decoder = diffeq_decoder
        self.obs_decoder = obs_decoder
        self.diff_decoder = diff_decoder
        self.vae_model = vae_model
        self.cell_index = None


    def forward(self, data, tps, batch_size=None, labels = None):
        '''
        scNODE generative process.
        :param data (list of torch.FloatTensor): A list of cell-by-gene expression matrices at every timepoint.
        :param tps (torch.FloatTensor): A list of timepoints to predict.
        :param batch_size (int or None): The batch size (default is None).
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (batch size, # tps, # genes)
        '''
        first_tp_data = data[0]
        if batch_size is not None:
            cell_idx = np.random.choice(np.arange(first_tp_data.shape[0]), size = batch_size, replace = (first_tp_data.shape[0] < batch_size))
            first_tp_data = first_tp_data[cell_idx, :]
            # labels = labels[cell_idx]
            self.model_index = cell_idx
            
        # Map data at the first timepoint to the VAE latent space
        # first_latent_mu, first_latent_std = self.latent_encoder(first_tp_data)
        # first_latent_dist = dist.Normal(first_latent_mu, first_latent_std)
        # first_latent_sample = self._sampleGaussian(first_latent_mu, first_latent_std)
        first_latent_sample = self.vae_model.encode(first_tp_data)
        # first_latent_sample = torch.FloatTensor(first_latent)#.to(self.device)
        # Predict forward with ODE solver in the latent space
        latent_seq = self.diffeq_decoder(first_latent_sample, tps) # B T=train K tensor
        # Convert latent variables (at all timepoints) back to the gene space
        B, T, K = latent_seq.shape
        # labels = np.tile(labels, T)
        # labels = torch.FloatTensor(labels)
        # labels = labels.repeat((T, 1)) # T B K tensor
        # if batch_size is not None:
        #     selected = np.array([labels[i][cell_idx] for i in range(len(labels)) if i != 1])  # shape: (4, index_num)
        # else:
        #     selected = np.array([labels[i] for i in range(len(labels)) if i != 1])
        # labels = selected.flatten()
        # ------------------------
        # selected = []
        # selected_indices_list = []
        
        # for i in range(len(labels)):
        #     num_cells = labels[i].shape[0]
        #     sampled_indices = np.random.choice(num_cells, size=first_latent_sample.shape[0], replace=(num_cells < first_latent_sample.shape[0]))
        #     selected.append(labels[i][sampled_indices])
        #     selected_indices_list.append(sampled_indices)  # record indices
        # selected = np.array(selected)  # shape: (time, batch_size, ...)
        # ------------------------------------
        selected_indices_list = []
        if batch_size is not None:
            selected = np.array([labels[i][cell_idx] for i in range(len(labels))])  # shape: (4, index_num)
            # selected = []
        else:
            selected = np.array([labels[i] for i in range(len(labels))])
            # selected_indices_list = [np.arange(labels[i].shape[0]) for i in range(len(labels))]
            
        labels = np.concatenate(selected, axis=0) # shape: (index_num, )
        labels = torch.FloatTensor(labels)
        
        latent_value = latent_seq.reshape(B*T, self.latent_dim) # B*T K tensor
        recon_obs =  self.ddim_impute(latent_value, self.device, labels)# (batch size, # tps, # genes)
        recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae devoder
        vae_recon_obs = self.vae_model.decode(latent_seq) # (batch size, # tps, # genes)
        # recon_obs = vae_recon_obs
        return recon_obs, vae_recon_obs, first_tp_data, latent_seq, selected_indices_list
    
    def diffusion_impute(self,noise_data, device):

        diffusion_step = 1500
        batch_size = 2048
        # device = torch.device('cuda:2')
        # device = torch.device('cpu')

        # hyperparameters
        # mask
        model = self.diff_decoder
        cell_num = noise_data.shape[0]
        gene_num = self.output_dim
        # mask = np.ones((gene_num,), dtype='float32')
        # gene_ids_test = list(range(gene_num))
        # mask[gene_ids_test] = 0
        
        mask = torch.zeros(gene_num, dtype=torch.float32, device=device)


        seed = 1202
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # model.to(device)

        diffusion_step = diffusion_step

        gt = torch.rand(cell_num, gene_num, device=device)
        # gt = np.random.rand(cell_num, gene_num)
        noise_scheduler = NoiseScheduler(
            num_timesteps=diffusion_step,
            beta_schedule='cosine'
        )
        # # extrapolation
        # test_cond1_latent = np.zeros_like(test_cond1_latent) 

        test_dataloader = get_data_loader_oneV4(
            data_ary=gt,
            cond = noise_data,
            batch_size=batch_size,  # 33 1024    994 512
            is_shuffle=False)

        # sample
        imputation = sample_stDiff_oneV4(model,
                                    device=device,
                                    dataloader=test_dataloader,
                                    noise_scheduler=noise_scheduler,
                                    mask=mask,
                                    gt=gt,
                                    num_step=diffusion_step,#(diffusion_step) // 2, # diffusion_step,
                                    sample_shape=(cell_num, gene_num),
                                    is_condi=True,
                                    sample_intermediate=diffusion_step,#(diffusion_step) // 2,#diffusion_step,
                                    model_pred_type='noise',
                                    is_classifier_guidance=False,
                                    omega=0.2)

        return imputation 

    
    def ddim_impute(self,noise_data, device, labels):

        diffusion_step = 1500
        batch_size = 2048
        # device = torch.device('cuda:2')
        # device = torch.device('cpu')

        # hyperparameters
        # mask
        model = self.diff_decoder
        cell_num = noise_data.shape[0]
        gene_num = self.output_dim
        # mask = np.ones((gene_num,), dtype='float32')
        # gene_ids_test = list(range(gene_num))
        # mask[gene_ids_test] = 0
        
        mask = torch.zeros(gene_num, dtype=torch.float32, device=device)


        seed = 1202
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # model.to(device)

        diffusion_step = diffusion_step

        gt = torch.rand(cell_num, gene_num, device=device)
        # gt = np.random.rand(cell_num, gene_num)
        noise_scheduler = NoiseScheduler(
            num_timesteps=diffusion_step,
            beta_schedule='cosine'
        )
        
        # # extrapolation
        # test_cond1_latent = np.zeros_like(test_cond1_latent) 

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
                                    is_classifier_guidance=False,
                                    omega=0.2)

        return imputation 

   
    def predict(self, first_tp_data, tps_to_predict, n_cells,labels): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        # first_latent_mean, first_latent_std = self.latent_encoder(first_tp_data)
        # repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        # repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
        # repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
        # first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        first_latent_sample = self.vae_model.encode(first_tp_data)
        # first_latent_sample = torch.FloatTensor(first_latent)
        latent_seq = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        B, T, K = latent_seq.shape
        # labels = np.tile(labels, T)
        # labels = torch.FloatTensor(labels)
        # labels = labels.repeat((T, 1)) # T B K tensor
        selected = np.array([labels[i] for i in range(len(labels))])
        # labels = selected.flatten()
        labels = np.concatenate(selected, axis=0) # shape: (index_num, )
        labels = torch.FloatTensor(labels)
        
        latent_value = latent_seq.reshape(B*T, self.latent_dim)
        recon_obs =  self.ddim_impute(latent_value, self.device, labels)# (batch size, # tps, # genes)
        recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # recon_obs = self.vae_model.decode(latent_seq)
        return first_latent_sample, latent_seq, recon_obs # NOTE: also return the list of latent variables
    def time_predict(self, first_tp_data, tps_to_predict, n_cells): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Case of different numbers of cells per section.
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data)
        repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
        repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        # first_latent_sample = self.vae_model.encode(first_tp_data)
        # first_latent_sample = torch.FloatTensor(first_latent)
        latent_seq = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        vae_recon_obs = self.vae_model.decode(latent_seq)
        recon_obs = vae_recon_obs
        return first_latent_sample, latent_seq, recon_obs, vae_recon_obs # NOTE: also return the list of latent variables

    def time_predict_diff_num(self, traj_data, tps_to_predict, n_cells): # NOTE: use first_tp_data instead of first_tp_dist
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
            first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data)
            latent_seq = []
            for i in range((tps_to_predict.shape[0])):
                idx = int(tps_to_predict[i].cpu().item())
                n_cells = traj_data[idx].shape[0]
                repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
                repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
                repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
                first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
                latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
                latent_seq.append(latent_tmp[:,i,:])
            # first_latent_sample = self.vae_model.encode(first_tp_data)
            # first_latent_sample = torch.FloatTensor(first_latent)
            # B, T, K = latent_seq.shape
            # latent_value = latent_seq.reshape(B*T, self.latent_dim)
            # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
            # vae decoder
            # vae_recon_obs = self.vae_model.decode(latent_seq)
            # recon_obs = vae_recon_obs
            return first_latent_sample, latent_seq, None, None # NOTE: also return the list of latent variables
    def time_predict_diff_numV2(self, traj_data, tps_to_predict, n_cells): # NOTE: use first_tp_data instead of first_tp_dist
            first_tp_data = traj_data[0]
            first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data)
            latent_seq = []
            for i in range((tps_to_predict.shape[0])):
                idx = int(tps_to_predict[i].cpu().item())
                n_cells = traj_data[idx].shape[0]
                repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
                repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
                repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
                # repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
                # repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
                first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
                latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
                latent_seq.append(latent_tmp[:,i,:])
            # first_latent_sample = self.vae_model.encode(first_tp_data)
            # first_latent_sample = torch.FloatTensor(first_latent)
            # B, T, K = latent_seq.shape
            # latent_value = latent_seq.reshape(B*T, self.latent_dim)
            # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
            # vae decoder
            # vae_recon_obs = self.vae_model.decode(latent_seq)
            # recon_obs = vae_recon_obs
            return first_latent_sample, latent_seq, None, None # NOTE: also return the list of latent variables



    def computeDrift(self, latent_var):
        '''
        Compute drifts corresponding to a list of latent variables.
        :param latent_var (torch.FloatTensor): Latent variable.
        :return: (list of torch.FloatTensor) Drift.
        '''
        # drift_seq = []
        # for i in range(latent_seq.shape[1]):
        #     drift_seq.append()
        # drift_seq = torch.moveaxis(torch.concatenate(drift_seq, dim=0), [0, 1, 2], [1, 0, 2])  # (# cells, # tps, latent size)
        drift = self.diffeq_decoder.net.forwardWithTime(None, latent_var)
        return drift


    def diffReconstruct2(self, data):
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
            # t_labels = labels[t]
            # latent_mean, latent_std = self.latent_encoder(torch.FloatTensor(t_data))
            # latent_sample = self._sampleGaussian(latent_mean, latent_std)
            # recon_obs = self.diffusion_impute(latent_sample, self.device)
            latent_sample = self.vae_model.encode(t_data)
            # Convert latent variables (at all timepoints) back to the gene space
            # t_labels = torch.FloatTensor(t_labels)
            # recon_obs =  self.ddim_impute(latent_sample, self.device, t_labels)# (batch size, # tps, # genes)
            # vae decoder
            # recon_obs =  self.vae_model.decode(latent_sample)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
            latent_list.append(latent_sample)
            # recons_list.append(recon_obs)
        return latent_list, None 

    def diffReconstruct(self, data, labels):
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
            # latent_mean, latent_std = self.latent_encoder(torch.FloatTensor(t_data))
            # latent_sample = self._sampleGaussian(latent_mean, latent_std)
            # recon_obs = self.diffusion_impute(latent_sample, self.device)
            latent_sample = self.vae_model.encode(t_data)
            # Convert latent variables (at all timepoints) back to the gene space
            t_labels = torch.FloatTensor(t_labels)
            recon_obs =  self.ddim_impute(latent_sample, self.device, t_labels)# (batch size, # tps, # genes)
            # vae decoder
            # recon_obs =  self.vae_model.decode(latent_sample)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
            latent_list.append(latent_sample)
            recons_list.append(recon_obs)
        return latent_list, recons_list

    def vaeReconstruct(self, data):
        '''
        Compute latent variables corresponding to a list of expression matrices.
        :param data (list of torch.FloatTensor): A list of cell-by-gene expression matrices at every timepoint.
        :return:
            (list of np.ndarray) A list of latent variables obtained from VAE encoding.
            (list of np.ndarray) A list of VAE reconstructed data.
        '''
        latent_list = []
        recons_list = []
        for t, t_data in enumerate(data):
            latent_mean, latent_std = self.latent_encoder(torch.FloatTensor(t_data))
            latent_sample = self._sampleGaussian(latent_mean, latent_std)
            recon_obs = self.obs_decoder(latent_sample)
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
                # z = torch.clamp(z, -1, 1)
                output[idx] = z.detach().cpu().numpy()
                indices[idx] = idx

        if return_idx:
            return output, indices
        else:
            return output

class diff_ODESP_VAESP_time_model(nn.Module):
    '''
    scNODE model.
    '''
    def __init__(self, input_dim, latent_dim, output_dim, latent_encoder, diffeq_decoder, obs_decoder, diff_decoder, vae_model,device):
        '''
        Initialize scNODE model.
        :param input_dim (int): Input space size.
        :param latent_dim (int): Latent space size.
        :param output_dim (int): Output space size.
        :param latent_encoder (LinearVAENet): VAE encoder.
        :param diffeq_decoder (ODE): Differential equation solver.
        :param obs_decoder (LinearNet): VAE decoder.
        '''
        super(diff_ODESP_VAESP_time_model, self).__init__()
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


    def forward(self, data, tps, batch_size=None, labels = None, cfg=False, w=1):
        '''
        scNODE generative process.
        :param data (list of torch.FloatTensor): A list of cell-by-gene expression matrices at every timepoint.
        :param tps (torch.FloatTensor): A list of timepoints to predict.
        :param batch_size (int or None): The batch size (default is None).
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (batch size, # tps, # genes)
        '''
        first_tp_data = data[0]
        first_label = labels[0]
        if batch_size is not None:
            cell_idx = np.random.choice(np.arange(first_tp_data.shape[0]), size = batch_size, replace = (first_tp_data.shape[0] < batch_size))
            first_tp_data = first_tp_data[cell_idx, :]
            first_label = first_label[cell_idx]
            # labels = labels[cell_idx]
            self.model_index = cell_idx
            
        # Map data at the first timepoint to the VAE latent space
        # first_latent_mu, first_latent_std = self.latent_encoder(first_tp_data)
        # first_latent_dist = dist.Normal(first_latent_mu, first_latent_std)
        # first_latent_sample = self._sampleGaussian(first_latent_mu, first_latent_std)
        
        first_latent_sample = self.vae_model.encode(first_tp_data, first_label)
        # first_latent_sample = torch.FloatTensor(first_latent)#.to(self.device)
        # Predict forward with ODE solver in the latent space
        latent_seq = self.diffeq_decoder(first_latent_sample, tps) # B T=train K tensor
        # Convert latent variables (at all timepoints) back to the gene space
        B, T, K = latent_seq.shape
        # labels = np.tile(labels, T)
        # labels = torch.FloatTensor(labels)
        # labels = labels.repeat((T, 1)) # T B K tensor
        # if batch_size is not None:
        #     selected = np.array([labels[i][cell_idx] for i in range(len(labels)) if i != 1])  # shape: (4, index_num)
        # else:
        #     selected = np.array([labels[i] for i in range(len(labels)) if i != 1])
        # labels = selected.flatten()
        # ------------------------
        # selected = []
        # selected_indices_list = []
        
        # for i in range(len(labels)):
        #     num_cells = labels[i].shape[0]
        #     sampled_indices = np.random.choice(num_cells, size=first_latent_sample.shape[0], replace=(num_cells < first_latent_sample.shape[0]))
        #     selected.append(labels[i][sampled_indices])
        #     selected_indices_list.append(sampled_indices)  # record indices
        # selected = np.array(selected)  # shape: (time, batch_size, ...)
        # ------------------------------------
        selected_indices_list = []
        if batch_size is not None:
            selected = np.array([labels[i][cell_idx] for i in range(len(labels))])  # shape: (4, index_num)
            # selected = []
        else:
            selected = np.array([labels[i] for i in range(len(labels))])
            # selected_indices_list = [np.arange(labels[i].shape[0]) for i in range(len(labels))]
            
        labels = np.concatenate(selected, axis=0) # shape: (index_num, )
        labels = torch.FloatTensor(labels)
        
        latent_value = latent_seq.reshape(B*T, self.latent_dim) # B*T K tensor
        # recon_obs =  self.ddim_impute(latent_value, self.device, labels, cfg, w)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae devoder
        vae_recon_obs = self.vae_model.decoder(latent_value, labels) # (batch size, # tps, # genes) # TODO 
        recon_obs = vae_recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        vae_recon_obs = None
        # recon_obs = vae_recon_obs
        return recon_obs, vae_recon_obs, first_tp_data, latent_seq, selected_indices_list
    
    def ddim_impute(self,noise_data, device, labels, cfg, w):

        diffusion_step = 1500
        batch_size = 2048 #2048 
        # batch_size = 2048
        # device = torch.device('cuda:2')
        # device = torch.device('cpu')

        # hyperparameters
        # mask
        model = self.diff_decoder
        cell_num = noise_data.shape[0]
        gene_num = self.output_dim
        # mask = np.ones((gene_num,), dtype='float32')
        # gene_ids_test = list(range(gene_num))
        # mask[gene_ids_test] = 0
        
        mask = torch.zeros(gene_num, dtype=torch.float32, device=device)


        seed = 1202
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # model.to(device)

        diffusion_step = diffusion_step

        gt = torch.rand(cell_num, gene_num, device=device)
        # gt = np.random.rand(cell_num, gene_num)
        noise_scheduler = NoiseScheduler(
            num_timesteps=diffusion_step,
            beta_schedule='cosine'
        )
        
        # # extrapolation
        # test_cond1_latent = np.zeros_like(test_cond1_latent) 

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
                                    # is_classifier_guidance=False, # TODO
                                    omega=w)

        return imputation 


    def time_predict_diff_num(self, traj_data, tps_to_predict, n_cells): # NOTE: use first_tp_data instead of first_tp_dist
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
            first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data)
            latent_seq = []
            for i in range((tps_to_predict.shape[0])):
                idx = int(tps_to_predict[i].cpu().item())
                n_cells = traj_data[idx].shape[0]
                repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
                repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
                repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
                first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
                latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
                latent_seq.append(latent_tmp[:,i,:])
            # first_latent_sample = self.vae_model.encode(first_tp_data)
            # first_latent_sample = torch.FloatTensor(first_latent)
            # B, T, K = latent_seq.shape
            # latent_value = latent_seq.reshape(B*T, self.latent_dim)
            # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
            # vae decoder
            # vae_recon_obs = self.vae_model.decode(latent_seq)
            # recon_obs = vae_recon_obs
            return first_latent_sample, latent_seq, None, None # NOTE: also return the list of latent variables
    def time_predict_diff_numV2(self, traj_data, tps_to_predict, n_cells, labels): # NOTE: use first_tp_data instead of first_tp_dist
            first_tp_data = traj_data[0]
            first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[0])
            latent_seq = []
            for i in range((tps_to_predict.shape[0])):
                idx = int(tps_to_predict[i].cpu().item())
                n_cells = traj_data[idx].shape[0]
                repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
                repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
                repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
                # repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
                # repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
                first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
                latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
                latent_seq.append(latent_tmp[:,i,:])
            # first_latent_sample = self.vae_model.encode(first_tp_data)
            # first_latent_sample = torch.FloatTensor(first_latent)
            # B, T, K = latent_seq.shape
            # latent_value = latent_seq.reshape(B*T, self.latent_dim)
            # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
            # vae decoder
            # vae_recon_obs = self.vae_model.decode(latent_seq)
            # recon_obs = vae_recon_obs
            return first_latent_sample, latent_seq, None, None # NOTE: also return the list of latent variables

    def time_predict_adj_time(self, traj_data, tps_to_predict, n_cells, labels, base_slice): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Prediction starts from base_slice instead of section 0.
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        first_tp_data = traj_data[base_slice]
        tps_to_predict = [i-base_slice for i in tps_to_predict]
        tps_to_predict = torch.FloatTensor(tps_to_predict)
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[base_slice])
        repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # vae_recon_obs = self.vae_model.decode(latent_seq)
        # recon_obs = vae_recon_obs
        return first_latent_sample, latent_seq, None, None
     
    def time_predict_adj_time_baseSlice(self, traj_data, tps_to_predict, n_cells, labels, base_slice, direction = "forward"): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Prediction starts from base_slice instead of section 0.
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        if direction == "forward":
            base_data = traj_data[base_slice]
            # reorder data so that base_slice comes first
            new_traj_data = [base_data] + traj_data[base_slice+1:]
            first_tp_data = new_traj_data[0]
            # tps_relative = [t - base_slice for t in tps_to_predict]
            # zero_idx = tps_relative.index(0)
            tps_relative = [t - 0 for t in tps_to_predict]
            zero_idx = tps_relative.index(base_slice)
            # reorder time points so that 0 comes first
            # new_tps_relative = [0] + tps_relative[zero_idx+1:]
            new_tps_relative = [base_slice] + tps_relative[zero_idx+1:]
            tps_to_predict = torch.FloatTensor(new_tps_relative)
        elif direction == "backward":
            base_data = traj_data[base_slice]
            # reorder data so that base_slice comes last (backward direction)
            new_traj_data = traj_data[:base_slice] + [base_data]
            # reverse the order so that base_slice comes first
            new_traj_data = list(reversed(new_traj_data))
            first_tp_data = new_traj_data[0]
            # relative time (negative before base_slice)
            # tps_relative = [base_slice - t for t in tps_to_predict]
            # reverse the time order so that 0 (base_slice) comes first
            # tps_relative = list(reversed(tps_relative))
            tps_relative = list(reversed(tps_to_predict))
            # make sure time 0 comes first
            # zero_idx = tps_relative.index(0)
            zero_idx = tps_relative.index(base_slice)
            # new_tps_relative = [0] + tps_relative[zero_idx+1:] if zero_idx < len(tps_relative)-1 else [0]
            new_tps_relative = [base_slice] + tps_relative[zero_idx+1:] 
            
            tps_to_predict = torch.FloatTensor(new_tps_relative)
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[base_slice])
        repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # vae_recon_obs = self.vae_model.decode(latent_seq)
        # recon_obs = vae_recon_obs
        return first_latent_sample, latent_seq, None, None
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
        # repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
        # repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        # first_latent_sample = self.vae_model.encode(first_tp_data)
        # first_latent_sample = torch.FloatTensor(first_latent)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # vae_recon_obs = self.vae_model.decode(latent_seq)
        # recon_obs = vae_recon_obs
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
            # latent_mean, latent_std = self.latent_encoder(torch.FloatTensor(t_data))
            # latent_sample = self._sampleGaussian(latent_mean, latent_std)
            # recon_obs = self.diffusion_impute(latent_sample, self.device)
            latent_sample = self.vae_model.encode(t_data, t_labels)
            # Convert latent variables (at all timepoints) back to the gene space
            t_labels = torch.FloatTensor(t_labels)
            # recon_obs =  self.ddim_impute(latent_sample, self.device, t_labels, cfg, w)# (batch size, # tps, # genes)
            # vae decoder
            recon_obs =  self.vae_model.decoder(latent_sample, t_labels)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
            latent_list.append(latent_sample)
            recons_list.append(recon_obs)
        return latent_list, recons_list

    def vaeReconstruct(self, data):
        '''
        Compute latent variables corresponding to a list of expression matrices.
        :param data (list of torch.FloatTensor): A list of cell-by-gene expression matrices at every timepoint.
        :return:
            (list of np.ndarray) A list of latent variables obtained from VAE encoding.
            (list of np.ndarray) A list of VAE reconstructed data.
        '''
        latent_list = []
        recons_list = []
        for t, t_data in enumerate(data):
            latent_mean, latent_std = self.latent_encoder(torch.FloatTensor(t_data))
            latent_sample = self._sampleGaussian(latent_mean, latent_std)
            recon_obs = self.obs_decoder(latent_sample)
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
                # z = torch.clamp(z, -1, 1)
                output[idx] = z.detach().cpu().numpy()
                indices[idx] = idx

        if return_idx:
            return output, indices
        else:
            return output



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
            # labels = labels[cell_idx]
            self.model_index = cell_idx
            
        
        first_latent_sample = self.vae_model.encode(first_tp_data, first_label)

        latent_seq = self.diffeq_decoder(first_latent_sample, tps) # B T=train K tensor

        B, T, K = latent_seq.shape

        # ------------------------------------
        selected_indices_list = []
        if batch_size is not None:
            # selected = np.array([labels[i][cell_idx] for i in range(len(labels))])  # shape: (4, index_num)
            selected = torch.stack([labels[i][cell_idx] for i in range(len(labels))], dim=0) # TODO 1  # shape: (4, index_num)
        else:
            # selected = np.array([labels[i] for i in range(len(labels))])
            selected = torch.stack([labels[i] for i in range(len(labels))], dim =1 )
        # selected list[ batch * 3  ]
        # labels = np.concatenate(selected, axis=0) # shape: (T * B,  3) concatenation
        # labels = torch.FloatTensor(labels)
        labels = selected.reshape(B * T, labels.shape[-1])  # (B*T, K)
        
        latent_value = latent_seq.reshape(B*T, self.latent_dim) # B*T K tensor
        recon_obs =  self.ddim_impute(latent_value, self.device, labels, cfg, w)# (batch size, # tps, # genes)
        recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae devoder
        # vae_recon_obs = self.vae_model.decoder(latent_value, labels) # (batch size, # tps, # genes) # TODO 
        # recon_obs = vae_recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        vae_recon_obs = None
        # recon_obs = vae_recon_obs
        return recon_obs, vae_recon_obs, first_tp_data, latent_seq, selected_indices_list
    
    def ddim_impute(self,noise_data, device, labels, cfg, w):

        diffusion_step = 1500
        batch_size = 2048 #2048 
        # batch_size = 2048
        # device = torch.device('cuda:2')
        # device = torch.device('cpu')

        # hyperparameters
        # mask
        model = self.diff_decoder
        cell_num = noise_data.shape[0]
        gene_num = self.output_dim
        # mask = np.ones((gene_num,), dtype='float32')
        # gene_ids_test = list(range(gene_num))
        # mask[gene_ids_test] = 0
        
        mask = torch.zeros(gene_num, dtype=torch.float32, device=device)


        seed = 1202
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # model.to(device)

        diffusion_step = diffusion_step

        gt = torch.rand(cell_num, gene_num, device=device)
        # gt = np.random.rand(cell_num, gene_num)
        noise_scheduler = NoiseScheduler(
            num_timesteps=diffusion_step,
            beta_schedule='cosine'
        )
        
        # # extrapolation
        # test_cond1_latent = np.zeros_like(test_cond1_latent) 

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
                                    # is_classifier_guidance=False, # TODO
                                    omega=w)

        return imputation 



    def time_predict_adj_time(self, traj_data, tps_to_predict, n_cells, labels, base_slice): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Prediction starts from base_slice instead of section 0.
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        first_tp_data = traj_data[base_slice]
        tps_to_predict = [i-base_slice for i in tps_to_predict]
        tps_to_predict = torch.FloatTensor(tps_to_predict)
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[base_slice])
        repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # vae_recon_obs = self.vae_model.decode(latent_seq)
        # recon_obs = vae_recon_obs
        return first_latent_sample, latent_seq, None, None
     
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
        # repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
        # repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        # first_latent_sample = self.vae_model.encode(first_tp_data)
        # first_latent_sample = torch.FloatTensor(first_latent)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # vae_recon_obs = self.vae_model.decode(latent_seq)
        # recon_obs = vae_recon_obs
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
            # latent_mean, latent_std = self.latent_encoder(torch.FloatTensor(t_data))
            # latent_sample = self._sampleGaussian(latent_mean, latent_std)
            # recon_obs = self.diffusion_impute(latent_sample, self.device)
            latent_sample = self.vae_model.encode(t_data, t_labels)
            # Convert latent variables (at all timepoints) back to the gene space
            t_labels = torch.FloatTensor(t_labels)
            # recon_obs =  self.ddim_impute(latent_sample, self.device, t_labels, cfg, w)# (batch size, # tps, # genes)
            # vae decoder
            recon_obs =  self.vae_model.decoder(latent_sample, t_labels)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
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
        # for i in range((tps_to_predict.shape[0])):
        #     latent_seq.append(latent_tmp[:,i,:])
        #     drift = self.diffeq_decoder.net.forwardWithTime(i, latent_tmp[:,i,:])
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
                # z = torch.clamp(z, -1, 1)
                output[idx] = z.detach().cpu().numpy()
                indices[idx] = idx

        if return_idx:
            return output, indices
        else:
            return output
from torch.autograd import grad as torch_grad

def compute_trace_of_jacobian(z, f_output):
    """
    Trace of the Jacobian (divergence) of the drift network f.
    """
    # z requires gradients
    z.requires_grad_(True)
    
    # list of diagonal elements
    trace_list = []
    
    # loop over the components f_i of f_output
    for i in range(z.size(1)):
        # partial derivative d(f_i)/d(z)
        # f_output[:, i] is the batch output of f_i
        grad_f_i_wrt_z = torch_grad(
            outputs=f_output[:, i].sum(),
            inputs=z,
            create_graph=True,
            retain_graph=True,
            allow_unused=True
        )[0]
        
        # extract d(f_i)/d(z_i)
        # i-th diagonal element of the Jacobian
        trace_list.append(grad_f_i_wrt_z[:, i])
        
    # sum of the diagonal elements (divergence)
    divergence = torch.stack(trace_list, dim=1).sum(dim=1)
    
    return divergence

class diff_ODESP_VAESP_time_model_baseStart(nn.Module):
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
        super(diff_ODESP_VAESP_time_model_baseStart, self).__init__()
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

    def forward(self, data, tps, batch_size=None, labels = None, cfg=False, w=1, start_idx = 0, cell_idx = [0,1]):
        '''
        '''
        first_tp_data = data[start_idx]
        first_label = labels[start_idx]
        if batch_size is not None:
            cell_idx = np.random.choice(np.arange(first_tp_data.shape[0]), size = batch_size, replace = (first_tp_data.shape[0] < batch_size))
            first_tp_data = first_tp_data[cell_idx, :]
            first_label = first_label[cell_idx]
            # labels = labels[cell_idx]
            self.model_index = cell_idx
            
        
        first_latent_sample = self.vae_model.encode(first_tp_data, first_label)

        latent_seq = self.diffeq_decoder(first_latent_sample, tps) # B T=train K tensor

        B, T, K = latent_seq.shape

        # ------------------------------------
        selected_indices_list = []
        if batch_size is not None:
            # for i in range(len(labels)):
            #     x = labels[i][cell_idx]
            #     print(i, type(x), np.shape(x))
            # selected = np.array([labels[i][cell_idx] for i in range(len(labels))])  # shape: (4, index_num)
            selected = torch.stack([labels[i][cell_idx] for i in range(len(labels))], dim=0) # TODO 1  # shape: (4, index_num)
            # selected = []
        else:
            # selected = np.array([labels[i] for i in range(len(labels))])
            selected = torch.stack([labels[i] for i in range(len(labels))], dim =1 )
            # selected_indices_list = [np.arange(labels[i].shape[0]) for i in range(len(labels))]
        # selected list[ batch * 3  ]
        # labels = np.concatenate(selected, axis=0) # shape: (T * B,  3) concatenation
        # labels = torch.FloatTensor(labels)
        # labels = selected.permute(1, 0, 2).contiguous()
        labels = selected.reshape(B * T, labels.shape[-1])  # (B*T, K)
        # labels = selected.reshape(-1, selected.shape[-1])  # (T*B, 3)
        
        # latent_seq = latent_seq.permute(1, 0, 2) if latent_seq.shape[0] == B else latent_seq
        latent_value = latent_seq.reshape(B*T, self.latent_dim) # B*T K tensor
        recon_obs =  self.ddim_impute(latent_value, self.device, labels, cfg, w)# (batch size, # tps, # genes)
        recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae devoder
        # vae_recon_obs = self.vae_model.decoder(latent_value, labels) # (batch size, # tps, # genes) # TODO 
        # recon_obs = vae_recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        vae_recon_obs = None
        # recon_obs = vae_recon_obs
        # ============================ trace
        f_out = self.diffeq_decoder.net.forwardWithTime(tps[start_idx], first_latent_sample)
        divergence = compute_trace_of_jacobian(first_latent_sample, f_out)
        
        return recon_obs, vae_recon_obs, first_tp_data, latent_seq, selected_indices_list, divergence

    # def forward(self, data, tps, batch_size=None, labels = None, cfg=False, w=1, start_idx = 0):
    #     '''
    #     scNODE generative process.
    #     :param data (list of torch.FloatTensor): A list of cell-by-gene expression matrices at every timepoint.
    #     :param tps (torch.FloatTensor): A list of timepoints to predict.
    #     :param batch_size (int or None): The batch size (default is None).
    #     :return: (torch.FloatTensor) Predicted expression at all given timepoints.
    #              It has the shape of (batch size, # tps, # genes)
    #     '''
    #     first_tp_data = data[start_idx]
    #     first_label = labels[start_idx]
    #     if batch_size is not None:
    #         cell_idx = np.random.choice(np.arange(first_tp_data.shape[0]), size = batch_size, replace = (first_tp_data.shape[0] < batch_size))
    #         first_tp_data = first_tp_data[cell_idx, :]
    #         first_label = first_label[cell_idx]
    #         # labels = labels[cell_idx]
    #         self.model_index = cell_idx
            
        
    #     first_latent_sample = self.vae_model.encode(first_tp_data, first_label)

    #     latent_seq = self.diffeq_decoder(first_latent_sample, tps) # B T=train K tensor

    #     B, T, K = latent_seq.shape

    #     # ------------------------------------
    #     selected_indices_list = []
    #     if batch_size is not None:
    #         selected = np.array([labels[i][cell_idx] for i in range(len(labels))])  # shape: (4, index_num)
    #         # selected = []
    #     else:
    #         selected = np.array([labels[i] for i in range(len(labels))])
    #         # selected_indices_list = [np.arange(labels[i].shape[0]) for i in range(len(labels))]
    #     # selected list[ batch * 3  ]
    #     labels = np.concatenate(selected, axis=0) # shape: (T * B,  3) concatenation
    #     labels = torch.FloatTensor(labels)
        
    #     latent_value = latent_seq.reshape(B*T, self.latent_dim) # B*T K tensor
    #     recon_obs =  self.ddim_impute(latent_value, self.device, labels, cfg, w)# (batch size, # tps, # genes)
    #     recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
    #     # vae devoder
    #     # vae_recon_obs = self.vae_model.decoder(latent_value, labels) # (batch size, # tps, # genes) # TODO 
    #     # recon_obs = vae_recon_obs.reshape(B, T, self.output_dim) # B T K tensor
    #     vae_recon_obs = None
    #     # recon_obs = vae_recon_obs
    #     return recon_obs, vae_recon_obs, first_tp_data, latent_seq, selected_indices_list
    
    def ddim_impute(self,noise_data, device, labels, cfg, w):

        diffusion_step = 1500
        batch_size = 2048 #2048 
        # batch_size = 2048
        # device = torch.device('cuda:2')
        # device = torch.device('cpu')

        # hyperparameters
        # mask
        model = self.diff_decoder
        cell_num = noise_data.shape[0]
        gene_num = self.output_dim
        # mask = np.ones((gene_num,), dtype='float32')
        # gene_ids_test = list(range(gene_num))
        # mask[gene_ids_test] = 0
        
        mask = torch.zeros(gene_num, dtype=torch.float32, device=device)


        seed = 1202
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # model.to(device)

        diffusion_step = diffusion_step

        gt = torch.rand(cell_num, gene_num, device=device)
        # gt = np.random.rand(cell_num, gene_num)
        noise_scheduler = NoiseScheduler(
            num_timesteps=diffusion_step,
            beta_schedule='cosine'
        )
        
        # # extrapolation
        # test_cond1_latent = np.zeros_like(test_cond1_latent) 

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
                                    # is_classifier_guidance=False, # TODO
                                    omega=w)

        return imputation 



    def time_predict_adj_time(self, traj_data, tps_to_predict, n_cells, labels, base_slice): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Prediction starts from base_slice instead of section 0.
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        first_tp_data = traj_data[base_slice]
        tps_to_predict = [i-base_slice for i in tps_to_predict]
        tps_to_predict = torch.FloatTensor(tps_to_predict)
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[base_slice])
        repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # vae_recon_obs = self.vae_model.decode(latent_seq)
        # recon_obs = vae_recon_obs
        return first_latent_sample, latent_seq, None, None
    def time_predict_adj_time_baseStart(self, traj_data, tps_to_predict, n_cells, labels, base_slice, direction = "forward"): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Prediction starts from base_slice instead of section 0.
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        if direction == "forward":
            base_data = traj_data[base_slice]
            # reorder data so that base_slice comes first
            new_traj_data = [base_data] + traj_data[base_slice+1:]
            
            first_tp_data = new_traj_data[0]
            tps_relative = [t - base_slice for t in tps_to_predict]
            zero_idx = tps_relative.index(0)
            # reorder time points so that 0 comes first
            new_tps_relative = [0] + tps_relative[zero_idx+1:]
            tps_to_predict = torch.FloatTensor(new_tps_relative)
        elif direction == "backward":
            base_data = traj_data[base_slice]
            # reorder data so that base_slice comes last (backward direction)
            new_traj_data = traj_data[:base_slice] + [base_data]
            
            # reverse the order so that base_slice comes first
            new_traj_data = list(reversed(new_traj_data))
            
            # relative time (negative before base_slice)
            tps_relative = [base_slice - t for t in tps_to_predict]
            
            # reverse the time order so that 0 (base_slice) comes first
            tps_relative = list(reversed(tps_relative))
            
            # make sure time 0 comes first
            zero_idx = tps_relative.index(0)
            new_tps_relative = [0] + tps_relative[zero_idx+1:] if zero_idx < len(tps_relative)-1 else [0]
            
            tps_to_predict = torch.FloatTensor(new_tps_relative)
        
        
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[0])
        repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])

        return first_latent_sample, latent_seq, None, None
    def time_predict_adj_time_baseSlice(self, traj_data, tps_to_predict, n_cells, labels, base_slice, direction = "forward"): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Prediction starts from base_slice instead of section 0.
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        if direction == "forward":
            base_data = traj_data[base_slice]
            # reorder data so that base_slice comes first
            new_traj_data = [base_data] + traj_data[base_slice+1:]
            first_tp_data = new_traj_data[0]
            # tps_relative = [t - base_slice for t in tps_to_predict]
            # zero_idx = tps_relative.index(0)
            tps_relative = [t - 0 for t in tps_to_predict]
            zero_idx = tps_relative.index(base_slice)
            # reorder time points so that 0 comes first
            # new_tps_relative = [0] + tps_relative[zero_idx+1:]
            new_tps_relative = [base_slice] + tps_relative[zero_idx+1:]
            tps_to_predict = torch.FloatTensor(new_tps_relative)
        elif direction == "backward":
            base_data = traj_data[base_slice]
            # reorder data so that base_slice comes last (backward direction)
            new_traj_data = traj_data[:base_slice] + [base_data]
            # reverse the order so that base_slice comes first
            new_traj_data = list(reversed(new_traj_data))
            first_tp_data = new_traj_data[0]
            # relative time (negative before base_slice)
            # tps_relative = [t-base_slice for t in tps_to_predict]
            # reverse the time order so that 0 (base_slice) comes first
            # tps_relative = list(reversed(tps_relative))
            tps_relative = list(reversed(tps_to_predict))
            # make sure time 0 comes first
            # zero_idx = tps_relative.index(0)
            zero_idx = tps_relative.index(base_slice)
            # new_tps_relative = [0] + tps_relative[zero_idx+1:] if zero_idx < len(tps_relative)-1 else [0]
            new_tps_relative = [base_slice] + tps_relative[zero_idx+1:] 
            
            tps_to_predict = torch.FloatTensor(new_tps_relative)
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[base_slice])
        repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        return first_latent_sample, latent_seq, None, None 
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
        # repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
        # repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        # first_latent_sample = self.vae_model.encode(first_tp_data)
        # first_latent_sample = torch.FloatTensor(first_latent)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # vae_recon_obs = self.vae_model.decode(latent_seq)
        # recon_obs = vae_recon_obs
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
            # latent_mean, latent_std = self.latent_encoder(torch.FloatTensor(t_data))
            # latent_sample = self._sampleGaussian(latent_mean, latent_std)
            # recon_obs = self.diffusion_impute(latent_sample, self.device)
            latent_sample = self.vae_model.encode(t_data, t_labels)
            # Convert latent variables (at all timepoints) back to the gene space
            t_labels = torch.FloatTensor(t_labels)
            # recon_obs =  self.ddim_impute(latent_sample, self.device, t_labels, cfg, w)# (batch size, # tps, # genes)
            # vae decoder
            recon_obs =  self.vae_model.decoder(latent_sample, t_labels)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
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
                # z = torch.clamp(z, -1, 1)
                output[idx] = z.detach().cpu().numpy()
                indices[idx] = idx

        if return_idx:
            return output, indices
        else:
            return output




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
        super(diff_ODESP_VAESP_time_model_randomStart_multiDevice, self).__init__()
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
            cell_idx = torch.randint(0, first_tp_data.shape[0], (batch_size,), device=first_tp_data.device) \
                if first_tp_data.shape[0] >= batch_size else torch.arange(first_tp_data.shape[0], device=first_tp_data.device)
            first_tp_data = first_tp_data[cell_idx, :]
            first_label = first_label[cell_idx]
            self.model_index = cell_idx
            
        
        first_latent_sample = self.vae_model.encode(first_tp_data, first_label)

        latent_seq = self.diffeq_decoder(first_latent_sample, tps) # B T=train K tensor

        B, T, K = latent_seq.shape

        # ------------------------------------
        selected_indices_list = []
        if batch_size is not None:
            # labels is a list of tensors
            selected = torch.stack([labels[i][cell_idx] for i in range(len(labels))], dim=0)  # shape: (len(labels), batch_size)
        else:
            selected = torch.stack([labels[i] for i in range(len(labels))], dim=0)  # shape: (len(labels), n_cells_i)

            
        # stack into one tensor
        # selected: tensor of shape [T, B, 3]
        T, B, C = selected.shape  # C=3
        labels = selected.reshape(T*B, C).float().to(first_tp_data.device)  # [T*B, 3]
        
        latent_value = latent_seq.reshape(B*T, self.latent_dim) # B*T K tensor
        recon_obs =  self.ddim_impute(latent_value, self.device, labels, cfg, w)# (batch size, # tps, # genes)
        recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae devoder
        # vae_recon_obs = self.vae_model.decoder(latent_value, labels) # (batch size, # tps, # genes) # TODO 
        # recon_obs = vae_recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        vae_recon_obs = None
        # recon_obs = vae_recon_obs
        return recon_obs, vae_recon_obs, first_tp_data, latent_seq, selected_indices_list
    
    def ddim_impute(self,noise_data, device, labels, cfg, w):

        diffusion_step = 1500
        batch_size = 2048 #2048 
        # batch_size = 2048
        # device = torch.device('cuda:2')
        # device = torch.device('cpu')

        # hyperparameters
        # mask
        model = self.diff_decoder
        cell_num = noise_data.shape[0]
        gene_num = self.output_dim
        # mask = np.ones((gene_num,), dtype='float32')
        # gene_ids_test = list(range(gene_num))
        # mask[gene_ids_test] = 0
        
        mask = torch.zeros(gene_num, dtype=torch.float32, device=device)


        seed = 1202
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # model.to(device)

        diffusion_step = diffusion_step

        gt = torch.rand(cell_num, gene_num, device=device)
        # gt = np.random.rand(cell_num, gene_num)
        noise_scheduler = NoiseScheduler(
            num_timesteps=diffusion_step,
            beta_schedule='cosine'
        )
        
        # # extrapolation
        # test_cond1_latent = np.zeros_like(test_cond1_latent) 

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
                                    # is_classifier_guidance=False, # TODO
                                    omega=w)

        return imputation 



    def time_predict_adj_time(self, traj_data, tps_to_predict, n_cells, labels, base_slice): # NOTE: use first_tp_data instead of first_tp_dist
        '''
        Prediction starts from base_slice instead of section 0.
        Predicts at given timepoints.
        :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
        :param tps_to_predict (torch.FloatTensor): A list of timepoints to predict.
        :param n_cells (int): The number of cells to predict.
        :return: (torch.FloatTensor) Predicted expression at all given timepoints.
                 It has the shape of (# cells, # tps, # genes)
        '''
        first_tp_data = traj_data[base_slice]
        tps_to_predict = [i-base_slice for i in tps_to_predict]
        tps_to_predict = torch.FloatTensor(tps_to_predict)
        first_latent_mean, first_latent_std = self.vae_model.encoder(first_tp_data, labels[base_slice])
        repeat_times = (n_cells // first_latent_mean.shape[0]) + 1
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # vae_recon_obs = self.vae_model.decode(latent_seq)
        # recon_obs = vae_recon_obs
        return first_latent_sample, latent_seq, None, None
     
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
        # repeat_mean = torch.repeat_interleave(first_latent_mean, repeat_times, dim=0)[:n_cells, :]
        # repeat_std = torch.repeat_interleave(first_latent_std, repeat_times, dim=0)[:n_cells, :]
        repeat_mean = first_latent_mean.repeat((repeat_times, 1))[:n_cells, :]
        repeat_std = first_latent_std.repeat((repeat_times, 1))[:n_cells, :]
        first_latent_sample = self._sampleGaussian(repeat_mean, repeat_std)
        # first_latent_sample = self.vae_model.encode(first_tp_data)
        # first_latent_sample = torch.FloatTensor(first_latent)
        latent_tmp = self.diffeq_decoder(first_latent_sample, tps_to_predict)
        latent_seq = []
        for i in range((tps_to_predict.shape[0])):
            latent_seq.append(latent_tmp[:,i,:])
        # B, T, K = latent_seq.shape
        # latent_value = latent_seq.reshape(B*T, self.latent_dim)
        # recon_obs =  self.ddim_impute(latent_value, self.device)# (batch size, # tps, # genes)
        # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
        # vae decoder
        # vae_recon_obs = self.vae_model.decode(latent_seq)
        # recon_obs = vae_recon_obs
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
            # latent_mean, latent_std = self.latent_encoder(torch.FloatTensor(t_data))
            # latent_sample = self._sampleGaussian(latent_mean, latent_std)
            # recon_obs = self.diffusion_impute(latent_sample, self.device)
            latent_sample = self.vae_model.encode(t_data, t_labels)
            # Convert latent variables (at all timepoints) back to the gene space
            t_labels = torch.FloatTensor(t_labels)
            # recon_obs =  self.ddim_impute(latent_sample, self.device, t_labels, cfg, w)# (batch size, # tps, # genes)
            # vae decoder
            recon_obs =  self.vae_model.decoder(latent_sample, t_labels)# (batch size, # tps, # genes)
            # recon_obs = recon_obs.reshape(B, T, self.output_dim) # B T K tensor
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
                # z = torch.clamp(z, -1, 1)
                output[idx] = z.detach().cpu().numpy()
                indices[idx] = idx

        if return_idx:
            return output, indices
        else:
            return output