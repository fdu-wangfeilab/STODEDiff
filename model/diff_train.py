import itertools
import torch
import numpy as np
import os
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
from ray.air import session
import geomloss

from model.diff_scheduler import NoiseScheduler

from process.data import  get_data_loader_oneV5SP, load_data_spCond
from model.diff_model import *
from model.diff_sample import *

def train_vae_scNode_SPCond(
    train_loader, latent_ode_model, device, path = None,
    pretrain_iters=200, pretrain_lr=1e-3, kl_coeff=0.0, path2 = "/stodediff/ckpt/vae"
    
):
    if path == None:
        latent_encoder = latent_ode_model.encoder
        obs_decoder = latent_ode_model.decoder
        if pretrain_iters > 0:
            dim_reduction_params = itertools.chain(*[latent_encoder.parameters(), obs_decoder.parameters()])
            dim_reduction_optimizer = torch.optim.Adam(params=dim_reduction_params, lr=pretrain_lr, betas=(0.95, 0.99))
            dim_reduction_pbar = tqdm(range(pretrain_iters), desc="[ Pre-Training ]")
            latent_encoder.train()
            obs_decoder.train()
            dim_reduction_loss_list = []
            for t in dim_reduction_pbar:
                train_loss = 0
                for idx, (data, coord) in enumerate(train_loader):
                    # data = augment_batch(data)
                    data = data.float()
                    dim_reduction_optimizer.zero_grad()
                    latent_mu, latent_std = latent_encoder(data, coord)
                    latent_sample = sampleGaussian(latent_mu, latent_std)
                    # recon_obs = obs_decoder(latent_sample)
                    recon_obs = obs_decoder(latent_sample, coord)
                    # MSE reconstruction loss
                    dim_reduction_loss = MSELoss(data, recon_obs) # mean
                    # KL div between latent dist and N(0, 1)
                    kl_div = (latent_std**2 + latent_mu**2 - 2*torch.log(latent_std + 1e-5)).mean()
                    kl_div = kl_div * kl_coeff
                    vae_loss = dim_reduction_loss + kl_div
                    # Backward
                    dim_reduction_pbar.set_postfix({"Loss": "{:.3f}".format(vae_loss)})
                    dim_reduction_loss_list.append(vae_loss.item())
                    vae_loss.backward()
                    dim_reduction_optimizer.step()
            latent_encoder.eval()
            obs_decoder.eval()
        torch.save(latent_ode_model, path2)
        # latent_encoder.eval()

# vae loss
def MSELoss(true_obs, est_obs):
    '''
    Mean squared error (MSE).
    :param true_obs (torch.FloatTensor): True expression data.
    :param est_obs (torch.FloatTensor): Predicted expression data.
    :return: (float) MSE value.
    '''
    loss_func = nn.MSELoss(reduction="mean")
    return loss_func(est_obs, true_obs)

def SinkhornLoss(true_obs, est_obs, blur=0.05, scaling=0.5, batch_size=None):
    '''
    Wasserstein distance computed by Sinkhorn algorithm.
    :param true_obs (torch.FloatTensor): True expression data.
    :param est_obs (torch.FloatTensor): Predicted expression data.
    :param blur (float): Sinkhorn algorithm hyperparameter. Default as 0.05.
    :param scaling (float): Sinkhorn algorithm hyperparameter. Default as 0.5.
    :param batch_size (None or int): Either None indicates using all true cell in computation, or an integer indicates
                                     using only a batch of true cells to save computational costs.
    :return: (float) Wasserstein distance average over all timepoints.
    '''
    n_tps = len(true_obs)
    loss = 0.0
    ot_solver = geomloss.SamplesLoss("sinkhorn", p=2, blur=blur, scaling=scaling, debias=True, backend="tensorized")
    for t in range(n_tps):
        t_est = est_obs[:, t, :] # TODO 
        # t_est = est_obs[t]
        t_true = true_obs[t]
        if batch_size is not None:
            cell_idx = np.random.choice(np.arange(t_true.shape[0]), size = batch_size, replace = (t_true.shape[0] < batch_size))
            t_true = t_true[cell_idx, :]
        t_loss = ot_solver(t_true, t_est)
        loss += t_loss
    loss = loss / n_tps
    return loss

def sampleGaussian(mean, std):
    '''
    Sampling with the re-parametric trick.
    '''
    d = dist.normal.Normal(torch.Tensor([0.]), torch.Tensor([1.]))
    r = d.sample(mean.size()).squeeze(-1)
    x = r * std.float() + mean.float()
    return x

def add_noise(x, noise_std=0.05):
    return x + noise_std * torch.randn_like(x)

def random_dropout(x, drop_rate=0.1):
    mask = (torch.rand_like(x) > drop_rate).float()
    return x * mask

def mixup(x1, x2, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    return lam * x1 + (1 - lam) * x2

def augment_batch(batch):
    if torch.rand(1).item() < 0.5:
        batch = add_noise(batch)
    if torch.rand(1).item() < 0.3:
        batch = random_dropout(batch)
    if torch.rand(1).item() < 0.3:
        idx = torch.randperm(batch.size(0))
        batch = mixup(batch, batch[idx])
    return batch


def normal_train_stDiff_oneV5SP(model,
                 vae, 
                 dataloader,
                 lr: float = 1e-4,
                 num_epoch: int = 1400,
                 pred_type: str = 'noise',
                 diffusion_step: int = 1000,
                 device=torch.device('cuda:0'),
                 is_tqdm: bool = True,
                 is_tune: bool = False,
                 mask = None,
                 p1 = 0.5, 
                 p2 = 0.5):
    """

    Args:
        lr (float): learning rate 
        pred_type (str, optional): noise or x_0. Defaults to 'noise'.
        diffusion_step (int, optional): timestep. Defaults to 1000.
        device (_type_, optional): Defaults to torch.device('cuda:0').
        is_tqdm (bool, optional): tqdm. Defaults to True.
        is_tune (bool, optional):  ray tune. Defaults to False.

    Raises:
        NotImplementedError: _description_
    """

    noise_scheduler = NoiseScheduler(
        num_timesteps=diffusion_step,
        beta_schedule='cosine'
    )

    criterion = nn.MSELoss()
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)

    if is_tqdm:
        t_epoch = tqdm(range(num_epoch), ncols=100)
    else:
        t_epoch = range(num_epoch)

    model.train()

    for epoch in t_epoch:
        epoch_loss = 0.
        for i, (x, cond,cond2) in enumerate(dataloader): 
            x = x.float()
            x = augment_batch(x)
            # cond = vae.encode(x)
            x= x.float().to(device)
            # x_spatial1= x_spatial1.float().to(device)
            # x_spatial2 = x_spatial2.float().to(device)
            
            cond = cond.float().to(device)
            # cond2 = cond2.long().to(device)
            cond2 = cond2.float().to(device)
            
            # x = torch.squeeze(x)
            # x_cond2 = torch.squeeze(x_cond2)

            noise = torch.randn(x.shape).to(device)
            timesteps = torch.randint(1, diffusion_step, (x.shape[0],)).long()

            x_t = noise_scheduler.add_noise(x,
                                            noise,
                                            timesteps=timesteps)

            mask = torch.tensor(mask).to(device)
            x_noisy = x_t * (1 - mask) + x * mask

            noise_pred = model(x_noisy, t=timesteps.to(device), y = cond, y2 = cond2,condi_flag = None, p1=p1) 
            # loss = criterion(noise_pred, noise)

            loss = criterion(noise*(1-mask), noise_pred*(1-mask))
            # neighborhood loss (not used)
            # spatial_loss = spatial_consistency_loss(xy=cond2, pred=noise_pred, scale=0.05)
            # loss += spatial_loss * 0.5  # weight
            # triplet_loss = compute_triplet_loss(noise_pred, cond2, 0.5, 512)
            # loss = loss + 0.5 * triplet_loss
            
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # type: ignore
            optimizer.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()

        epoch_loss = epoch_loss / (i + 1)  # type: ignore
        if is_tqdm:
            t_epoch.set_postfix_str(f'{pred_type} loss:{epoch_loss:.5f}')  # type: ignore
        if is_tune:
            session.report({'loss': epoch_loss})


# vae_train
def train_vae_SPCond(
    train_loader, latent_ode_model, device,
    pretrain_iters=200, pretrain_lr=1e-3, kl_coeff=0.0, path2="/stodediff/ckpt/vae"
    
):

    latent_encoder = latent_ode_model.encoder
    obs_decoder = latent_ode_model.decoder
    if pretrain_iters > 0:
        dim_reduction_params = itertools.chain(*[latent_encoder.parameters(), obs_decoder.parameters()])
        dim_reduction_optimizer = torch.optim.Adam(params=dim_reduction_params, lr=pretrain_lr, betas=(0.95, 0.99))
        dim_reduction_pbar = tqdm(range(pretrain_iters), desc="[ Pre-Training ]")
        latent_encoder.train()
        obs_decoder.train()
        dim_reduction_loss_list = []
        for t in dim_reduction_pbar:
            train_loss = 0
            for idx, (data, coord) in enumerate(train_loader):
                # data = augment_batch(data)
                data = data.float()
                dim_reduction_optimizer.zero_grad()
                latent_mu, latent_std = latent_encoder(data, coord)
                latent_sample = sampleGaussian(latent_mu, latent_std)
                # recon_obs = obs_decoder(latent_sample)
                recon_obs = obs_decoder(latent_sample, coord)
                # MSE reconstruction loss
                dim_reduction_loss = MSELoss(data, recon_obs) # mean
                # KL div between latent dist and N(0, 1)
                kl_div = (latent_std**2 + latent_mu**2 - 2*torch.log(latent_std + 1e-5)).mean()
                kl_div = kl_div * kl_coeff
                vae_loss = dim_reduction_loss + kl_div
                # Backward
                dim_reduction_pbar.set_postfix({"Loss": "{:.3f}".format(vae_loss)})
                dim_reduction_loss_list.append(vae_loss.item())
                vae_loss.backward()
                dim_reduction_optimizer.step()
        latent_encoder.eval()
        obs_decoder.eval()
    torch.save(latent_ode_model, path2)


def diffusion_train(vae, train_cond_latent, device, diffusion_path, dataset, train_x_adata, test_x_adata,vae_bs, threeD, latent_dim):
    lr = 0.00016046744893538737 
    num_epoch = 600
    diffusion_step = 1500
    batch_size = 2048

    # data loading
    _, train_trainx_loader, test_trainx_loader, trainx_coord = load_data_spCond(train_x_adata, batch_size=vae_bs, threeD=threeD)
    train_x_latent = vae.encodeBatch(test_trainx_loader, device=device, eval=True)
    _, train_testx_loader, test_testx_loader, testx_coord = load_data_spCond(test_x_adata, batch_size=vae_bs, threeD=threeD)

    test_x_latent = vae.encodeBatch(test_testx_loader, device=device, eval=True)
    # ***************************************************
    
    idx = 1
    doc = diffusion_path
    save_path = 'ckpt/diff/' + doc + '/'
    if not os.path.exists(save_path):
        os.mkdir(save_path)
    save_path_prefix = save_path + 'stDiff%d.pt' % (idx)
    
    
    # mask
    cell_num = train_x_adata.X.shape[0]
    gene_num = train_x_adata.X.shape[1]
    mask = np.ones((gene_num,), dtype='float32')
    gene_ids_test = list(range(gene_num))
    mask[gene_ids_test] = 0


    
    train_dataloader = get_data_loader_oneV5SP(
        data_ary= train_x_adata.X,
        cond1 = train_x_latent,
        cond2 = train_cond_latent,
        batch_size=batch_size,
        is_shuffle=True
    )

    seed = 1202
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = Cell_Unet_SP(
        input_dim = gene_num,
        hidden_num= [512,512,256,128],
        dropout=0.1,
        latent_dim = latent_dim,
        device = device
    )
    model.to(device)

    diffusion_step = diffusion_step

    model.train()

    if not os.path.isfile(save_path_prefix):

        normal_train_stDiff_oneV5SP(model,
                                vae=vae,
                                dataloader=train_dataloader,
                                lr=lr,
                                num_epoch=num_epoch,
                                diffusion_step=diffusion_step,
                                device=device,
                                pred_type='noise',
                                mask=mask,
                                p1 = 0.3
                                )

        torch.save(model.state_dict(), save_path_prefix)
    else:
        model.load_state_dict(torch.load(save_path_prefix))

    return test_x_latent , model

def diffusion_impute(diffusion_model, vae, noise_data, labels1, gene_num = 256, device = "cuda:0"):

    diffusion_step = 1500 
    batch_size = 2048 

    cell_num = noise_data.shape[0]#test_x_adata1.X.shape[0]
    mask = np.ones((gene_num,), dtype='float32')
    gene_ids_test = list(range(gene_num))
    mask[gene_ids_test] = 0

    seed = 1202
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = diffusion_model
    model.to(device)

    diffusion_step = diffusion_step

    gt = np.zeros((cell_num, gene_num), dtype='float32')
    noise_scheduler = NoiseScheduler(
        num_timesteps=diffusion_step,
        beta_schedule='cosine'
    )

    test_dataloader = get_data_loader_oneV5SP(
        data_ary=gt,
        cond1 = noise_data,
        cond2 = labels1,
        batch_size=batch_size,  # 33 1024    994 512
        is_shuffle=False)

    # sample
    model.eval()
    imputation = ddim_sample_stDiff_V5SP(model,
                                    eta=0.5,
                                device=device,
                                dataloader=test_dataloader,
                                noise_scheduler=noise_scheduler,
                                mask=mask,
                                gt=gt,
                                sample_steps = 10,
                                num_step=diffusion_step,#(diffusion_step) // 2, # diffusion_step,
                                sample_shape=(cell_num, gene_num),
                                is_condi=True,
                                sample_intermediate=diffusion_step,#(diffusion_step) // 2,#diffusion_step,
                                model_pred_type='noise',
                                is_classifier_guidance=True,
                                # is_classifier_guidance=False,
                                omega=2)
        
    return imputation 

# decode gene expression from latent representations
def reconstruct_from_latent_ae_spCond(vae, latent_representations, vae_coord, device, label_value = 1):
    # vae.eval()  # evaluation mode
    latent_representations = torch.as_tensor(latent_representations, dtype=torch.float32, device = device)
    vae_coord = torch.as_tensor(vae_coord, dtype=torch.float32, device = device)

    with torch.no_grad():  # no gradient computation
        reconstructed_data = vae.decoder(latent_representations, vae_coord)
    return reconstructed_data.cpu().numpy()


# decode gene expression from latent representations
def reconstruct_from_latent_ae(vae, latent_representations, device, label_value = 1):
    # vae.eval()  # evaluation mode
    latent_representations = torch.as_tensor(latent_representations, dtype=torch.float32, device = device)

    # label = torch.ones(latent_representations.shape[0])
    label = torch.full((latent_representations.shape[0],), label_value)

    with torch.no_grad():  # no gradient computation
        reconstructed_data = vae.decoder(latent_representations)
    return reconstructed_data.cpu().numpy()
