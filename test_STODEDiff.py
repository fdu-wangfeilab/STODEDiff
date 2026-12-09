import numpy as np
import pandas as pd
import os
import anndata as ad
import scanpy as sc
import torch
import sys
from torch.utils.data import DataLoader, TensorDataset

torch.set_default_tensor_type('torch.FloatTensor')

from process.data import *
from process.result_analysis import *
from model.layer import *
from model.diff_model import *
from model.diff_train import *
from model.ode_model import *

# ******** preprocess ********
dataset = 3
split_type = 'one_interpolation'
# split_type = 'one_forecasting'

adata ,x_dim, num_slices= load_time_data(dataset)
remove_slice = load_remove_slice(dataset, split_type)

combined_adata = adata.copy()
combined_adata.obs['slice'] = combined_adata.obs['slice'].astype('category')

slices_to_remove = remove_slice

train_vae_adata1 = combined_adata[~combined_adata.obs['slice'].isin(slices_to_remove)].copy()
train_x_adata1 = combined_adata[~combined_adata.obs['slice'].isin(slices_to_remove)].copy()
test_x_adata1_origin = combined_adata[combined_adata.obs['slice'].isin(remove_slice)].copy()

data_spatial_array = test_x_adata1_origin.copy().X
gene_names = test_x_adata1_origin.var_names

# ************** 训练vae ***********************
threeD = True
vae_bs = 128 
train_vae_adata, train_vae_loader, test_vae_loader, vae_coord_train = load_data_spCond(train_vae_adata1,  batch_size=vae_bs, threeD=threeD) 
_, _, test_x_loader, vae_coord = load_data_spCond(test_x_adata1_origin, batch_size=vae_bs, threeD=threeD)

seed = 124
np.random.seed(seed) # seed
torch.manual_seed(seed)

device = 'cuda'
torch.cuda.set_device('cuda:0')
print(device)

x_dim = train_vae_adata.shape[1]

# ********************** vae *******************************
n_genes = x_dim
latent_enc_act = "relu"
latent_dim = 256 
enc_latent_list = None
dec_latent_list = None
pretrain_iters = 100
pretrain_lr = 1e-3 
latent_coeff = 1.0 


latent_encoder = LinearVAENetSPCond(
    input_dim=n_genes, latent_size_list=enc_latent_list, output_dim=latent_dim, act_name=latent_enc_act, threeD=threeD
)  # VAE encoder

obs_decoder = LinearNetSP(
    input_dim=latent_dim, latent_size_list=dec_latent_list, output_dim=n_genes, act_name="relu",
    threeD = threeD 
)  # VAE decoder

vae = VAE_SPCond(
    input_dim=n_genes,
    latent_dim=latent_dim,
    output_dim=n_genes,
    latent_encoder=latent_encoder,
    obs_decoder=obs_decoder
)
vae_ckpt_path = "ckpt/vae/"
# vae_ckpt = "test1_inter3_250-256.pth"
# vae_ckpt = "test1_infer7_250-256.pth"
# vae_ckpt = "test2_inter6_2000-256.pth"
# vae_ckpt = "test2_infer11_2000-256.pth"
vae_ckpt = "test3_inter2_250-256.pth"
# vae_ckpt = "test3_infer3_250-256.pth"
# vae_ckpt = "test4_inter6_2000-256.pth"
# vae_ckpt = "test4_infer12_2000-256.pth"

vae_path = vae_ckpt_path + vae_ckpt
train_vae_SPCond(train_vae_loader, vae, device,  pretrain_iters, pretrain_lr, kl_coeff=0.0, path2=vae_path)
vae = torch.load(vae_path)
print("VAE1 Training finished!")

# ******************* 第二层vae **********************
train_all_adata, train_all_loader, test_all_loader, vae_all_coord_train = load_data_spCond(combined_adata, batch_size=vae_bs, threeD=threeD)

latent_data = vae.encodeBatch(test_all_loader, device=device, eval=True) # 评估模式计算latent256
latent_adata = ad.AnnData(latent_data)
latent_adata.obs = combined_adata.obs
latent_adata.obsm = combined_adata.obsm

x_dim = 256
combined_adata = latent_adata.copy()
combined_adata.obs['slice'] = combined_adata.obs['slice'].astype('category')

train_vae_adata1 = combined_adata[~combined_adata.obs['slice'].isin(slices_to_remove)].copy()
train_x_adata1 = combined_adata[~combined_adata.obs['slice'].isin(slices_to_remove)].copy()
test_x_adata1 = combined_adata[combined_adata.obs['slice'].isin(remove_slice)].copy()


train_vae_adata, train_vae_loader, test_vae_loader, vae_coord_train = load_data_spCond(train_vae_adata1, batch_size=vae_bs, threeD=threeD) #128
_, _, test_x_loader, vae_coord = load_data_spCond(test_x_adata1, batch_size=vae_bs, threeD=threeD) #128

seed = 124
np.random.seed(seed)
torch.manual_seed(seed)

x_dim = train_vae_adata.shape[1]

# ********************** vae *******************************
n_genes = x_dim
latent_enc_act = "relu"
latent_dim = 128 

latent_encoder = LinearVAENetSPCond(
    input_dim=n_genes, latent_size_list=enc_latent_list, output_dim=latent_dim, act_name=latent_enc_act, threeD=threeD
) 
obs_decoder = LinearNetSP(
    input_dim=latent_dim, latent_size_list=dec_latent_list, output_dim=n_genes, act_name="relu",#"relu"
    threeD = threeD 
)
vae2 = VAE_SPCond(
    input_dim=n_genes,
    latent_dim=latent_dim,
    output_dim=n_genes,
    latent_encoder=latent_encoder,
    obs_decoder=obs_decoder
)
# vae2_ckpt = "test1_inter3_250-256-128.pth"
# vae2_ckpt = "test1_infer7_250-256-128.pth"
# vae2_ckpt = "test2_inter6_2000-256-128.pth"
# vae2_ckpt = "test2_infer11_2000-256-128.pth"
vae2_ckpt = "test3_inter2_250-256-128.pth"
# vae2_ckpt = "test3_infer3_250-256-128.pth"
# vae2_ckpt = "test4_inter6_2000-256-128.pth"
# vae2_ckpt = "test4_infer12_2000-256-128.pth"
vae2_path = vae_ckpt_path + vae2_ckpt
train_vae_SPCond(train_vae_loader, vae2, device, pretrain_iters, pretrain_lr, kl_coeff=0.0, path2=vae2_path)
vae2 = torch.load(vae2_path)
print("VAE2 Training finished!")
# *************************************************


# ******************* ode *************************
print("=" * 70)
data_name= "dataset" + str(dataset)
print("[ {} ]".format(data_name).center(60))
print("Split type: {}".format(split_type))

ann_data = combined_adata.copy()
cell_slices = combined_adata.obs['slice']
n_slices = len(np.unique(cell_slices))
n_genes = 256

train_slices, test_slices = sliceSplitInd(data_name, split_type)
data = ann_data.X

traj_data = [torch.FloatTensor(data[np.where(cell_slices == t)[0], :]) for t in range(0, n_slices)]

all_slices = list(range(n_slices))
train_data, test_data = splitBySpec(traj_data, train_slices, test_slices)
slices = torch.FloatTensor(all_slices)
train_slices = torch.FloatTensor(train_slices)
test_slices = torch.FloatTensor(test_slices)
n_cells = [each.shape[0] for each in traj_data]

print("# slices={}, # genes={}".format(n_slices, n_genes))
print("# cells={}".format(n_cells))
print("Train slices={}".format(train_slices))
print("Test slices={}".format(test_slices))

# ======================================================
# Model training

pretrain_iters, pretrain_lr, latent_coeff, epochs, iters, \
    batch_size, lr, act_name, n_sim_cells, latent_dim, drift_latent_size, enc_latent_list, dec_latent_list = get_diffOde_arguments(data_name, split_type)


# ODE-stage settings: batch size and optimization iterations per epoch.

# Dataset 1: single-section interpolation / extrapolation
# batch_size = 1024
# iters = 500

# Dataset 2: single-section interpolation / extrapolation
# batch_size = 512
# iters = 500

# Dataset 3: single-section interpolation
batch_size = 1024
iters = 100

# Dataset 3: single-section extrapolation
# batch_size = 512
# iters = 100

# Dataset 4: single-section interpolation
# batch_size = 256
# iters = 100

# Dataset 4: single-section extrapolation
# batch_size = 128
# iters = 100


# Diffusion pre-training
train_x_adata1 = ann_data[~ann_data.obs['slice'].isin(slices_to_remove)].copy()

train_cond_latent, spatials_list = get_3dSpatials(ann_data, remove_slice)
coords1 = [
    s for t, s in zip(all_slices, spatials_list) if t not in remove_slice
]
coords1 = torch.FloatTensor(coords1) # shape: (n_cells, 3)
spatials_list_tensor = torch.FloatTensor(spatials_list)

# Data ="test1_inter3_2000-256-128_diffusion" # 
# Data ="test1_infer7_2000-256-128_diffusion" # 
# Data ="test2_inter6_2000-256-128_diffusion" # 
# Data ="test2_infer11_2000-256-128_diffusion" # 
Data ="test3_inter2_2000-256-128_diffusion" # 
# Data ="test3_infer3_2000-256-128_diffusion" # 
# Data ="test4_inter6_2000-256-128_diffusion" # 
# Data ="test4_infer12_2000-256-128_diffusion_new" # 

train_ode_data, diffusion_model = diffusion_train(vae2, train_cond_latent, device, Data, dataset, train_x_adata1, test_x_adata1, vae_bs, threeD, latent_dim)
print("Diffusion PreTraining finished!")

latent_ode_model = constructdiff_OdeSP_VAESP_time_Model_randomStart(
    n_genes, latent_dim=latent_dim,
    enc_latent_list=enc_latent_list, dec_latent_list=dec_latent_list, drift_latent_size=drift_latent_size,
    latent_enc_act="none", latent_dec_act=act_name, drift_act=act_name,
    ode_method="euler", diffusion_model = diffusion_model, vae_model = vae2, device = device
)
# doc = "test1_inter3_2000-256-128_ode"  
# doc = "test1_infer7_2000-256-128_ode"  
# doc = "test1_infer7_2000-256-128_ode_vaeRecon(bs2048_iter500)"  

# doc ="test2_inter6_2000-256-128_ode_randomStart_diffRecon(bs512_iter500)" # 
# doc ="test2_infer11_2000-256-128_ode_randomStart_diffRecon(bs512_iter500)" # 

doc = "test3_inter2_2000-256-128_ode_randomStart_diffRecon" 
# doc = "test3_infer3_2000-256-128_ode_randomStart_diffRecon" 

# doc ="test4_inter6_2000-256-128_ode_randomStart_diffRecon(bs256_iter100)_new" # ing
# doc ="test4_infer12_2000-256-128_ode_randomStart_diffRecon(bs256_iter100)_new" # best 

save_path = 'ckpt/ode/' + doc + '/'
if not os.path.exists(save_path):
    os.mkdir(save_path)
save_path_prefix = save_path + 'ode1.pt'
if not os.path.isfile(save_path_prefix):
    latent_ode_model, loss_list, recon_obs, first_latent_dist, latent_seq = diffOdeSP_VAESP_time_Train_randomStart(
        train_data, train_slices, latent_ode_model, latent_coeff=latent_coeff, epochs=epochs, iters=iters,
        batch_size=batch_size, lr=lr, pretrain_iters=pretrain_iters, pretrain_lr=pretrain_lr, kl_coeff=0.0, 
        labels = coords1, cfg=True, w= 2
        # labels = coords1, cfg=False, w= 2
    )

    torch.save(latent_ode_model.state_dict(), save_path_prefix) 
else:
    latent_ode_model.load_state_dict(torch.load(save_path_prefix))    
    

latent, all_recon_obs = diffOdeSP_VAESP_time_Predict(latent_ode_model, traj_data, slices, n_cells=n_sim_cells, labels=spatials_list_tensor)  # using 

## test
# latent1, all_recon_obs1 = diffOdeSP_VAESP_time_baseSlice_Predict(latent_ode_model, traj_data, slices, n_cells=n_sim_cells, labels=spatials_list_tensor, base_slice = remove_slice[0]-2) 
# latent2, all_recon_obs2 = diffOdeSP_VAESP_time_baseSlice_Predict(latent_ode_model, traj_data, slices, n_cells=n_sim_cells, labels=spatials_list_tensor, base_slice = remove_slice[0]+1) 

# latent = [(latent1[i] + latent2[i]) / 2 for i in range(len(latent1))]
# latent = latent1
# all_recon_obs = (all_recon_obs1 + all_recon_obs2) / 2


coords1 = spatials_list[remove_slice[0]]
# latent_input = [vae2.encode(traj_data[t], spatials_list_tensor[t]).detach().numpy() for t in range(0, n_slices)]
# # latent_input = np.concatenate(latent_input)
# # res = diffusion_impute(latent_ode_model.diff_decoder, vae1, latent_input[0], coords1) # TODO best
# # res = diffusion_impute(latent_ode_model.diff_decoder, vae2, latent_input[remove_slice[0]], coords1) # TODO best
# latent_res = diffusion_impute(diffusion_model, vae2, latent_input[remove_slice[0]], coords1) # TODO best
# # all_recon_obs = [res[np.where(cell_slices == t)[0], :] for t in range(0, n_slices)]

latent_res = diffusion_impute(latent_ode_model.diff_decoder, latent_ode_model.vae_model, latent[remove_slice[0]].cpu().detach().numpy(), labels1=coords1, gene_num = n_genes, device=device) # TODO best


device = 'cpu'
# train_x_latent = latent[remove_slice[0]].cpu().detach().numpy()
# latent_res = reconstruct_from_latent_ae_spCond(vae2, train_x_latent,coords1, device=device)
res = reconstruct_from_latent_ae_spCond(vae, latent_res, coords1, device=device)
# res = reconstruct_from_latent_ae_spCond(vae, train_x_latent,vae_coord_train, device=device)


# Data = 'test1_vaesp_spCond_test3test_114relu_2000-256-128_vae_diffusion(bs2048)_ode(bs1024_iter500)_cfg_from0slice'
# Data = 'test1_vaesp_spCond_test7test_114relu_2000-256-128_vae_diffusion(bs2048)_ode(bs1024_iter500)_cfg_from0slice'
# Data = 'test1_vaesp_spCond_test3-4test_118relu_2000-256-128_vae_diffusion(bs2048)_ode(bs1024_iter1000)_cfg_from0slice_diffRecon'
# Data = 'test1_vaesp_spCond_test3-5test_1110relu_2000-256-128_vae_diffusion(bs2048)_ode(bs1024_iter1000)_cfg_from0slice_diffRecon'
# Data = 'test1_vaesp_spCond_test5-7test_117relu_2000-256-128_vae_diffusion(bs2048)_ode(bs1024_iter500)_cfg_from0slice_diffRecon_new_forward'

# Data = 'test2_vaesp_spCond_test6test_1024relu_2000-128_randomStart_diffRecon(from0slice)_bs512_iter500'
# Data = 'test2_vaesp_spCond_test11test_1024relu_2000-128_randomStart_diffRecon(from0slice)_bs512_iter500'

Data = 'test3_vaesp_spCond_test2test_113relu_2000-128_randomStart_diffRecon(from0slice)'
# Data = 'test3_vaesp_spCond_test3test_114relu_2000-128_randomStart_diffRecon(from0slice)'

# Data = 'test4_vaesp_spCond_test6test_1128relu_2000-256-128_vae_diffusion(bs2048)_ode(bs256_iter100)_cfg_new(from0)'
# Data = 'test4_vaesp_spCond_test12test_1127relu_2000-256-128_vae_diffusion(bs2048)_ode(bs256_iter100)_cfg_new(from0)'

outdir = 'result/' + Data + '/'
if not os.path.exists(outdir):
    os.mkdir(outdir)

# 获取origin cell
# new_adata = ad.AnnData(res)
# recover_adata = recover_slice_from_standard(new_adata, adata_origin, mapping_df, remove_slice[0])
# res = recover_adata.X.toarray()

test_genes = gene_names
diffusion_result_pd = pd.DataFrame(res, columns=test_genes)
diffusion_result_pd.to_csv(outdir +  '/diffusion_impute.csv',header = 1, index = 1)

#******* spatial embedding *****
show_gene= load_show_gene(dataset)#["Pcp4","Lrp1b"]
spatial_key = 'spatial'
save_path_noFilter = outdir + '/spatial_embedding_noFilter.pdf'
plot_spatial_embedding(test_x_adata1_origin, res, spatial_key, show_gene, filter=False, save_path=save_path_noFilter)
save_path_Filter = outdir + '/spatial_embedding_Filter.pdf'
plot_spatial_embedding(test_x_adata1_origin, res, spatial_key, show_gene, filter=True, save_path=save_path_Filter)
print("Plot finished!")

#******** metrics ********
CalDataMetric(Data, outdir, data_spatial_array, test_genes, PATH = 'result/')
extract_marker_stats(test_x_adata1_origin, 10, 'diffusion_gene_Metrics.txt', PATH = 'result/' + Data + '/')
