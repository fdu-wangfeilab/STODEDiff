import numpy as np
import pandas as pd
import os
import anndata as ad
import scanpy as sc
import torch
import sys
import scipy.sparse as sp
from torch.utils.data import DataLoader, TensorDataset

torch.set_default_tensor_type('torch.FloatTensor')

from process.data import *
from process.result_analysis import *
from model.layer import *
from model.diff_model import *
from model.diff_train import *
from model.ode_model import *

# ******** preprocess ********
dataset = 1
split_type = 'three_interpolation'
# split_type = 'one_forecasting'

adata ,x_dim, num_slices= load_time_data(dataset)
remove_slice = load_remove_slice(dataset, split_type)

combined_adata = adata.copy()
combined_adata.obs['slice'] = combined_adata.obs['slice'].astype('category')

slices_to_remove = remove_slice

train_vae_adata1 = combined_adata[~combined_adata.obs['slice'].isin(slices_to_remove)].copy()
train_x_adata1 = combined_adata[~combined_adata.obs['slice'].isin(slices_to_remove)].copy()

data_spatial_array_list = []
test_x_adata_origin_list = []

for slice_idx in remove_slice:
    print(f'=== Loading and preprocessing slice {slice_idx} ===')

    # 1️⃣ 取出对应切片
    adata_slice = combined_adata[combined_adata.obs['slice'] == slice_idx].copy()
    test_x_adata_origin_list.append(adata_slice)

    # 2️⃣ RNA预处理（如归一化、过滤）
    adata_processed = preprocessing_rna(
        dataset,
        adata_slice.copy(),
        min_features=0,
        min_cells=0
    )

    # 3️⃣ 转为稠密矩阵并保存
    X_dense = adata_processed.X.toarray() if sp.issparse(adata_processed.X) else adata_processed.X
    data_spatial_array_list.append(X_dense)

gene_names = train_x_adata1.var_names

# ************** 训练vae ***********************


threeD = True
vae_bs = 128 
train_vae_adata, train_vae_loader, test_vae_loader, vae_coord_train = load_data_spCond(train_vae_adata1,  batch_size=vae_bs, threeD=threeD) 
# _, _, test_x_loader, vae_coord = load_data_spCond(test_x_adata1_origin, batch_size=vae_bs, threeD=threeD)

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
# vae_ckpt = "test101_inter3-5_250-256.pth"
vae_ckpt = "test101_infer5-7_250-256.pth"


vae_path = vae_ckpt_path + vae_ckpt
train_vae_SPCond(train_vae_loader, vae, device,  pretrain_iters, pretrain_lr, kl_coeff=0.0, path2=vae_path)
# vae = torch.load(vae_path)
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
# vae2_ckpt = "test101_inter3-5_250-256-128.pth"
vae2_ckpt = "test101_infer5-7_250-256-128.pth"

vae2_path = vae_ckpt_path + vae2_ckpt
train_vae_SPCond(train_vae_loader, vae2, device, pretrain_iters, pretrain_lr, kl_coeff=0.0, path2=vae2_path)
# vae2 = torch.load(vae2_path)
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

batch_size = 1024 # data1
iters = 1000 # data1

# ******************* diffusion ******************* # TODO，看一下数据，这里是否还需要对齐
train_x_adata1 = ann_data[~ann_data.obs['slice'].isin(slices_to_remove)].copy()

train_cond_latent, spatials_list = get_3dSpatials(ann_data, remove_slice)
coords1 = [
    s for t, s in zip(all_slices, spatials_list) if t not in remove_slice
]
coords1 = torch.FloatTensor(coords1) # shape: (n_cells, 3)
spatials_list_tensor = torch.FloatTensor(spatials_list)

# Data ="test101_inter3-5_2000-256-128_diffusion" # 
Data ="test101_infer5-7_2000-256-128_diffusion" # 


train_ode_data, diffusion_model = diffusion_train(vae2, train_cond_latent, device, Data, dataset, train_x_adata1, test_x_adata1, vae_bs, threeD, latent_dim)
print("Diffusion PreTraining finished!")

latent_ode_model = constructdiff_OdeSP_VAESP_time_Model_randomStart(
    n_genes, latent_dim=latent_dim,
    enc_latent_list=enc_latent_list, dec_latent_list=dec_latent_list, drift_latent_size=drift_latent_size,
    latent_enc_act="none", latent_dec_act=act_name, drift_act=act_name,
    ode_method="euler", diffusion_model = diffusion_model, vae_model = vae2, device = device
)

# doc = "test101_inter3-5_2000-256-128_ode"
doc = "test101_infer5-7_2000-256-128_ode(bs1024_it500)" 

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

# coords1 = spatials_list[remove_slice[0]]
# latent_res = diffusion_impute(latent_ode_model.diff_decoder, latent_ode_model.vae_model, latent[remove_slice[0]].cpu().detach().numpy(), labels1=coords1, gene_num = n_genes, device=device) # TODO best


# device = 'cpu'
# # train_x_latent = latent[remove_slice[0]].cpu().detach().numpy()
# # latent_res = reconstruct_from_latent_ae_spCond(vae2, train_x_latent,coords1, device=device)
# res = reconstruct_from_latent_ae_spCond(vae, latent_res, coords1, device=device)
# # res = reconstruct_from_latent_ae_spCond(vae, train_x_latent,vae_coord_train, device=device)


# Data = 'test101_vaesp_spCond_test3-5test_1110relu_2000-256-128_vae_diffusion(bs2048)_ode(bs1024_iter1000)_cfg_from0slice_diffRecon'
Data = 'test101_vaesp_spCond_test5-7test_117relu_2000-256-128_vae_diffusion(bs2048)_ode(bs1024_iter500)_cfg_from0slice_diffRecon_new_forward'  

outdir = 'result/' + Data + '/'
if not os.path.exists(outdir):
    os.mkdir(outdir)


test_genes = gene_names
all_res = []

# tmp_remove_slice = list(range(8))
# tmp_remove_slice = [0,1,2,3,4,5,6]

for i, slice_idx in enumerate(remove_slice):
# for i, slice_idx in enumerate(tmp_remove_slice):
    print(f'=== Processing slice {slice_idx} ===')

    # 1️⃣ diffusion插值
    coords1 = spatials_list[slice_idx]
    latent_input = latent[slice_idx].cpu().detach().numpy()
    latent_res = diffusion_impute(
        latent_ode_model.diff_decoder,
        latent_ode_model.vae_model,
        latent_input,
        labels1=coords1
    )
    # latent_res = reconstruct_from_latent_ae_spCond(vae2, latent_input,coords1, device='cpu')

    # device = 'cpu'
    # 2️⃣ 从latent重建到基因表达空间
    res = reconstruct_from_latent_ae_spCond(vae, latent_res, coords1, device='cpu')
    all_res.append(res)

    # 3️⃣ 保存csv
    diffusion_result_pd = pd.DataFrame(res, columns=test_genes)
    diffusion_result_pd.to_csv(os.path.join(outdir, f'diffusion_impute_slice{slice_idx}.csv'),
                               header=True, index=True)

    # 4️⃣ 绘制空间可视化
    show_gene = load_show_gene(dataset)
    spatial_key = 'spatial'

    save_path_noFilter = os.path.join(outdir, f'spatial_embedding_noFilter_slice{slice_idx}.pdf')
    plot_spatial_embedding(test_x_adata_origin_list[0], res, spatial_key, show_gene,
                           filter=False, save_path=save_path_noFilter)

    save_path_Filter = os.path.join(outdir, f'spatial_embedding_Filter_slice{slice_idx}.pdf')
    plot_spatial_embedding(test_x_adata_origin_list[0], res, spatial_key, show_gene,
                           filter=True, save_path=save_path_Filter)


#******** metrics ********
CalDataMetric_multiSlice(
    Data=Data,
    outdir=outdir,
    data_spatial_array_list=data_spatial_array_list,
    test_genes=test_genes,
    slice_ids=remove_slice,
    PATH='result/',
    method_prefix="diffusion" 
)

extract_marker_stats_multiSlice(
    test_x_adata_origin_list,
    slice_ids=remove_slice,
    top_n=10,
    PATH=os.path.join('result/', Data),
    method_prefix='diffusion'
)