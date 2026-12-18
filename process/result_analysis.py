import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import datetime
import anndata as ad
import scipy.stats as st
from scipy import sparse

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, homogeneity_score, \
    normalized_mutual_info_score
from sklearn.utils import issparse

from process.data import *
from model.diff_train import *

# from model.spadin_train import get_latent_representation, normal_train_stDiff, reconstruct_from_latent_ae, reconstruct_from_latent_save, reconstruct_from_latent_vae_scNode, train_vae, train_vae_scNode



def clustering_metrics(adata, target, pred, mode="AMI"):
    """
    Evaluate clustering performance.
    
    Parameters
    ----------
    adata
        AnnData object of shape `n_obs` × `n_vars`. Rows correspond to cells and columns to genes.
    target
        Key in `adata.obs` where ground-truth spatial domain labels are stored.
    pred
        Key in `adata.obs` where clustering assignments are stored.
        
    Returns
    -------
    ami
        Adjusted mutual information score.
    ari
        Adjusted Rand index score.
    homo
        Homogeneity score.
    nmi
        Normalized mutual information score.

    """
    if(mode=="AMI"):
        ami = adjusted_mutual_info_score(adata.obs[target], adata.obs[pred])
        print("AMI ",ami)
        return ami
    elif(mode=="ARI"):
        ari = adjusted_rand_score(adata.obs[target], adata.obs[pred])
        print("ARI ",ari)
        return ari
    elif(mode=="Homo"):
        homo = homogeneity_score(adata.obs[target], adata.obs[pred])
        print("Homo ",homo)
        return homo
    elif(mode=="NMI"):
        nmi = normalized_mutual_info_score(adata.obs[target], adata.obs[pred])
        print("NMI ", nmi)
        return nmi

def get_N_clusters(adata, n_cluster, cluster_method='louvain', range_min=0, range_max=3, max_steps=30, tolerance=0):
    """
    Tune the resolution parameter in clustering to make the number of clusters and the specified number as close as possible.
   
    Parameters
    ----------
    adata
        AnnData object of shape `n_obs` × `n_vars`. Rows correspond to cells and columns to genes.
    n_cluster
        Specified number of clusters.
    cluster_method
        Method (`louvain` or `leiden`) used for clustering. By default, cluster_method='louvain'.
    range_min
        Minimum clustering resolution for the binary search.
    range_max
        Maximum clustering resolution for the binary search.
    max_steps
        Maximum number of steps for the binary search.
    tolerance
        Tolerance of the difference between the number of clusters and the specified number.

    Returns
    -------
    adata
        AnnData object with clustering assignments in `adata.obs`:

        - `adata.obs['louvain']` - Louvain clustering assignments if `cluster_method='louvain'`.
        - `adata.obs['leiden']` - Leiden clustering assignments if `cluster_method='leiden'`.

    """

    this_step = 0
    this_min = float(range_min)
    this_max = float(range_max)
    # data
    sc.tl.pca(adata)
    sc.pp.neighbors(adata, n_pcs=30, n_neighbors=30)

    while this_step < max_steps:
        this_resolution = this_min + ((this_max-this_min)/2)
        if cluster_method=='leiden':
            sc.tl.leiden(adata, resolution=this_resolution)
        if cluster_method=='louvain':
            sc.tl.louvain(adata, resolution=this_resolution)
        this_clusters = adata.obs[cluster_method].nunique()

        if this_clusters > n_cluster+tolerance:
            this_max = this_resolution
        elif this_clusters < n_cluster-tolerance:
            this_min = this_resolution
        else:
            print("Succeed to find %d clusters at resolution %.3f."%(n_cluster, this_resolution))
            return adata
        this_step += 1

    print('Cannot find the number of clusters.')
    return adata


# plot
def plot_umap_result(vae, data, spatial, test_index,imputation, dataset, remove_slice, labels, device, save_path=None):
    '''
    vae : VAE model
    data : measured data
    spatial : spatial coordinates of the measured data
    test_index : indices of the test set
    imputation : predicted expression matrix
    dataset : dataset index
    combined_adata : expression matrix of all sections
    remove_slice : held-out sections
    labels : labels of the locations
    '''
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    anndata_list = []
    for i in range(data.shape[0]):
        # data of the current section
        # if i == 5: continue
        slice_data = data[i, test_index, :]
        slice_spatial = spatial[i, test_index, :]
        
        # create AnnData
        adata = ad.AnnData(slice_data)
        
        # obs with the section index
        # adata.obs['slice'] = np.repeat(i*2, slice_data.shape[0])
        adata.obs['slice'] = np.repeat(i, slice_data.shape[0])
        adata.obs['batch'] = np.repeat(1, slice_data.shape[0]) 
        adata.obs['batch'] = adata.obs['batch'].astype('category')
        adata.obs['slice'] = adata.obs['slice'].astype('category')
        adata.obsm['spatial'] = slice_spatial
        
        # append to the list
        anndata_list.append(adata)
    combined_adata = ad.concat(anndata_list, axis=0)
    # combined_adata = combined_adata[combined_adata.obs['slice'].isin(uslice)].copy()
    # combined_adata.obs.index = np.arange(combined_adata.shape[0])
    combined_adata.obs['batch'] = combined_adata.obs['batch'].astype('category')
    combined_adata.obs['slice'] = combined_adata.obs['slice'].astype('category')
    print("new umap...")
    # combined_adata = adata_0.copy()
    # umap_slice = [0,1,2,3,4,5,6,7,8,9,10]
    # umap_slice = [0,5,10,15,20,25,30,35,40,45,50]
    # combined_adata = combined_adata[combined_adata.obs['slice'].isin(umap_slice)].copy()
    true_data_adata = preprocessing_rna(dataset, combined_adata.copy(), min_features=0, min_cells=0) #cell * gene
    true_data_adata.obs['batchType'] = 'true'
    true_data_adata = true_data_adata[true_data_adata.obs['slice'].isin(remove_slice)]
    true_data_adata.obs['index'] = labels
    true_data_adata.obs['index'] = true_data_adata.obs['index'].astype('category')
    for i in remove_slice:
        # new_adata = ad.AnnData(reconstruct_from_latent_vae_scNode(vae, imputation[i], device))
        new_adata = ad.AnnData(reconstruct_from_latent_ae(vae, imputation, device))
        new_adata.var.index = true_data_adata.var.index
        new_adata.obs['batchType'] = 'pred'
        new_adata.obs['slice'] = str(i) + '_pred'
        new_adata.obs['slice'] = new_adata.obs['slice'].astype('category')
        new_adata.obs['index'] = labels
        new_adata.obs['index'] = new_adata.obs['index'].astype('category')
        true_data_adata = true_data_adata.concatenate(new_adata)
    true_data_adata.obs['slice'] = true_data_adata.obs['slice'].astype('category')
    # sc.pp.pca(true_data_adata)
    if issparse(true_data_adata.X):
        dense_data = true_data_adata.X.toarray()
        true_data_adata.X = None
        true_data_adata.X = dense_data
    if np.isnan(true_data_adata.X).any() or np.isinf(true_data_adata.X).any():
        print("Replacing NaN/inf in the data...")
        tmp_data = np.nan_to_num(true_data_adata.X)
        true_data_adata.X = None
        true_data_adata.X = tmp_data
    sc.pp.neighbors(true_data_adata, n_neighbors=50,use_rep='X')
    # sc.tl.umap(true_data_adata, min_dist=0.07, spread = 0.2)
    sc.tl.umap(true_data_adata, min_dist=0.1, spread = 1)
    filename = 'test_Insample2_true1c%d_%s' % (100, timestamp)
    sc.pl.umap(true_data_adata, color=['slice', 'index'],legend_fontsize=15, ncols=2,size = 20, save=filename)


    true2_data_adata = preprocessing_rna(dataset, combined_adata.copy(), min_features=0, min_cells=0) #cell * gene
    true2_data_adata.obs['batchType'] = 'true'
    true2_data_adata = true2_data_adata[true2_data_adata.obs['slice'].isin([0,1,2])]

    true2_data_adata = true2_data_adata.concatenate(new_adata)
    true2_data_adata.obs['slice'] = true2_data_adata.obs['slice'].astype('category')
    # sc.pp.pca(true2_data_adata)
    if issparse(true2_data_adata.X):
        dense_data = true2_data_adata.X.toarray()
        true2_data_adata.X = None
        true2_data_adata.X = dense_data
    if np.isnan(true2_data_adata.X).any() or np.isinf(true2_data_adata.X).any():
        print("Replacing NaN/inf in the data...")
        tmp_data = np.nan_to_num(true2_data_adata.X)
        true2_data_adata.X = None
        true2_data_adata.X = tmp_data
    sc.pp.neighbors(true2_data_adata, n_neighbors=50,use_rep='X')
    # sc.tl.umap(true2_data_adata, min_dist=0.07, spread = 0.2)
    sc.tl.umap(true2_data_adata, min_dist=0.1, spread = 1)
    filename = 'test_Insample2_true2c%d_%s' % (910, timestamp)
    sc.pl.umap(true2_data_adata, color=['slice', 'index'],legend_fontsize=15, ncols=2,size = 20, save=filename)

    pred_data_adata = preprocessing_rna(dataset, combined_adata.copy(), min_features=0, min_cells=0) #cell * gene
    # pred_data_adata = pred_data_adata[~pred_data_adata.obs['slice'].isin(remove_slice)]
    pred_data_adata.obs['batchType'] = 'true'
    for t in remove_slice:
        # new_adata = ad.AnnData(reconstruct_from_latent_ae(vae, imputation[t][:n_samples], device))
        # new_adata = ad.AnnData(reconstruct_from_latent_ae(vae, imputation[t], device))
        # new_adata = ad.AnnData(reconstruct_from_latent_vae_scNode(vae, imputation[t], device))
        new_adata = ad.AnnData(reconstruct_from_latent_ae(vae, imputation, device))
        new_adata.var.index = pred_data_adata.var.index
        new_adata.obs['batchType'] = 'pred'
        new_adata.obs['slice'] = str(t) + '_pred'
        new_adata.obs['slice'] = new_adata.obs['slice'].astype('category')
        pred_data_adata = pred_data_adata.concatenate(new_adata)
    # pred_data_adata= pred_data_adata[pred_data_adata.obs['slice'].argsort()]
    pred_data_adata.obs['slice'] = pred_data_adata.obs['slice'].astype('category')
    pred_data_adata.obs['batchType'] = pred_data_adata.obs['batchType'].astype('category')
    # sc.pp.pca(pred_data_adata)
    if issparse(pred_data_adata.X):
        dense_data = pred_data_adata.X.toarray()
        pred_data_adata.X = None
        pred_data_adata.X = dense_data
    if np.isnan(pred_data_adata.X).any() or np.isinf(pred_data_adata.X).any():
        print("Replacing NaN/inf in the data...")
        tmp_data =  np.nan_to_num(pred_data_adata.X)  # replace NaN/inf
        pred_data_adata.X = None
        pred_data_adata.X = tmp_data
    sc.pp.neighbors(pred_data_adata, n_neighbors=50,use_rep='X')
    # sc.tl.umap(pred_data_adata, min_dist=0.07, spread = 0.2)
    sc.tl.umap(pred_data_adata, min_dist=0.1, spread = 1)
    filename = 'test_Insample2_predc%d_%s' % (100, timestamp)
    sc.pl.umap(pred_data_adata, color=['slice', 'batchType'],legend_fontsize=15, ncols=2, size = 12,save=filename)

    print("new latent umap...")
    # true_vae_adata, train_true_loader, test_true_loader = load_data(dataset, combined_adata.copy(), 'batch', min_features=0, min_cells=0, processed=False)
    # latent = vae.encodeBatch(test_true_loader, device, eval=eval)  # latent representations, shape (n_cells, latent_dim)
    # # keep the time points
    # time_points = combined_adata.obs['slice'].values
    # # AnnData with the latent representations
    # true_data_adata = ad.AnnData(X=latent)
    # # add the time points to obs
    # true_data_adata.obs['slice'] = time_points
    # sc.pp.pca(true_data_adata)
    # sc.pp.neighbors(true_data_adata, n_neighbors=30,use_rep='X_pca')
    # sc.tl.umap(true_data_adata, min_dist=0.1)
    # sc.pl.umap(true_data_adata, color=['slice'],legend_fontsize=15, ncols=2, size=15,save='test_true_all%d' %(100))


    # pred_data_adata = true_data_adata.copy()
    # # pred_data_adata = pred_data_adata[~pred_data_adata.obs['slice'].isin(remove_slice)]
    # pred_data_adata.obs['batchType'] = 'true'
    # for t in remove_slice:
    #     # new_adata = ad.AnnData(reconstruct_from_latent_ae(vae, imputation[t][:n_samples], device))
    #     new_adata = ad.AnnData(imputation[t][:n_samples])
    #     new_adata.var.index = pred_data_adata.var.index
    #     new_adata.obs['batchType'] = 'pred'
    #     new_adata.obs['slice'] = str(t) + '_pred'
    #     new_adata.obs['slice'] = new_adata.obs['slice'].astype('category')
    #     pred_data_adata = pred_data_adata.concatenate(new_adata)
    # # pred_data_adata= pred_data_adata[pred_data_adata.obs['slice'].argsort()]
    # pred_data_adata.obs['slice'] = pred_data_adata.obs['slice'].astype('category')
    # pred_data_adata.obs['batchType'] = pred_data_adata.obs['batchType'].astype('category')
    # sc.pp.pca(pred_data_adata)
    # sc.pp.neighbors(pred_data_adata, n_neighbors=30,use_rep='X')
    # sc.tl.umap(pred_data_adata, min_dist=0.1)
    # sc.pl.umap(pred_data_adata, color=['slice', 'batchType'],legend_fontsize=15, ncols=2, size=15,save='test_pred_all%d' %(100))


    print("Compare true and reconstructed data...")
    # true_data = []
    # # combined_adata = adata_0.copy()
    # data = preprocessing_rna(dataset, combined_adata.copy(), min_features=0, min_cells=0).X.toarray()
    # cell_tps = combined_adata.obs['slice']
    # n_tps = len(np.unique(cell_tps))
    # traj_data = [torch.FloatTensor(data[np.where(cell_tps == t)[0], :]) for t in range(0, n_tps)]
    # true_data = [each.detach().numpy() for each in traj_data]
    # # for i, tp in enumerate(umap_slice):
    # #     # indices of the locations at this time point
    # #     indices = combined_adata.obs.index.get_indexer_for(combined_adata.obs[combined_adata.obs['slice'] == tp].index)
    # #     # fill in train_x_latent
    # #     true_data.append(true_data_array[indices]) # 12 true cell num 2000
    # true_cell_tps = np.concatenate([np.repeat(t, each.shape[0]) for t, each in enumerate(true_data)]) # (38731, )(time point of each location)
    # pred_cell_tps = np.concatenate([np.repeat(t, imputation[t].shape[0]) for t in range(imputation.shape[0])]) #(24000, ) 0-11*2000 !!!!
    # # reorder_pred_data = [reconstruct_from_latent_ae(vae, imputation[t], device) for t in range(imputation.shape[0])] # 12 2000cell 2000gene
    # reorder_pred_data = [reconstruct_from_latent_vae_scNode(vae, imputation[t], device) for t in range(imputation.shape[0])] # 12 2000cell 2000gene
    # true_umap_traj, umap_model, pca_model = umapWithPCA(np.concatenate(true_data, axis=0), n_neighbors=50, min_dist=0.1, pca_pcs=50)
    # pred_umap_traj = umap_model.transform(pca_model.transform(np.concatenate(reorder_pred_data, axis=0)))
    # plotPredAllTime(true_umap_traj, pred_umap_traj, true_cell_tps, pred_cell_tps)
    # plotPredTestTime(true_umap_traj, pred_umap_traj, true_cell_tps, pred_cell_tps , remove_slice) # test_tps tensor(4 , 6 , 8)
    print("Compute metrics...")
    # test_tps_list = slices_to_remove
    # i = 0
    # for t in test_tps_list:
    #     print("-" * 70)
    #     print("t = {}".format(t))
    #     # -----
        
    #     # res = reconstruct_from_latent_ae(vae, imputation[t][:n_samples], device)
    #     res = reconstruct_from_latent_vae_scNode(vae, imputation[t][:n_samples], device)
    #     # print(data_spatial_array.shape)
    #     pred_global_metric = globalEvaluation(data_spatial_res[i], res)
    #     print(pred_global_metric)
    #     i = i + 1

def plot_spatial_embedding(adata, pred_data, spatial_key,show_gene,filter=False, save_path=None):
    adata1_coord = adata.copy()

    X_interp = pred_data

    if filter:
        # h = 99.8 #99.5
        # l = 1#0.5
        h = 99.8
        l = 1
        X_interp[X_interp > np.percentile(X_interp,h)] = np.percentile(X_interp,h)
        X_interp[X_interp < np.percentile(X_interp,l)] = np.percentile(X_interp,l)
        # X_interp[X_interp < np.percentile(X_interp,l)] = 0

    adata1_coord.X = X_interp
    sc.set_figure_params(dpi=80, figsize=(3, 3))
    # visualize the interpolation results
    sc.pl.embedding(adata1_coord, basis=spatial_key, color=show_gene, show=False)
    plt.savefig(save_path, bbox_inches='tight')  # output path


# plot ode_latent and vae_latent
def plot_ode_latent_umap(latent, n_tps , traj_data = None, vae1 = None):
    # latent umap
    pred_latent = []
    vae_latent = []
    for i in range(0, n_tps):
    # for i in [4,5,6,7, 8]:
        latent_tmp = latent[:,i,:].cpu().detach().numpy()
        # latent_tmp = latent[i].cpu().detach().numpy()
        new_adata = ad.AnnData(latent_tmp)
        new_adata.obs['batchType'] = 'ode'
        new_adata.obs['slice'] = str(i)
        new_adata.obs['slice'] = new_adata.obs['slice'].astype('category')
        # new_adata.obs['index'] = labels
        # new_adata.obs['index'] = new_adata.obs['index'].astype('category')
        pred_latent.append(new_adata)
    combined_latent_adata = ad.concat(pred_latent,axis=0)
    if(traj_data != None and vae1 != None):
        for i in range(0, n_tps):
            latent_tmp = vae1.encode(traj_data[i]).cpu().detach().numpy()
            new_adata = ad.AnnData(latent_tmp)
            new_adata.obs['batchType'] = 'vae'
            new_adata.obs['slice'] = str(i)
            new_adata.obs['slice'] = new_adata.obs['slice'].astype('category')
            # new_adata.obs['index'] = labels
            # new_adata.obs['index'] = new_adata.obs['index'].astype('category')
            vae_latent.append(new_adata)
        combined_vae_latent_adata = ad.concat(vae_latent, axis = 0)
        combined_latent_adata = combined_latent_adata.concatenate(combined_vae_latent_adata)
    # combined_latent_adata = combined_vae_latent_adata
    sc.pp.pca(combined_latent_adata)
    sc.pp.neighbors(combined_latent_adata, n_neighbors=50,use_rep='X_pca')
    sc.tl.umap(combined_latent_adata, min_dist=0.3, spread = 1)
    sc.pl.umap(combined_latent_adata, color=['slice', 'batchType'],legend_fontsize=15, ncols=2,size = 20, save='test_ode_latent_all')

def plot_recon_data_umap(dataset, combined_adata, remove_slice, imputation):
    true_data_adata = preprocessing_rna(dataset, combined_adata.copy(), min_features=0, min_cells=0) #cell * gene
    true_data_adata.obs['batchType'] = 'true'
    # true_data_adata = true_data_adata[true_data_adata.obs['slice'].isin(remove_slice)]
    # for i in remove_slice:
    for i in [0,1,2,3]:
        # new_adata = ad.AnnData(reconstruct_from_latent_vae_scNode(vae, test_x_latent, device))
        # new_adata = ad.AnnData(reconstruct_from_latent_ae(vae, imputation[i], device))
        # new_adata = ad.AnnData(reconstruct_from_latent_ae(vae, imputation[i][:n_sample], device))
        new_adata = ad.AnnData(imputation[i])
        new_adata.var.index = true_data_adata.var.index
        new_adata.obs['batchType'] = 'pred'
        new_adata.obs['slice'] = str(i) + '_pred'
        new_adata.obs['slice'] = new_adata.obs['slice'].astype('category')
        true_data_adata = true_data_adata.concatenate(new_adata)
    true_data_adata.obs['slice'] = true_data_adata.obs['slice'].astype('category')

    sc.pp.pca(true_data_adata)
    repair_data(true_data_adata)
    sc.pp.neighbors(true_data_adata, n_neighbors=50,use_rep='X_pca')
    sc.tl.umap(true_data_adata, min_dist=0.1, spread = 1)
    sc.pl.umap(true_data_adata, color=['slice'],legend_fontsize=15, ncols=2,size = 20, save='test_true1_all%d' %(100))

def repair_data(adata):
    if issparse(adata.X):
        dense_data = adata.X.toarray()
        adata.X = None
        adata.X = dense_data
    if np.isnan(adata.X).any() or np.isinf(adata.X).any():
        print("Replacing NaN/inf in the data...")
        tmp_data = np.nan_to_num(adata.X)
        adata.X = None
        adata.X = tmp_data


def scale_max(df):
    result = pd.DataFrame()
    for label, content in df.items():
        content = content / content.max()
        result = pd.concat([result, content], axis=1)
    return result

def scale_z_score(df):
    result = pd.DataFrame()
    for label, content in df.items():
        content = st.zscore(content)
        content = pd.DataFrame(content, columns=[label])
        result = pd.concat([result, content], axis=1)
    return result


def scale_plus(df):
    result = pd.DataFrame()
    for label, content in df.items():
        content = content / content.sum()
        result = pd.concat([result, content], axis=1)
    return result

def logNorm(df):
    df = np.log1p(df)
    df = st.zscore(df)
    return df

def cal_ssim(im1, im2, M):
    assert len(im1.shape) == 2 and len(im2.shape) == 2
    assert im1.shape == im2.shape
    mu1 = im1.mean()
    mu2 = im2.mean()
    sigma1 = np.sqrt(((im1 - mu1) ** 2).mean())
    sigma2 = np.sqrt(((im2 - mu2) ** 2).mean())
    sigma12 = ((im1 - mu1) * (im2 - mu2)).mean()
    k1, k2, L = 0.01, 0.03, M
    C1 = (k1 * L) ** 2
    C2 = (k2 * L) ** 2
    C3 = C2 / 2
    l12 = (2 * mu1 * mu2 + C1) / (mu1 ** 2 + mu2 ** 2 + C1)
    c12 = (2 * sigma1 * sigma2 + C2) / (sigma1 ** 2 + sigma2 ** 2 + C2)
    s12 = (sigma12 + C3) / (sigma1 * sigma2 + C3)
    ssim = l12 * c12 * s12

    return ssim

class CalculateMeteics:
    def __init__(self, raw_data, genes_name,impute_count_file, prefix, metric):
        
        
        self.impute_count_file = impute_count_file
        if sparse.issparse(raw_data):
            raw_data = raw_data.toarray()
        self.raw_count = pd.DataFrame(raw_data, columns=genes_name)
        self.raw_count.columns = [x.upper() for x in self.raw_count.columns]
        self.raw_count = self.raw_count.T
        self.raw_count = self.raw_count.loc[~self.raw_count.index.duplicated(keep='first')].T
        self.raw_count = self.raw_count.fillna(1e-20)

        self.impute_count = pd.read_csv(impute_count_file, header=0, index_col=0)
        self.impute_count.columns = [x.upper() for x in self.impute_count.columns]
        self.impute_count = self.impute_count.T
        self.impute_count = self.impute_count.loc[~self.impute_count.index.duplicated(keep='first')].T
        self.impute_count = self.impute_count.fillna(1e-20)
        # self.impute_count = self.impute_count.replace([np.inf, -np.inf], np.nan)
        # self.impute_count = self.impute_count.fillna(1)
        self.prefix = prefix
        self.metric = metric
        
    def COS(self, raw, impute, scale=None):
        if raw.shape[0] == impute.shape[0]:
            result = pd.DataFrame()
            for label in raw.columns:
                if label not in impute.columns:
                    cos_sim = 0
                else:
                    raw_col = raw.loc[:, label].fillna(1e-20).values.reshape(1, -1)
                    impute_col = impute.loc[:, label].fillna(1e-20).values.reshape(1, -1)
                    cos_sim = cosine_similarity(raw_col, impute_col)[0, 0]
                cos_df = pd.DataFrame(cos_sim, index=["COS"], columns=[label])
                result = pd.concat([result, cos_df], axis=1)
        else:
            print("columns error")
        return result

    def SSIM(self, raw, impute, scale='scale_max'):
        if scale == 'scale_max':
            raw = scale_max(raw)
            impute = scale_max(impute)
        else:
            print('Please note you do not scale data by scale max')
        if raw.shape[0] == impute.shape[0]:
            result = pd.DataFrame()
            for label in raw.columns:
                if label not in impute.columns:
                    ssim = 0
                else:
                    raw_col = raw.loc[:, label]
                    impute_col = impute.loc[:, label]
                    impute_col = impute_col.fillna(1e-20)
                    raw_col = raw_col.fillna(1e-20)
                    M = [raw_col.max(), impute_col.max()][raw_col.max() > impute_col.max()]
                    raw_col_2 = np.array(raw_col)
                    raw_col_2 = raw_col_2.reshape(raw_col_2.shape[0], 1)
                    impute_col_2 = np.array(impute_col)
                    impute_col_2 = impute_col_2.reshape(impute_col_2.shape[0], 1)
                    ssim = cal_ssim(raw_col_2, impute_col_2, M)

                ssim_df = pd.DataFrame(ssim, index=["SSIM"], columns=[label])
                result = pd.concat([result, ssim_df], axis=1)
        else:
            print("columns error")
        return result

    def JS(self, raw, impute, scale='scale_plus'):
        if scale == 'scale_plus':
            raw = scale_plus(raw)
            impute = scale_plus(impute)
        else:
            print('Please note you do not scale data by plus')
        if raw.shape[0] == impute.shape[0]:
            result = pd.DataFrame()
            for label in raw.columns:
                if label not in impute.columns:
                    JS = 1
                else:
                    raw_col = raw.loc[:, label]
                    impute_col = impute.loc[:, label]
                    raw_col = raw_col.fillna(1e-20)
                    impute_col = impute_col.fillna(1e-20)
                    M = (raw_col + impute_col) / 2
                    JS = 0.5 * st.entropy(raw_col, M) + 0.5 * st.entropy(impute_col, M)
                JS_df = pd.DataFrame(JS, index=["JS"], columns=[label])
                result = pd.concat([result, JS_df], axis=1)
        else:
            print("columns error")
        return result
    
    def PCC(self, raw, impute, scale=None):
        if raw.shape[0] == impute.shape[0]:
            result = pd.DataFrame()
            for label in raw.columns:
                if label not in impute.columns:
                    pearsonr = 0
                else:
                    raw_col = raw.loc[:, label]
                    impute_col = impute.loc[:, label]
                    impute_col = impute_col.fillna(1e-20)
                    raw_col = raw_col.fillna(1e-20)
                    pearsonr, _ = st.pearsonr(raw_col, impute_col)
                pearson_df = pd.DataFrame(pearsonr, index=["PCC"], columns=[label])
                result = pd.concat([result, pearson_df], axis=1)
        else:
            print("columns error")
        return result
    
    def PCC_gene(self, raw, impute, scale=None):
        if raw.shape[0] == impute.shape[0]:
            result = pd.DataFrame()
            for label in raw.columns:
                if label not in impute.columns:
                    pearsonr = 0
                else:
                    raw_col = raw.loc[:, label]
                    impute_col = impute.loc[:, label]
                    
                    mask = raw_col != 0
                    raw_col = raw_col[mask]
                    impute_col = impute_col[mask]
                    
                    if len(raw_col) < 2:
                        pearsonr = 0
                    else:
                        impute_col = impute_col.fillna(1e-20)
                        raw_col = raw_col.fillna(1e-20)
                        pearsonr, _ = st.pearsonr(raw_col, impute_col)
                        

                pearson_df = pd.DataFrame(pearsonr, index=["PCC"], columns=[label])
                result = pd.concat([result, pearson_df], axis=1)
        else:
            print("columns error")
        return result
    
    def SPCC_gene(self, raw, impute, scale=None):
        if raw.shape[0] == impute.shape[0]:
            result = pd.DataFrame()
            for label in raw.columns:
                if label not in impute.columns:
                    spearmanr = 0
                else:
                    raw_col = raw.loc[:, label]
                    impute_col = impute.loc[:, label]

                    
                    mask = raw_col != 0
                    raw_col = raw_col[mask]
                    impute_col = impute_col[mask]
                    
                    if len(raw_col) < 2:
                        spearmanr = 0
                    else:
                        impute_col = impute_col.fillna(1e-20)
                        raw_col = raw_col.fillna(1e-20)
                        spearmanr, _ = st.spearmanr(raw_col, impute_col)
                        
                    
                    
                spearman_df = pd.DataFrame(spearmanr, index=["SPCC"], columns=[label])
                result = pd.concat([result, spearman_df], axis=1)
        else:
            print("columns error")
        return result

    def SPCC(self, raw, impute, scale=None):
        if raw.shape[0] == impute.shape[0]:
            result = pd.DataFrame()
            for label in raw.columns:
                if label not in impute.columns:
                    spearmanr = 0
                else:
                    raw_col = raw.loc[:, label]
                    impute_col = impute.loc[:, label]
                    impute_col = impute_col.fillna(1e-20)
                    raw_col = raw_col.fillna(1e-20)
                    spearmanr, _ = st.spearmanr(raw_col, impute_col)
                spearman_df = pd.DataFrame(spearmanr, index=["SPCC"], columns=[label])
                result = pd.concat([result, spearman_df], axis=1)
        else:
            print("columns error")
        return result

    def RMSE(self, raw, impute, scale='zscore'):
        if scale == 'zscore':
            raw = scale_z_score(raw)
            impute = scale_z_score(impute)
        else:
            print('Please note you do not scale data by zscore')
        if raw.shape[0] == impute.shape[0]:
            result = pd.DataFrame()
            for label in raw.columns:
                if label not in impute.columns:
                    RMSE = 1.5
                else:
                    raw_col = raw.loc[:, label]
                    impute_col = impute.loc[:, label]
                    impute_col = impute_col.fillna(1e-20)
                    raw_col = raw_col.fillna(1e-20)
                    RMSE = np.sqrt(((raw_col - impute_col) ** 2).mean())

                RMSE_df = pd.DataFrame(RMSE, index=["RMSE"], columns=[label])
                result = pd.concat([result, RMSE_df], axis=1)
        else:
            print("columns error")
        return result
    


    # def cluster(self, impu,scale=None):

    #     cpy_x = adata_spatial2.copy()
    #     cpy_x.X = impu

    #     sc.tl.pca(adata_spatial2)
    #     sc.pp.neighbors(adata_spatial2, n_pcs=30, n_neighbors=30)
    #     sc.tl.leiden(adata_spatial2)
    #     tmp_adata1 = adata_spatial2

    #     sc.tl.pca(cpy_x)
    #     sc.pp.neighbors(cpy_x, n_pcs=30, n_neighbors=30)
    #     sc.tl.leiden(cpy_x)
    #     tmp_adata2 = cpy_x

    #     tmp_adata2.obs['class'] = tmp_adata1.obs['leiden']
        
    #     # tmp_adata2 = get_N_clusters(cpy_x, 23, 'leiden')
    #     # tmp_adata2.obs['class'] = adata_spatial2.obs['subclass_label']
        
    #     ari = clustering_metrics(tmp_adata2, 'class', 'leiden', "ARI")
    #     ami = clustering_metrics(tmp_adata2, 'class', 'leiden', "AMI")
    #     homo = clustering_metrics(tmp_adata2, 'class', 'leiden', "Homo")
    #     nmi = clustering_metrics(tmp_adata2, 'class', 'leiden', "NMI")
    #     result = pd.DataFrame([[ari, ami, homo, nmi]], columns=["ARI", "AMI", "Homo", "NMI"])
    #     return result

    def compute_all(self):
        raw = self.raw_count
        impute = self.impute_count
        prefix = self.prefix
        # SSIM_gene = self.SSIM(raw, impute)
        # JS_gene = self.JS(raw, impute)
        # Pearson_gene = self.PCC_gene(raw, impute)
        # Spearman_gene = self.SPCC_gene(raw, impute)
        Pearson_gene = self.PCC(raw, impute)
        Spearman_gene = self.SPCC(raw, impute)
        Cosine_gene = self.COS(raw, impute)
        # RMSE_gene = self.RMSE(raw, impute)

        # SSIM_cell = self.SSIM(raw.T, impute.T)
        # JS_cell = self.JS(raw.T, impute.T)
        Pearson_cell = self.PCC(raw.T, impute.T)
        Spearman_cell = self.SPCC(raw.T, impute.T)
        Cosine_cell = self.COS(raw.T, impute.T)
        # RMSE_cell = self.RMSE(raw.T, impute.T)

        # cluster_result = self.cluster(impute)

        # result_gene = pd.concat([Spearman_gene, Pearson_gene, SSIM_gene, RMSE_gene, JS_gene], axis=0)
        result_gene = pd.concat([Spearman_gene, Pearson_gene, Cosine_gene], axis=0)
        result_gene.T.to_csv(prefix + "_gene_Metrics.txt", sep='\t', header=1, index=1)

        # result_cell = pd.concat([Spearman_cell, Pearson_cell, SSIM_cell, RMSE_cell, JS_cell], axis=0)
        result_cell = pd.concat([Spearman_cell, Pearson_cell, Cosine_cell], axis=0)
        result_cell.T.to_csv(prefix + "_cell_Metrics.txt", sep='\t', header=1, index=1)

        # cluster_result.to_csv(prefix + "_cluster_Metrics.txt", sep='\t', header=1, index=1)
        # self.accuracy = result_all
        return result_gene


import seaborn as sns
import os

def CalDataMetric(Data, outdir, data_spatial_array, test_genes, PATH):
    print ('We are calculating the : ' + Data + '\n')

    # metrics = ['SPCC(gene)','PCC(gene)','SSIM(gene)','RMSE(gene)','JS(gene)',
    #           'SPCC(cell)','PCC(cell)','SSIM(cell)','RMSE(cell)','JS(cell)']
    # metric = ['SPCC','PCC','SSIM','RMSE','JS']
    metrics = ['SPCC(gene)','PCC(gene)', 'Cosine(gene)',
              'SPCC(cell)','PCC(cell)', 'Cosine(cell)']
    metric = ['SPCC','PCC', 'COS']
    impute_count_dir = PATH + Data
    impute_count = os.listdir(impute_count_dir)
    impute_count = [x for x in impute_count if x [-3:] == 'csv']
    methods = []
    if len(impute_count)!=0:
        medians = pd.DataFrame()
        for impute_count_file in impute_count:
            print(impute_count_file)
            prefix = impute_count_file.split('_')[0]
            methods.append(prefix)
            prefix = impute_count_dir + '/' + prefix
            impute_count_file = impute_count_dir + '/' + impute_count_file
            # if not os.path.isfile(prefix + '_Metrics.txt'):
            print (impute_count_file)
            CM = CalculateMeteics(data_spatial_array, test_genes, impute_count_file = impute_count_file, prefix = prefix, metric = metric)
            CM.compute_all()

            # median
            median = []
            for j in ['_gene','_cell']:
            # j = '_gene'
            #     median = []
                tmp = pd.read_csv(prefix + j + '_Metrics.txt', sep='\t', index_col=0)
                for m in metric:
                    median.append(np.nanmedian(tmp[m]))
            median = pd.DataFrame([median], columns=metrics)
            # clustering metrics
            # clu = pd.read_csv(prefix + '_cluster' + '_Metrics.txt', sep='\t', index_col=0)
            # median = pd.concat([median, clu], axis=1)
            medians = pd.concat([medians, median], axis=0)

        # metrics += ["ARI", "AMI", "Homo", "NMI"]
        medians.columns = metrics
        medians.index = methods
        # medians.index = ['gimVI_gene', 'gimVI_cell', 'Tangram_gene', 'Tangram_cell',
        #                  'stPlus_gene', 'stPlus_cell','SpaGE_gene', 'SpaGE_cell']
        medians.to_csv(outdir +  '/final_result.csv',header = 1, index = 1)

def extract_marker_stats(data_spatial_array, top_n, txt_file, PATH, output_file="marker_result.txt"):
    """
    Extract the SPCC/PCC/COS of marker genes from the metric file and compute their median.
    ----------
    data_spatial_array : AnnData or pandas.DataFrame
        expression matrix (locations x genes)
    genelist : list
        genes to query
    txt_file : str
        path of the txt file with SPCC/PCC/COS
    output_file : str
        output path
    """
    
    sc.pp.scale(data_spatial_array, max_value=10)
    sc.tl.pca(data_spatial_array, svd_solver='arpack')
    sc.pp.neighbors(data_spatial_array, n_neighbors=10, n_pcs=40)

    sc.tl.leiden(data_spatial_array, resolution=0.5)   # resolution
    # sc.pl.umap(data_spatial_array, color=['leiden'])

    sc.tl.rank_genes_groups(data_spatial_array, groupby='leiden', method='wilcoxon') # differential expression
    sc.pl.rank_genes_groups(data_spatial_array, n_genes=20, sharey=False)

    marker_df = sc.get.rank_genes_groups_df(data_spatial_array, group=None)
    # top_n genes of each group
    top_markers = marker_df.groupby("group").head(top_n)["names"].unique().tolist()
    
    print(f"{len(top_markers)} marker genes found")


    # read the txt file
    # df = pd.read_csv(PATH + txt_file, sep="\t")
    df = pd.read_csv(os.path.join(PATH, txt_file), sep="\t")
    df = df.fillna(0)  # fill missing values with 0

    # select genes
    top_markers_upper = [g.upper() for g in top_markers]
    df.iloc[:,0] = df.iloc[:,0].str.upper()  # gene names in the txt file
    df_selected = df[df.iloc[:,0].isin(top_markers_upper)]
    df_selected = df_selected.set_index(df.columns[0])  # gene names as index

    # median
    medians = df_selected[["SPCC", "PCC", "COS"]].median()
    medians.name = "Median"
    # mean
    means = df_selected[["SPCC", "PCC", "COS"]].mean()
    means.name = "Mean"

    # combine results
    # result = pd.concat([df_selected, medians.to_frame().T])
    # copy the selected results
    result = df_selected[["SPCC","PCC","COS"]].copy()

    # append the median and mean rows
    result.loc["Median"] = medians
    result.loc["Mean"] = means

    # save
    result.to_csv(PATH + output_file, sep="\t")

    print(f"Results saved to {output_file}")
    return result

def CalDataMetric_multiSlice(Data, outdir, data_spatial_array_list, test_genes, slice_ids, PATH, method_prefix):
    """
    Metrics for multiple reconstructed sections.
    
    Parameters
    ----------
    Data : str
        name of the result folder
    outdir : str
        output path
    data_spatial_array_list : list
        measured expression matrices, in the order of slice_ids
    test_genes : list
        genes to evaluate
    slice_ids : list[int]
        section indices
    PATH : str
        root path
    method_prefix : str
        method prefix in the file names, e.g. "diffusion"
    
    File names:
    ----------
    {method_prefix}_impute_slice{slice_id}.csv
    """
    print(f"\n[CalDataMetric_multiSlice] computing metrics for {len(slice_ids)} sections (method: {method_prefix})...\n")

    all_medians = []  # median results of each section

    for i, (slice_id, data_spatial_array) in enumerate(zip(slice_ids, data_spatial_array_list)):
        print(f"=== Slice {slice_id} ({i+1}/{len(slice_ids)}) ===")

        slice_outdir = os.path.join(outdir, f"slice_{slice_id}")
        os.makedirs(slice_outdir, exist_ok=True)

        # file name
        impute_count_file = f"{method_prefix}_impute_slice{slice_id}.csv"
        impute_count_file_path = os.path.join(PATH, Data, impute_count_file)

        if not os.path.exists(impute_count_file_path):
            print(f"Slice {slice_id}: file {impute_count_file} not found, skipped.")
            continue

        metrics = ['SPCC(gene)', 'PCC(gene)', 'Cosine(gene)',
                   'SPCC(cell)', 'PCC(cell)', 'Cosine(cell)']
        metric = ['SPCC', 'PCC', 'COS']

        prefix = f"{method_prefix}_slice{slice_id}"
        prefix_path = os.path.join(slice_outdir, prefix)
        methods = [prefix]

        print(f"Computing metrics for slice {slice_id}...")
        CM = CalculateMeteics(
            data_spatial_array, test_genes,
            impute_count_file=impute_count_file_path,
            prefix=prefix_path, metric=metric
        )
        CM.compute_all()

        # read the metric file and take the median
        median = []
        for j in ['_gene', '_cell']:
            tmp = pd.read_csv(prefix_path + j + '_Metrics.txt', sep='\t', index_col=0)
            for m in metric:
                median.append(np.nanmedian(tmp[m]))
        medians = pd.DataFrame([median], columns=metrics)
        medians.index = methods

        medians.to_csv(os.path.join(slice_outdir, 'final_result.csv'), sep=',')
        medians["slice"] = slice_id
        all_medians.append(medians)

    # combine the results of all sections
    if all_medians:
        final_df = pd.concat(all_medians)
        final_df.to_csv(os.path.join(outdir, f"final_result_allSlices_{method_prefix}.csv"), sep=',')
        print(f"\nResults of all sections saved to {outdir}/final_result_allSlices_{method_prefix}.csv")
    else:
        print("No result file was generated.")

def extract_marker_stats_multiSlice(data_spatial_array_list, slice_ids, PATH, method_prefix, top_n=20):
    """
    Multi-section version: extract the SPCC/PCC/COS of marker genes for each section and compute their median and mean.
    
    Parameters
    ------
    data_spatial_array_list : list[AnnData]
        AnnData of each section (in the order of slice_ids)
    slice_ids : list[int]
        section indices
    PATH : str
        root folder of the metric files (outdir of the previous function)
    method_prefix : str
        method prefix (e.g. "diffusion")
    top_n : int, default=20
        number of marker genes per cluster

    Output
    ------
    for each section:
        PATH/slice_{id}/marker_result.txt
    """
    print(f"\n[extract_marker_stats_multiSlice] processing {len(slice_ids)} sections (method: {method_prefix})...\n")

    for i, (slice_id, adata) in enumerate(zip(slice_ids, data_spatial_array_list)):
        print(f"=== Slice {slice_id} ({i+1}/{len(slice_ids)}) ===")

        slice_dir = os.path.join(PATH, f"slice_{slice_id}")
        os.makedirs(slice_dir, exist_ok=True)

        metrics_file = os.path.join(slice_dir, f"{method_prefix}_slice{slice_id}_gene_Metrics.txt")
        if not os.path.exists(metrics_file):
            print(f"{metrics_file} not found, section skipped.")
            continue

        output_file = os.path.join(slice_dir, "marker_result.txt")

        # marker genes
        print(f"Computing marker genes of slice {slice_id}...")
        sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, svd_solver='arpack')
        sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
        sc.tl.leiden(adata, resolution=0.5)
        sc.tl.rank_genes_groups(adata, groupby='leiden', method='wilcoxon')

        marker_df = sc.get.rank_genes_groups_df(adata, group=None)
        top_markers = marker_df.groupby("group").head(top_n)["names"].unique().tolist()
        print(f"   {len(top_markers)} marker genes")

        # read the metric file
        df = pd.read_csv(metrics_file, sep="\t")
        df = df.fillna(0)
        df.iloc[:, 0] = df.iloc[:, 0].astype(str).str.upper()

        top_markers_upper = [g.upper() for g in top_markers]
        df_selected = df[df.iloc[:, 0].isin(top_markers_upper)]
        df_selected = df_selected.set_index(df.columns[0])

        if df_selected.empty:
            print(f"Slice {slice_id}: no marker gene found in the metric file, skipped.")
            continue

        # statistics
        medians = df_selected[["SPCC", "PCC", "COS"]].median()
        medians.name = "Median"
        means = df_selected[["SPCC", "PCC", "COS"]].mean()
        means.name = "Mean"

        result = df_selected[["SPCC", "PCC", "COS"]].copy()
        result.loc["Median"] = medians
        result.loc["Mean"] = means

        # save the results
        result.to_csv(output_file, sep="\t")
        print(f"Marker results of slice {slice_id} saved to {output_file}\n")

    print("Marker genes of all sections done.")