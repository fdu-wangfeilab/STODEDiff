import scipy
import anndata as ad
import scanpy as sc
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
from anndata import AnnData
from scipy.sparse import issparse, csr

CHUNK_SIZE = 20000


def preprocessing_rna(
        data: int,
        adata: AnnData, 
        min_features: int = 600, 
        min_cells: int = 3, 
        target_sum: int = 10000, 
        n_top_features = 2000, # or gene list
        chunk_size: int = CHUNK_SIZE,
        keep_mt: bool = False,
        backed: bool = False,
        log=None
    ):
    """
    Preprocessing single-cell RNA-seq data
    
    Parameters
    ----------
    adata
        An AnnData matrice of shape n_obs x n_vars. Rows correspond to cells and columns to genes.
    min_features
        Filtered out cells that are detected in less than n genes. Default: 600.
    min_cells
        Filtered out genes that are detected in less than n cells. Default: 3.
    target_sum
        After normalization, each cell has a total count equal to target_sum. If None, total count of each cell equal to the median of total counts for cells before normalization.
    n_top_features
        Number of highly-variable genes to keep. Default: 2000.
    chunk_size
        Number of samples from the same batch to transform. Default: 20000.
    log
        If log, record each operation in the log file. Default: None.
        
    Return
    -------
    The AnnData object after preprocessing.
    """
    if min_features is None: min_features = 600
    if n_top_features is None: n_top_features = 2000
    if target_sum is None: target_sum = 10000

    # adata.layers['count'] = adata.X.copy()
    
    if log: log.info('Preprocessing')
    # if not issparse(adata.X):
    if type(adata.X) != csr.csr_matrix and (not backed) and (not adata.isbacked):
        adata.X = scipy.sparse.csr_matrix(adata.X)
    
    if not keep_mt:
        if log: log.info('Filtering out MT genes')
        # adata = adata[:, [gene for gene in adata.var_names 
        #             if not str(gene).startswith(tuple(['ERCC', 'MT-', 'mt-']))]]
    
    if log: log.info('Filtering cells')
    # sc.pp.filter_cells(adata, min_genes=min_features)
    
    if log: log.info('Filtering features')
    # sc.pp.filter_genes(adata, min_cells=min_cells)

    if log: log.info('Normalizing total per cell')
    if data == 1:
        sc.pp.normalize_total(adata, target_sum=target_sum)
    
    if log: log.info('Log1p transforming')
    if data == 1:
        sc.pp.log1p(adata)
    
    adata.raw = adata # keep the normalized and log1p transformed data as raw gene expression for differential expression analysis
    # data = adata.X.toarray()
    # data = data * 2 - 1
    # adata.X = None
    # adata.X = scipy.sparse.csr_matrix(data, shape=adata.shape, dtype=np.float32)

    # if log: log.info('Finding variable features')
    # if type(n_top_features) == int and n_top_features>0:
    #     sc.pp.highly_variable_genes(adata, n_top_genes=n_top_features, batch_key='batch') #, inplace=False, subset=True)
    #     adata = adata[:, adata.var.highly_variable].copy()
    # elif type(n_top_features) != int:
    #     adata = reindex(adata, n_top_features)
        
    if log: log.info('Batch specific maxabs scaling')
    # adata = batch_scale(adata, chunk_size=chunk_size)
    # adata.X = MaxAbsScaler().fit_transform(adata.X)
    if log: log.info('Processed dataset shape: {}'.format(adata.shape))
    return adata

def load_show_gene(dataset):
    if dataset == 1:
        show_gene = ["Pcp4", "Lrp1b"]
    elif dataset == 2:
        show_gene = ["PCP4"]
    elif dataset == 3:
        show_gene = ["AQP4"]
    elif dataset == 4:
        show_gene = ["BBS1", "Act57B"]
    return show_gene

dataset_path = "dataset"

def load_time_data(dataset):
    if dataset == 1: # processed data mapped to shared reference locations
        adata = sc.read_h5ad(f'{dataset_path}/Data1_processed.h5ad')

        adata.obs['slice_index'] = adata.obs['slice']
        
        coord = adata.obsm['spatial']
        coord_sf =  max(max(coord[:, 0]), max(coord[:, 1]))
        coord = coord / coord_sf  # scale coordinates to [0, 1]
        adata.obsm['spatial'] = coord
        adata.obsm['coord'] = coord

        adata.obs['batch'] = 1
        adata.obs['X_um'] = adata.obsm['spatial'][:, 0]
        adata.obs['Y_um'] = adata.obsm['spatial'][:, 1]
    elif dataset == 2:
        adata = sc.read_h5ad(f'{dataset_path}/Data2_processed.h5ad')
        t = adata.X.toarray()
        adata.X = None
        adata.X = t
        adata.obs['slice_index'] = adata.obs['slice']

        coord = adata.obsm['spatial']
        coord_sf =  max(max(coord[:, 0]), max(coord[:, 1]))
        coord = coord / coord_sf  # scale coordinates to [0, 1]
        adata.obsm['spatial'] = coord

        adata.obs['batch'] = 1
        adata.obsm['coord'] = adata.obsm['spatial']
        adata.obs['X_um'] = adata.obsm['spatial'][:, 0]
        adata.obs['Y_um'] = adata.obsm['spatial'][:, 1]
    elif dataset == 3:
        adata = sc.read_h5ad(f'{dataset_path}/Data3_processed.h5ad')
        adata.obs['slice_index'] = adata.obs['slice']
        
        coord = adata.obsm['spatial']
        coord_sf =  max(max(coord[:, 0]), max(coord[:, 1]))
        coord = coord / coord_sf  # scale coordinates to [0, 1]
        adata.obsm['spatial'] = coord
        adata.obsm['coord'] = adata.obsm['spatial']

        adata.obs['batch'] = 1
        adata.obs['X_um'] = adata.obsm['spatial'][:, 0]
        adata.obs['Y_um'] = adata.obsm['spatial'][:, 1]
    elif dataset == 4:
        adata = sc.read_h5ad(f'{dataset_path}/Data4_processed.h5ad')
        
        adata.obs['slice_index'] = adata.obs['slice']

        coord = adata.obsm['spatial'][:,:2]
        coord_sf =  max(max(coord[:, 0]), max(coord[:, 1]))
        coord = coord / coord_sf  # scale coordinates to [0, 1]
        adata.obsm['spatial'] = coord

        adata.obs['batch'] = 1
        adata.obsm['coord'] = adata.obsm['spatial']
        adata.obs['X_um'] = adata.obsm['spatial'][:, 0]
        adata.obs['Y_um'] = adata.obsm['spatial'][:, 1]        

    num_slices = np.max(adata.obs['slice_index'])+1
    test_genes =  np.array(adata.var_names)
    x_dim = test_genes.size
    return adata, x_dim, num_slices

def load_remove_slice(dataset, split_type):
    if dataset == 1:
        if split_type == 'one_interpolation':
            remove_slice = [3]
        elif split_type == 'one_forecasting':
            remove_slice = [7]    
        elif split_type == 'two_interpolation':
            remove_slice = [3,4]
        elif split_type == 'two_interpolation_backward':
            remove_slice = [3,4]
        elif split_type == 'three_interpolation':
            remove_slice = [3,4,5]
        elif split_type == 'three_interpolation_backward':
            remove_slice = [3,4,5]
        elif split_type == 'two_forecasting':
            remove_slice = [6,7]    
        elif split_type == 'three_forecasting':
            remove_slice = [5,6,7]    
        elif split_type == '3d_multislice':
            remove_slice = []
    elif dataset == 2:
        if split_type == 'one_interpolation':
            remove_slice = [6]
        elif split_type == 'one_forecasting':
            remove_slice = [11]    
    elif dataset == 3:
        if split_type == 'one_interpolation':
            remove_slice = [2]
        elif split_type == 'one_forecasting':
            remove_slice = [3]
    elif dataset == 4:
        if split_type == 'one_interpolation':
            remove_slice = [6]
        elif split_type == 'one_forecasting':
            remove_slice = [12]    
    return remove_slice

def load_data_spCond(adata,  batch_size=128, threeD=False):
    '''
    Build DataLoaders of (expression, condition) from an AnnData object for VAE training.
    
    Parameters:
        dataset (str): dataset name
        adata (AnnData): input AnnData (.X and .obsm['spatial'])
        min_features (int): not used
        min_cells (int): not used
        batch_size (int): batch size

    Returns:
        adata (AnnData): input data
        train_loader (DataLoader): shuffled DataLoader
        test_loader (DataLoader): DataLoader without shuffling
    '''

    # expression X and coordinates coord
    X = adata.X
    if not isinstance(X, np.ndarray):
        X = X.toarray()
    X_tensor = torch.tensor(X, dtype=torch.float32)
    
    coord = adata.obsm['spatial'] # already scaled when loading the data
    # coord_sf =  max(max(coord[:, 0]), max(coord[:, 1]))
    # coord = coord / coord_sf  # scale coordinates to [0, 1]
    if threeD:
        z = adata.obs['slice'].astype(float).values.reshape(-1, 1)
        coord = np.hstack([coord, z])  # append the section index
        
    coord_tensor = torch.tensor(coord, dtype=torch.float32)

    # dataset
    dataset = TensorDataset(X_tensor, coord_tensor)

    # two DataLoaders: shuffled (train) and not shuffled (test)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    return adata, train_loader, test_loader, coord

def sliceSplitInd(data_name, split_type):
    if data_name == "dataset1":
        if split_type == "one_interpolation":
            train_slices = [0,  1,2, 4,5,6,7 ]
            test_slices = [3]
        if split_type == "one_interpolation_backward":
            train_slices = [0,  1,2,3, 5,6,7 ]
            test_slices = [4]
        elif split_type == "one_forecasting":
            train_slices = [0, 1, 2, 3, 4, 5,6]
            test_slices = [7] 
        elif split_type == "two_interpolation":
            train_slices = [0,  1,2, 5,6,7 ]
            test_slices = [3,4]
        elif split_type == "two_interpolation_backward":
            train_slices = [0,  1,2, 5,6,7 ]
            test_slices = [3,4]
        elif split_type == "three_interpolation":
            train_slices = [0,  1,2, 6,7 ]
            test_slices = [3,4,5]
        elif split_type == "three_interpolation_backward":
            train_slices = [0,  1,5, 6,7 ]
            test_slices = [2,3,4]
        elif split_type == "3d_multislice":
            train_slices = [0, 1,2,3,4,5, 6]
            test_slices = []
    elif data_name == "dataset2":
        if split_type == "one_interpolation":
            train_slices = [0,  1,2, 3, 4,5,7,8,9,10,11 ]
            test_slices = [6]
        elif split_type == "one_interpolation_backward":
            train_slices = [0, 1, 2, 3, 4,6,7,8,9,10,11 ]
            test_slices = [5]
        elif split_type == "one_forecasting":
            train_slices = [0,  1,2, 3, 4,5,6,7,8,9,10 ]
            test_slices = [11] 
    elif data_name == "dataset3" :
        if split_type == "one_interpolation":
            train_slices = [0,  1, 3]
            test_slices = [2]
        elif split_type == "one_interpolation_backward":
            train_slices = [0,  2, 3]
            test_slices = [1]
        elif split_type == "one_forecasting":
            train_slices = [0, 1,2]
            test_slices = [3]
    elif data_name == "dataset4":
        if split_type == "one_interpolation":
            train_slices = [0,  1,2, 3, 4,5,7,8,9,10,11,12]
            test_slices = [6]
        elif split_type == "one_interpolation_backward":
            train_slices = [0,  1,2, 3, 4,5,7,8,9,10,11,12]
            test_slices = [6]
        elif split_type == "one_forecasting":
            train_slices = [0,  1,2, 3, 4,5,6,7,8,9,10,11]
            test_slices = [12]
    return train_slices, test_slices

def splitBySpec(traj_data, train_slices, test_slices):
    '''
    Split timepoints into training and testing sets.
    '''
    train_data = [traj_data[t] for t in train_slices]
    test_data = [traj_data[t] for t in test_slices]
    return train_data, test_data

def get_vae_arguments(x_dim):
    n_genes = x_dim
    latent_enc_act = "relu"
    latent_dim = 128 #100(oldbest)#200
    enc_latent_list = None
    # enc_latent_list = [latent_dim, latent_dim] # DP forcast
    dec_latent_list = None
    # dec_latent_list = [latent_dim]
    pretrain_iters = 100 # 100(oldbest)
    pretrain_lr = 1e-3#4e-5#1e-3(oldbest)
    return n_genes,latent_enc_act,latent_dim,enc_latent_list,dec_latent_list,pretrain_iters,pretrain_lr

def get_diffOde_arguments(data_name, split_type = None):
    pretrain_iters = 200
    pretrain_lr = 1e-3
    latent_coeff = 1.0 
    epochs =  10
    iters = 100
    batch_size = 128 
    lr = 1e-3
    act_name = "relu"

    latent_dim = 128
    drift_latent_size = [128,128]
    enc_latent_list = None
    dec_latent_list = None
    if data_name == "dataset1":
        n_sim_cells = 19537
    elif data_name == "dataset2":
        n_sim_cells = 5423
    elif data_name == "dataset3":
        n_sim_cells = 1885
    elif data_name == "dataset4":
        n_sim_cells = 3481
    return pretrain_iters,pretrain_lr,latent_coeff,epochs,iters,batch_size,lr,act_name,n_sim_cells,latent_dim, drift_latent_size, enc_latent_list, dec_latent_list   

def get_3dSpatials(combined_adata, remove_slice=[0]):
    ann_data = combined_adata.copy()
    cell_slices = ann_data.obs["slice"]
    x_y = ann_data.obsm.get("spatial", None)
    z = ann_data.obs['slice'].astype(float).values.reshape(-1, 1)  # shape: (n_cells, 1)
    ann_data.obsm['coord'] = np.hstack([x_y, z])

    coord_norm =ann_data.obsm['coord'] 
    spatials = coord_norm

    unique_slices = np.sort(cell_slices.unique())
    spatials_list = [spatials[np.where(cell_slices == t)[0]] for t in unique_slices]
    
    keep_mask = ~cell_slices.isin(remove_slice).values
    spatials = coord_norm[keep_mask]
    return spatials ,spatials_list

def get_data_loader_oneV4SP(
                    data_ary:torch.Tensor, 
                    cond1: torch.Tensor,
                    cond2: torch.Tensor,
                    batch_size:int=512,
                    is_shuffle:bool=True,
                    ):
    
        dataset = TensorDataset(data_ary, cond1, cond2)
        # generator = torch.Generator(device='cpu')
        return DataLoader(
                dataset, batch_size=batch_size, shuffle=is_shuffle, drop_last=False ) 

def get_data_loader_oneV5SP(
                    data_ary:np.ndarray, 
                    cond1: np.ndarray,
                    cond2: np.ndarray,
                    batch_size:int=512,
                    is_shuffle:bool=True,
                    ):
    
        data_tensor = torch.from_numpy(data_ary.astype(np.float32))
        cond_tensor = torch.from_numpy(cond1.astype(np.float32))
        cond2_tensor = torch.from_numpy(cond2.astype(np.float32))
        dataset = TensorDataset(data_tensor, cond_tensor, cond2_tensor)
        generator = torch.Generator(device='cpu')
        return DataLoader(
                dataset, batch_size=batch_size, shuffle=is_shuffle, drop_last=False , generator=generator) #, generator=torch.Generator(device = 'cuda') 



    

