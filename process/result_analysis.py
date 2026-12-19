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


        

def plot_spatial_embedding(adata, pred_data, spatial_key,show_gene,filter=False, save_path=None):
    adata1_coord = adata.copy()

    X_interp = pred_data

    if filter:
        h = 99.8
        l = 1
        X_interp[X_interp > np.percentile(X_interp,h)] = np.percentile(X_interp,h)
        X_interp[X_interp < np.percentile(X_interp,l)] = np.percentile(X_interp,l)

    adata1_coord.X = X_interp
    sc.set_figure_params(dpi=80, figsize=(3, 3))
    # visualize the interpolation results
    sc.pl.embedding(adata1_coord, basis=spatial_key, color=show_gene, show=False)
    plt.savefig(save_path, bbox_inches='tight')  # output path


# plot ode_latent and vae_latent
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





        
    #     # tmp_adata2 = get_N_clusters(cpy_x, 23, 'leiden')
    #     # tmp_adata2.obs['class'] = adata_spatial2.obs['subclass_label']
        

    def compute_all(self):
        raw = self.raw_count
        impute = self.impute_count
        prefix = self.prefix
        Pearson_gene = self.PCC(raw, impute)
        Spearman_gene = self.SPCC(raw, impute)
        Cosine_gene = self.COS(raw, impute)

        Pearson_cell = self.PCC(raw.T, impute.T)
        Spearman_cell = self.SPCC(raw.T, impute.T)
        Cosine_cell = self.COS(raw.T, impute.T)


        result_gene = pd.concat([Spearman_gene, Pearson_gene, Cosine_gene], axis=0)
        result_gene.T.to_csv(prefix + "_gene_Metrics.txt", sep='\t', header=1, index=1)

        result_cell = pd.concat([Spearman_cell, Pearson_cell, Cosine_cell], axis=0)
        result_cell.T.to_csv(prefix + "_cell_Metrics.txt", sep='\t', header=1, index=1)

        return result_gene


import seaborn as sns
import os

def CalDataMetric(Data, outdir, data_spatial_array, test_genes, PATH):
    print ('We are calculating the : ' + Data + '\n')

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
            print (impute_count_file)
            CM = CalculateMeteics(data_spatial_array, test_genes, impute_count_file = impute_count_file, prefix = prefix, metric = metric)
            CM.compute_all()

            # median
            median = []
            for j in ['_gene','_cell']:
                tmp = pd.read_csv(prefix + j + '_Metrics.txt', sep='\t', index_col=0)
                for m in metric:
                    median.append(np.nanmedian(tmp[m]))
            median = pd.DataFrame([median], columns=metrics)
            medians = pd.concat([medians, median], axis=0)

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

    sc.tl.rank_genes_groups(data_spatial_array, groupby='leiden', method='wilcoxon') # differential expression
    sc.pl.rank_genes_groups(data_spatial_array, n_genes=20, sharey=False)

    marker_df = sc.get.rank_genes_groups_df(data_spatial_array, group=None)
    # top_n genes of each group
    top_markers = marker_df.groupby("group").head(top_n)["names"].unique().tolist()
    
    print(f"{len(top_markers)} marker genes found")


    # read the txt file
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