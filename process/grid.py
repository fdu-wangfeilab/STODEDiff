"""
Construction of the shared reference locations and mapping of each section to them
(Supplementary Section S2.2).

All sections are mapped to a common set of reference locations, so that corresponding
spatial locations across sections are identified by shared indices. Each section is mapped
independently by distance-thresholded nearest-neighbor assignment, and reference locations
without a match within the threshold are assigned zero vectors.

    Datasets 1-3: build_standard_slice (neighborhood merging of the pooled coordinates)
        Dataset 1      : threshold_scale = 3.7
        Datasets 2, 3  : threshold_scale = 0.7
    Dataset 4: standardize_and_merge_slices (regular grid, section S14 excluded beforehand)

Input: AnnData with obs['slice'] (section label) and obsm['spatial'] (coordinates).
For a genuinely unobserved section, the reference locations are constructed from the
observed sections only.
"""
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
from scipy.spatial import cKDTree, distance
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------- Datasets 1-3
def build_standard_slice(combined_adata, threshold_scale=0.7, verbose=True, flag=False, celltype=False):
    """
    Construct the reference locations by neighborhood merging and map all sections to them.

    The merging radius is threshold_scale times the minimum pairwise distance between
    locations in the first section. Coordinates of all sections are pooled; each unvisited
    location and its neighbors within the radius are merged into one reference location
    (their mean coordinate). Each reference location is then assigned the nearest location
    of every section if it lies within the radius (flag=False).

    Returns
    -------
    new_adata : AnnData of shape (n_sections * n_reference_locations, n_genes)
        obs['slice'] : section label
        obs['cell_id'] : reference location index
        obsm['spatial'] : reference coordinates (repeated for each section)
        uns['mapping'] : mapping between reference locations and original locations
    """
    # sections
    slices = combined_adata.obs['slice'].unique()
    adata_slices = [combined_adata[combined_adata.obs['slice'] == s].copy() for s in slices]

    # merging radius
    coords = adata_slices[0].obsm['spatial']
    dists = distance.pdist(coords)
    min_dist = np.min(dists[dists > 0])
    threshold = min_dist * threshold_scale
    if verbose:
        print(f"Merging radius: {threshold:.4f}")

    # reference locations
    all_coords = np.concatenate([a.obsm['spatial'] for a in adata_slices], axis=0)
    tree = cKDTree(all_coords)
    visited = np.zeros(all_coords.shape[0], dtype=bool)
    standard_coords = []

    for i, c in enumerate(all_coords):
        if not visited[i]:
            idx = tree.query_ball_point(c, threshold)
            cluster_center = all_coords[idx].mean(axis=0)
            standard_coords.append(cluster_center)
            visited[idx] = True

    standard_coords = np.array(standard_coords)
    n_stdcell = len(standard_coords)
    n_gene = combined_adata.n_vars
    if verbose:
        print(f"Number of reference locations: {n_stdcell}")

    # map each section to the reference locations
    all_X = []
    mappings = []
    all_Layer = []
    for s, adata in zip(slices, adata_slices):
        coords = adata.obsm['spatial']
        tree = cKDTree(coords)
        dist, idx = tree.query(standard_coords, k=1)

        X_proj = np.zeros((n_stdcell, n_gene))
        if flag == False:
            mask = dist < threshold
        else:
            mask = np.ones_like(dist, dtype=bool)
        X_dense = adata.X.toarray() if sp.issparse(adata.X) else adata.X

        X_proj[mask] = X_dense[idx[mask]]
        all_X.append(X_proj)
        if celltype:
            Layer_proj = np.array(['NA'] * n_stdcell, dtype=object)
            Layer_proj[mask] = adata.obs['celltype'].values[idx[mask]]
            all_Layer.append(Layer_proj)

        mapping_df = pd.DataFrame({
            "slice": s,
            "std_cell_id": np.arange(n_stdcell),
            "orig_cell_id": idx,
            "dist": dist,
            "valid": mask
        })
        mappings.append(mapping_df)

    X_final = np.concatenate(all_X, axis=0)
    if celltype:
        Layer_final = np.concatenate(all_Layer, axis=0)

    obs_list, spatial_list = [], []
    for s in slices:
        obs_tmp = pd.DataFrame({
            'slice': [s] * n_stdcell,
            'cell_id': np.arange(n_stdcell)
        })
        obs_list.append(obs_tmp)
        spatial_list.append(standard_coords.copy())

    obs = pd.concat(obs_list, ignore_index=True)
    spatial = np.concatenate(spatial_list, axis=0)

    new_adata = ad.AnnData(
        X=sp.csr_matrix(X_final),
        obs=obs,
        var=combined_adata.var.copy()
    )
    new_adata.obsm['spatial'] = spatial
    if celltype:
        new_adata.obs['celltype'] = Layer_final
    new_adata.uns["mapping"] = pd.concat(mappings, ignore_index=True)

    if verbose:
        print(f"new_adata.shape = {new_adata.shape}")
    return new_adata


def recover_slice_from_standard(new_adata, combined_adata, mapping_df, slice_name):
    """
    Map expression at the reference locations back to the original locations of a section.

    new_adata      : AnnData with expression at the reference locations of this section
    combined_adata : original multi-section AnnData
    mapping_df     : new_adata.uns['mapping'] from build_standard_slice
    slice_name     : section label
    """
    mapping = mapping_df[mapping_df["slice"] == slice_name]
    if mapping.empty:
        raise ValueError(f"No mapping found for section {slice_name}")

    orig_slice = combined_adata[combined_adata.obs['slice'] == slice_name]
    n_cell = orig_slice.n_obs
    n_gene = combined_adata.n_vars

    std_X = new_adata.X
    if sp.issparse(std_X):
        std_X = std_X.toarray()

    X_recover = np.zeros((n_cell, n_gene))
    for _, row in mapping.iterrows():
        std_id = int(row['std_cell_id'])
        orig_id = int(row['orig_cell_id'])
        X_recover[orig_id] = std_X[std_id]

    spatial = orig_slice.obsm['spatial']
    recovered_adata = ad.AnnData(
        X=sp.csr_matrix(X_recover),
        obs=orig_slice.obs.copy(),
        var=combined_adata.var.copy()
    )
    recovered_adata.obsm['spatial'] = spatial
    recovered_adata.obsm['coord'] = spatial
    return recovered_adata


# ---------------------------------------------------------------- Dataset 4
def create_standard_grid_from_slices(adata, grid_resolution=None):
    """
    Regular M x M grid over the coordinate range of all sections,
    with M = max(20, min(200, floor(0.5 * sqrt(N)))) and N the total number of locations.
    """
    all_coords = adata.obsm['spatial']
    if all_coords.shape[1] > 2:
        all_coords_2d = all_coords[:, :2]
    else:
        all_coords_2d = all_coords

    x_min, y_min = all_coords_2d.min(axis=0)
    x_max, y_max = all_coords_2d.max(axis=0)

    if grid_resolution is None:
        total_cells = len(all_coords_2d)
        grid_resolution = int(np.sqrt(total_cells) * 0.5)
        grid_resolution = max(20, min(grid_resolution, 200))

    x_coords = np.linspace(x_min, x_max, grid_resolution)
    y_coords = np.linspace(y_min, y_max, grid_resolution)
    xx, yy = np.meshgrid(x_coords, y_coords)
    standard_coords = np.column_stack([xx.ravel(), yy.ravel()])
    print(f"Regular grid: {grid_resolution} x {grid_resolution} = {len(standard_coords)} reference locations")
    return standard_coords, (x_coords, y_coords)


def calculate_optimal_distance_threshold(slice_coords, method='knn'):
    """Matching threshold: 1.5 times the mean nearest-neighbor distance within the section."""
    if len(slice_coords) <= 1:
        return 1.0

    if method == 'knn':
        tree = cKDTree(slice_coords)
        distances, _ = tree.query(slice_coords, k=2)
        if len(distances) > 1:
            avg_distance = np.mean(distances[:, 1])
            return avg_distance * 1.5
        else:
            return 1.0

    elif method == 'density':
        from scipy.spatial import ConvexHull
        try:
            hull = ConvexHull(slice_coords)
            area = hull.volume
            avg_distance = np.sqrt(area / len(slice_coords))
            return avg_distance * 2.0
        except Exception:
            ranges = slice_coords.max(axis=0) - slice_coords.min(axis=0)
            avg_range = np.mean(ranges)
            return avg_range / (len(slice_coords) ** 0.5)


def map_slice_to_standard(slice_adata, standard_coords, distance_threshold=None):
    """Assign each grid point the nearest location of the section within the threshold."""
    slice_coords = slice_adata.obsm['spatial']
    if slice_coords.shape[1] > 2:
        slice_coords = slice_coords[:, :2]

    if len(slice_coords) == 0:
        n_standard_spots = len(standard_coords)
        n_genes = slice_adata.X.shape[1]
        aligned_expression = np.zeros((n_standard_spots, n_genes))
        valid_mask = np.zeros(n_standard_spots, dtype=bool)
        return aligned_expression, valid_mask

    if distance_threshold is None:
        distance_threshold = calculate_optimal_distance_threshold(slice_coords)

    nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
    nn.fit(slice_coords)
    distances, indices = nn.kneighbors(standard_coords)
    distances = distances.flatten()
    indices = indices.flatten()

    n_standard_spots = len(standard_coords)
    n_genes = slice_adata.X.shape[1]
    if hasattr(slice_adata.X, 'toarray'):
        aligned_expression = np.zeros((n_standard_spots, n_genes))
    else:
        aligned_expression = np.zeros((n_standard_spots, n_genes), dtype=slice_adata.X.dtype)

    valid_mask = distances <= distance_threshold
    aligned_expression[valid_mask] = slice_adata.X[indices[valid_mask]]
    return aligned_expression, valid_mask


def standardize_and_merge_slices(adata, grid_resolution=None):
    """Map all sections to a regular grid and merge them into one AnnData."""
    slice_ids = adata.obs['slice'].unique()
    standard_coords, grid_info = create_standard_grid_from_slices(adata, grid_resolution)

    aligned_adatas = []
    hit_rates = []
    for i, slice_id in enumerate(slice_ids):
        slice_adata = adata[adata.obs['slice'] == slice_id].copy()
        aligned_expression, valid_mask = map_slice_to_standard(slice_adata, standard_coords)

        hit_rate = np.sum(valid_mask) / len(valid_mask) * 100
        hit_rates.append(hit_rate)
        print(f"Section {slice_id}: {slice_adata.n_obs} locations, matched grid points {hit_rate:.2f}%")

        aligned_adata = ad.AnnData(
            X=aligned_expression,
            obs=pd.DataFrame({
                'original_slice': slice_id,
                'aligned_slice_id': f"aligned_{i}",
                'is_mapped': valid_mask,
                'x_coord': standard_coords[:, 0],
                'y_coord': standard_coords[:, 1]
            }, index=[f"standard_spot_{i}_{j}" for j in range(len(standard_coords))]),
            obsm={'spatial': standard_coords.copy()},
            var=adata.var.copy()
        )
        aligned_adata.uns = adata.uns.copy()
        aligned_adatas.append(aligned_adata)

    merged_adata = ad.concat(aligned_adatas, label='slice_index', index_unique='-')
    merged_adata.obs['slice'] = merged_adata.obs['original_slice']
    merged_adata.obs['slice_id'] = merged_adata.obs['original_slice']
    merged_adata.obs['spot_id'] = merged_adata.obs_names
    merged_adata.obsm['spatial'] = np.vstack([a.obsm['spatial'] for a in aligned_adatas])
    return merged_adata, aligned_adatas, standard_coords, grid_info, hit_rates
