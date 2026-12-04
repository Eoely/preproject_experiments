"""Loads fsaverage meshes and their geodesic distances."""
import gdist
import numpy as np
from nilearn import datasets, surface


def load_fsaverage(mesh, which="pial"):
    """Left pial or white surface of fsaverage3, 4, 5 or 6, as (coordinates in mm, triangles)."""
    return surface.load_surf_mesh(datasets.fetch_surf_fsaverage(mesh)[f"{which}_left"])


def geodesic_distances(coordinates, triangles):
    """Distances in mm between every pair of vertices, measured along the surface."""
    return gdist.local_gdist_matrix(coordinates.astype(np.float64), triangles.astype(np.int32)).toarray()
