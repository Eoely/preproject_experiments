"""Input files for the MSM experiment, and resampling maps between spheres."""
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
SURVEY = HERE.parents[1] / "cross-species-brain-data" / "data"  # downloaded by that repo's fetch.py
DOWNLOADS = HERE / "downloads"

_EICHERT = ("https://raw.githubusercontent.com/elifesciences-publications/project_msm/"
            "f9f8cee0c5207c57a80ef0b395a5d17bc6b52b1a/project_msm_figures/")
URLS = {
    # Eichert et al. 2020: the sphere every registration ran on, their human inputs, and their surfaces for display
    "human_20k.L.sphere.surf.gii": _EICHERT + "MSMstuff/meshes/human_20k.L.sphere.surf.gii",
    "human.L.myelin.avg_1.func.gii": _EICHERT + "MSMstuff/myelin/human.L.myelin.avg_1.func.gii",
    "h_landmarks_L.func.gii": _EICHERT + "MSMstuff/chimp/h_landmarks_L.func.gii",
    "Q1-Q6_R440.L.inflated.20k_fs_LR_anatresampled.surf.gii":
        _EICHERT + "MSMstuff/meshes/Q1-Q6_R440.L.inflated.20k_fs_LR_anatresampled.surf.gii",
    "MacaqueOxford5.L.inflated.20k_fs_LR_res.surf.gii": _EICHERT + "MSMstuff/chimp/MacaqueOxford5.L.inflated.20k_fs_LR_res.surf.gii",
    # their macaque myelin map moved to human space, through the chimpanzee
    "mh_refined_L.transformed_and_reprojected.func.gii":
        _EICHERT + "MSMstuff/MSM_3_species/mh_refined_L.transformed_and_reprojected.func.gii",
    # group tract maps, 7 per file in the order AF, CST, IFO, ILF, MDLF, SLF3, VOF: human, macaque, and macaque
    # moved to human space by their registration through the chimpanzee
    "h_tract_set_L.func.gii": _EICHERT + "tractography_data/tractography/human/group/surf/h_tract_set_L.func.gii",
    "m_tract_set_L.func.gii": _EICHERT + "tractography_data/tractography/macaque/group/surf/m_tract_set_L.func.gii",
    "m_tract_warped_set_L.func.gii":
        _EICHERT + "tractography_data/tractography/macaque/group/surf/m_tract_warped_set_L.func.gii",
    "fsLR_32k_L.sphere.surf.gii": "https://templateflow.s3.amazonaws.com/tpl-fsLR/tpl-fsLR_hemi-L_den-32k_sphere.surf.gii",
    # Neuromaps-PRIME (OSF project nmxfh)
    "Yerkes19_32k_L.sphere.surf.gii": "https://osf.io/download/2rvmn/",
    "Yerkes19_32k_L_Julich.label.gii": "https://osf.io/download/6a8f50174012993bc0e3a12f/",
}


def fetch(name):
    """Path to a file in URLS, downloaded the first time it is asked for."""
    path = DOWNLOADS / name
    if not path.exists():
        DOWNLOADS.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URLS[name], path)
    return path


def load_surface(path):
    """(coordinates, triangles) of a .surf.gii."""
    arrays = nib.load(path).darrays
    return arrays[0].data.astype(float), arrays[1].data


def load_metric(path):
    """Values of a .func.gii or .shape.gii: shape (n,) for one map, (n, maps) for several."""
    values = np.stack([a.data for a in nib.load(path).darrays], 1)
    return values[:, 0] if values.shape[1] == 1 else values


def save_metric(path, values, names=None):
    """Writes (n,) or (n, maps) values as a left-hemisphere .func.gii, one data array per map."""
    values = np.asarray(values, dtype=np.float32).reshape(len(values), -1)
    names = names or [f"#{i + 1}" for i in range(values.shape[1])]
    img = nib.gifti.GiftiImage(meta=nib.gifti.GiftiMetaData({"AnatomicalStructurePrimary": "CortexLeft"}))
    for column, name in zip(values.T, names):
        img.add_gifti_data_array(nib.gifti.GiftiDataArray(np.ascontiguousarray(column), intent="NIFTI_INTENT_NONE",
                                                          meta=nib.gifti.GiftiMetaData({"Name": name})))
    nib.save(img, path)


def _unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def barycentric_resample(values, source_sphere, source_triangles, target_sphere, candidates=32):
    """Moves values from the source sphere's vertices to the target sphere's, like wb_command's BARYCENTRIC.

    Each target vertex takes the values of the source triangle its direction passes through, weighted by its
    barycentric coordinates in that triangle. The spheres may have different radii. The triangle is searched for
    among the `candidates` nearest triangle centres; a registered sphere's stretched triangles need more than an
    undistorted sphere's (8 missed 14 vertices of the mh_ref registration in e2).
    """
    source, target = _unit(source_sphere), _unit(target_sphere)
    _, nearby = cKDTree(source[source_triangles].mean(1)).query(target, k=candidates)
    corners = source[source_triangles[nearby]]  # (target vertex, candidate, corner, xyz)
    # Solving corners.T @ w = target direction gives w >= 0 exactly when the direction passes through the triangle
    w = np.linalg.solve(corners.transpose(0, 1, 3, 2), np.broadcast_to(target[:, None, :, None], (*nearby.shape, 3, 1)))[..., 0]
    best = w.min(2).argmax(1)
    rows = np.arange(len(target))
    w, triangles = w[rows, best], source_triangles[nearby[rows, best]]
    assert w.min() > -1e-6, "a target vertex fell outside every candidate triangle; raise candidates"
    w /= w.sum(1, keepdims=True)
    return np.einsum("tc,tc...->t...", w, np.asarray(values)[triangles])


def nearest_vertex(source_sphere, target_sphere):
    """For each target vertex, the index of the source vertex in the closest direction. Used for labels."""
    return cKDTree(_unit(source_sphere)).query(_unit(target_sphere))[1]
