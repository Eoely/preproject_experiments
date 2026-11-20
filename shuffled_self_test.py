"""Aligns fsaverage3 with a shuffled copy of itself, using geometry only.

    python shuffled_self_test.py

The target is the same mesh with its vertices in random order, so the right answer is known
and nothing can leak through the indices: source vertex i belongs on target vertex position[i].
"""
import time

import numpy as np
from fugw.mappings import FUGW

from mesh import geodesic_distances, load_fsaverage

MESH = "fsaverage3"
SEED = 0
# Geometry only, as in the alpha = 1 rows of Fig. 4 in Thual et al. (2022).
ALPHA, RHO, EPS = 1.0, 1.0, 1e-5
FAR_MM = 10


def main():
    coordinates, triangles = load_fsaverage(MESH)
    n = len(coordinates)

    order = np.random.default_rng(SEED).permutation(n)  # target vertex j is source vertex order[j]
    position = np.argsort(order)
    source_distances = geodesic_distances(coordinates, triangles)
    target_distances = geodesic_distances(coordinates[order], position[triangles])
    assert np.allclose(target_distances[np.ix_(position, position)], source_distances), "shuffle changed the mesh"

    features = np.zeros((1, n))  # fugw needs features even though alpha = 1 ignores them
    mapping = FUGW(alpha=ALPHA, rho=RHO, eps=EPS)
    start = time.perf_counter()
    mapping.fit(
        features,
        features,
        source_geometry=source_distances / source_distances.max(),
        target_geometry=target_distances / target_distances.max(),
        solver="sinkhorn",
        solver_params={"nits_bcd": 10, "nits_uot": 400},  # the paper's settings
    )
    seconds = time.perf_counter() - start
    plan = mapping.pi.numpy()

    mass = plan.sum(axis=1)
    rows = plan / mass[:, None]
    to_truth = target_distances[position]  # row i: distance from i's true target vertex to each target vertex
    displacement = (rows * to_truth).sum(axis=1)
    spread = ((rows @ target_distances) * rows).sum(axis=1)
    far = plan[to_truth > FAR_MM].sum() / plan.sum()
    total = mapping.loss["total"]
    change = abs(total[-1] - total[-2]) / total[-2]

    print(f"{MESH}: {n} vertices, alpha {ALPHA}, rho {RHO}, eps {EPS}, fit in {seconds:.1f} s\n")
    print("Source  True target  Top matches (target: share of the row, distance from the true target)")
    for i in range(5):
        top = np.argsort(rows[i])[::-1][:3]
        matches = ", ".join(f"{j}: {rows[i, j]:.0%} {to_truth[i, j]:.0f} mm" for j in top)
        print(f"{i:6d}  {position[i]:11d}  {matches}")

    print(f"\nTransported mass per vertex: mean {mass.mean() * n:.1%}, min {mass.min() * n:.1%}")
    print(f"Largest entry of each row on the true vertex: {np.mean(rows.argmax(axis=1) == position):.1%}")
    print(f"Displacement: mean {displacement.mean():.2f} mm, max {displacement.max():.1f} mm")
    print(f"Spread: mean {spread.mean():.2f} mm")
    print(f"Mass more than {FAR_MM} mm from the true vertex: {far:.2%}")
    print(f"Total loss changed {change:.1%} over the last BCD step")


if __name__ == "__main__":
    main()
