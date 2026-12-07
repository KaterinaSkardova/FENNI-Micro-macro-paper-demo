"""
Own export of the non-parametric lung model (MeshNN_2D) to .vtu:
    point data : displacement, |u|, wall thickness h, porosity
    cell data  : macro strain U - I (xx, xy, yy), homogenized energy density W_tilde
"""

import numpy
import torch
import meshio

from neurom.src.PDE_Library import Strain_full, get_lin_h_values
from lung_parametric import W_OCG, micro_homogenized_energy, stretch_minus_identity


def porosity_of_h(micro_data, h):
    """Porosity of the RVE for wall thickness(es) h: 1 - solid area / cell area (exact, via the mapping)."""
    h = torch.as_tensor(h, dtype=torch.float64).reshape(-1)
    t = ((h - micro_data["h_a"]) / (micro_data["h_b"] - micro_data["h_a"]))[None, :, None, None]
    F_phi = micro_data["Fa"][:, None] + t * (micro_data["Fb"] - micro_data["Fa"])[:, None]
    A_solid = (micro_data["w"][:, None] * torch.abs(torch.linalg.det(F_phi))).sum(0)
    return (1 - A_solid / micro_data["area_Y"]).numpy()


def _triangles(Mesh_object):
    """Connectivity as 0-based row indices of Mesh_object.Nodes.  CHECK the attribute name."""
    conn = numpy.array(Mesh_object.Connectivity, dtype=numpy.int64)
    if conn.shape[1] > 3:                       # keep the last three columns if ids/types are stored first
        conn = conn[:, -3:]
    ids = numpy.array(Mesh_object.Nodes)[:, 0].astype(numpy.int64)
    if conn.min() == 0 and conn.max() == len(ids) - 1:
        return conn
    id_to_row = {nid: k for k, nid in enumerate(ids)}
    return numpy.vectorize(id_to_row.__getitem__)(conn)


def _as_N2(u, N):
    """Bring a model output to shape [N, 2]."""
    u = u.detach()
    while u.dim() > 2:
        u = u[..., 0]
    if u.shape[0] == 2 and u.shape[1] == N:
        u = u.T
    return u.reshape(N, 2)


def export_lung_vtu(model, Mesh_object, filename, micro_ROM=None, micro_data=None,
                    micro_Mat=None, h_range=(0.05, 0.14), W_fn=W_OCG):
    tri = _triangles(Mesh_object)
    X = torch.tensor(numpy.array(Mesh_object.Nodes)[:, 1:3], dtype=torch.float64)
    N, M = X.shape[0], tri.shape[0]

    # ---------------- nodal displacement: evaluate each node in one element containing it ----------------
    node_elem = numpy.full(N, -1, dtype=numpy.int64)
    for e, (a, b, c) in enumerate(tri):
        for n in (a, b, c):
            if node_elem[n] < 0:
                node_elem[n] = e
    assert (node_elem >= 0).all(), "some nodes belong to no element"

    model.eval()
    u_nodes = _as_N2(model(X.clone().requires_grad_(True), torch.tensor(node_elem)), N).numpy()

    # ---------------- Gauss-point quantities (training mode: one value per element) ----------------
    model.train()
    u_raw, xg, detJ = model()
    cell_data = {}
    if xg.shape[0] == M:
        # consistency check: centroid value from the nodal export vs Gauss-point value of the model
        u_g = _as_N2(u_raw, M).numpy()
        u_centroid = u_nodes[tri].mean(axis=1)
        diff = numpy.abs(u_centroid - u_g).max() / max(numpy.abs(u_g).max(), 1e-30)
        print(f"check: relative difference nodal export vs Gauss values = {diff:.2e} (should be ~1e-12)")

        grad_u = Strain_full(u_raw, xg).reshape(M, 2, 2)
        I = torch.eye(2, dtype=grad_u.dtype)
        eps = stretch_minus_identity(I + grad_u).detach()
        cell_data["eps_xx"] = [eps[:, 0, 0].numpy()]
        cell_data["eps_xy"] = [eps[:, 0, 1].numpy()]
        cell_data["eps_yy"] = [eps[:, 1, 1].numpy()]

        if micro_ROM is not None and micro_data is not None and micro_Mat is not None:
            h_g = get_lin_h_values(xg.detach(), list(h_range)).reshape(-1)
            eps_states = torch.stack([eps[:, 0, 0], eps[:, 0, 1], eps[:, 1, 1]], -1)
            with torch.no_grad():
                W_t = micro_homogenized_energy(micro_ROM, micro_data, h_g, eps_states,
                                               W_fn, micro_Mat.lmbda, micro_Mat.mu)
            cell_data["energy_density"] = [W_t.numpy()]
    else:
        print(f"note: {xg.shape[0]} Gauss points for {M} elements -> cell data skipped")

    # ---------------- point data ----------------
    h_nodes = get_lin_h_values(X, list(h_range)).numpy()
    point_data = {
        "displacement": numpy.hstack([u_nodes, numpy.zeros((N, 1))]),
        "displacement_norm": numpy.linalg.norm(u_nodes, axis=1),
        "h": h_nodes,
    }
    if micro_data is not None:
        point_data["porosity"] = porosity_of_h(micro_data, h_nodes)

    points = numpy.hstack([X.numpy(), numpy.zeros((N, 1))])
    meshio.write(filename, meshio.Mesh(points=points, cells=[("triangle", tri)],
                                       point_data=point_data, cell_data=cell_data))
    print(f"written {filename}: point data {list(point_data)}, cell data {list(cell_data)}")
    print(f"max |u| = {point_data['displacement_norm'].max():.4e}")
