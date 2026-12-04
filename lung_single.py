"""
Non-parametric macro lung model: one HiDeNN model (MeshNN_2D) trained for a single pressure value p.

Same constitutive law and kinematics as the parametric version (lung_parametric.py):
    energy density at each macro Gauss point = homogenized energy of the micro NN-PGD,
    W_tilde(U_tilde - I, h(x)), and pressure applied as a Neumann condition with t = sign * p.

Typical use: reference solution for a given pressure, to compare with the parametric model.
"""

import meshio
import time

import numpy
import torch

from neurom.src.PDE_Library import Strain_full, get_lin_h_values
from lung_parametric import (W_OCG, precompute_micro_data, micro_homogenized_energy,
                             stretch_minus_identity, precompute_neumann_edges)


# =============================================================================
# 1. Neumann term for a single (non-parametric) model
# =============================================================================
def neumann_work(model, nd):
    """sum_edges sign * (n . mean(u on edge)) * |edge|  (scalar)."""
    xf = model.nodal_values.x_free
    yf = model.nodal_values.y_free
    xf = torch.stack(list(xf)).reshape(-1) if not torch.is_tensor(xf) else xf.reshape(-1)
    yf = torch.stack(list(yf)).reshape(-1) if not torch.is_tensor(yf) else yf.reshape(-1)
    un = nd["nx"] * 0.5 * (xf[nd["ia_x"]] + xf[nd["ib_x"]]) + nd["ny"] * 0.5 * (yf[nd["ia_y"]] + yf[nd["ib_y"]])
    return (nd["sign"] * un * nd["dx"]).sum()


# =============================================================================
# 2. Potential energy for one pressure value
# =============================================================================
def MacroEnergy_pressure_single(model, p, micro_ROM, micro_data, neumann_data,
                                lmbda_s, mu_s, h_range, W_fn=W_OCG, kinematics="finite"):
    u, xg, detJ = model()                                    # values at the macro Gauss points
    Nxg = xg.shape[0]
    grad_u = Strain_full(u, xg).reshape(Nxg, 2, 2)           # grad[i, j] = d u_i / d x_j
    detJ = torch.abs(detJ).reshape(Nxg)

    if kinematics == "finite":
        I = torch.eye(2, dtype=grad_u.dtype, device=grad_u.device)
        eps = stretch_minus_identity(I + grad_u)             # U - I
    else:
        eps = 0.5 * (grad_u + grad_u.transpose(-1, -2))       # small strain
    eps_states = torch.stack([eps[:, 0, 0], eps[:, 0, 1], eps[:, 1, 1]], -1)   # [Nxg, 3]

    h = get_lin_h_values(xg.detach(), h_range).reshape(Nxg)
    W_t = micro_homogenized_energy(micro_ROM, micro_data, h, eps_states, W_fn, lmbda_s, mu_s)   # [Nxg]

    E_int = (W_t * detJ).sum()
    E_ext = p * neumann_work(model, neumann_data)            # t = sign * p

    stats = {"min": eps_states.detach().min(0).values, "max": eps_states.detach().max(0).values,
                "eps": eps_states.detach()}
    return E_int + E_ext, stats

# =============================================================================
# 3. Training (stopping on the relative loss decrease, as in Training_2D_Integral)
# =============================================================================
# def Training_lung_single(model, micro_ROM, config, micro_Mat, h0, p,
#                          h_range=(0.05, 0.14), W_fn=W_OCG, kinematics="finite", optimizer_name="lbfgs"):
#     trn = config["training"]
#     n_max = trn["n_epochs"]
#     loss_decrease_c = trn["loss_decrease_c"]

#     micro_data = precompute_micro_data(micro_ROM, h0, h_range[0], h_range[1])
#     neumann_data = precompute_neumann_edges(model)
#     model.train()

#     params = [q for q in model.parameters() if q.requires_grad]
#     if optimizer_name == "lbfgs":
#         optimizer = torch.optim.LBFGS(params, line_search_fn="strong_wolfe")
#     else:
#         optimizer = torch.optim.Adam(params, lr=trn["learning_rate"])

#     info = {}

#     def closure():
#         optimizer.zero_grad()
#         loss, emax, emin = MacroEnergy_pressure_single(model, p, micro_ROM, micro_data, neumann_data,
#                                                        micro_Mat.lmbda, micro_Mat.mu, h_range, W_fn, kinematics)
#         loss.backward()
#         info["emax"], info["emin"] = emax, emin
    #     return loss

    # loss_vect, loss_old = [], None
    # t0 = time.time()
    # for epoch in range(n_max):
    #     loss = optimizer.step(closure) if optimizer_name == "lbfgs" else (closure(), optimizer.step())[0]
    #     L = loss.item()
    #     loss_vect.append(L)

    #     if epoch % 1 == 0:
    #         print(f"epoch {epoch}: loss = {L:.6e}, eps in [{info['emin']:.3f}, {info['emax']:.3f}]")
    #         if info["emax"] > 0.5 or info["emin"] < -0.05:
    #             print("   WARNING: macro strain outside the training range of the micro surrogate")

    #     if loss_old is not None:
    #         d_loss = 2 * abs(L - loss_old) / abs(L + loss_old)
    #         if d_loss < loss_decrease_c:
    #             print(f"epoch {epoch}: converged (relative loss decrease {d_loss:.2e})")
    #             break
    #     loss_old = L

    # print(f"Training time: {time.time() - t0:.1f} s, final loss = {loss_vect[-1]:.6e}")
    # model.training_recap = {"Loss_vect": loss_vect, "training_time": time.time() - t0}
    # return loss_vect

import copy

def Training_lung_single(model, micro_ROM, config, micro_config, micro_Mat, h0, p,
                         h_range=(0.05, 0.14), W_fn=W_OCG, kinematics="finite"):
    trn = config["training"]
    n_adam          = trn.get("n_epochs_adam", 1000)       # max Adam epochs
    adam_switch_c   = trn.get("adam_switch_c", 1e-4)       # switch to L-BFGS when Adam's relative decrease < this
    n_lbfgs         = trn.get("n_epochs_lbfgs", 200)       # max L-BFGS steps
    loss_decrease_c = trn["loss_decrease_c"]               # final convergence criterion (L-BFGS)

    micro_data   = precompute_micro_data(micro_ROM, h0, h_range[0], h_range[1])
    pressure_sign = int(config["training"]["pressure_sign"])
    neumann_data  = precompute_neumann_edges(model, pressure_sign)
    model.train()
    params = [q for q in model.parameters() if q.requires_grad]

    # training range of the micro surrogate: (eps_xx, eps_xy, eps_yy)
    mp = micro_config["parameters"]
    eps_lo = torch.tensor([mp["para_2_min"], mp["para_3_min"], mp["para_4_min"]], dtype=torch.float64)
    eps_hi = torch.tensor([mp["para_2_max"], mp["para_3_max"], mp["para_4_max"]], dtype=torch.float64)
    names = ["xx", "xy", "yy"]

    info = {}
    def energy():
        loss, stats = MacroEnergy_pressure_single(model, p, micro_ROM, micro_data, neumann_data,
                                                  micro_Mat.lmbda, micro_Mat.mu, h_range, W_fn, kinematics)
        info.update(stats)
        return loss

    def report(stage, epoch, L):
        rng = ", ".join(f"{n} [{info['min'][k]:.3f}, {info['max'][k]:.3f}]" for k, n in enumerate(names))
        print(f"[{stage}] epoch {epoch}: loss = {L:.8e}, eps: {rng}")
        out = (info["eps"] < eps_lo) | (info["eps"] > eps_hi)            # [Nxg, 3]
        if out.any():
            per_comp = ", ".join(f"{n}: {int(out[:, k].sum())}" for k, n in enumerate(names) if out[:, k].any())
            print(f"   WARNING: {int(out.any(-1).sum())} of {out.shape[0]} Gauss points outside the "
                  f"training range of the micro surrogate ({per_comp})")

    loss_vect = []
    t0 = time.time()

    # ------------------------------------------------------------------
    # Stage 1: Adam
    # ------------------------------------------------------------------
    optimizer = torch.optim.Adam(params, lr=trn["learning_rate"])
    loss_old = None
    for epoch in range(n_adam):
        optimizer.zero_grad()
        loss = energy()
        loss.backward()
        optimizer.step()
        L = loss.item()
        loss_vect.append(L)
        if epoch % 20 == 0:
            report("Adam", epoch, L)
        if loss_old is not None:
            d_loss = 2 * abs(L - loss_old) / abs(L + loss_old)
            if d_loss < adam_switch_c:
                report("Adam", epoch, L)
                print(f"   -> switching to L-BFGS (relative decrease {d_loss:.2e})")
                break
        loss_old = L
    t_adam = time.time() - t0

    # ------------------------------------------------------------------
    # Stage 2: L-BFGS
    # ------------------------------------------------------------------
    state_adam = copy.deepcopy(model.state_dict())
    loss_adam  = loss_vect[-1]

    optimizer = torch.optim.LBFGS(params, line_search_fn="strong_wolfe", max_iter=20, history_size=50)
    def closure():
        optimizer.zero_grad()
        loss = energy()
        loss.backward()
        return loss

    loss_old = loss_adam
    for epoch in range(n_lbfgs):
        L = optimizer.step(closure).item()
        if not numpy.isfinite(L):
            print(f"[L-BFGS] non-finite loss at step {epoch} -> reverting to the Adam solution")
            model.load_state_dict(state_adam)
            break
        loss_vect.append(L)
        report("L-BFGS", epoch, L)
        d_loss = 2 * abs(L - loss_old) / abs(L + loss_old)
        if d_loss < loss_decrease_c:
            print(f"   -> converged (relative decrease {d_loss:.2e})")
            break
        loss_old = L

    if loss_vect[-1] > loss_adam:
        print("[L-BFGS] final loss higher than after Adam -> reverting to the Adam solution")
        model.load_state_dict(state_adam)

    t_total = time.time() - t0
    print(f"Training time: {t_total:.1f} s (Adam {t_adam:.1f} s, L-BFGS {t_total - t_adam:.1f} s), "
          f"final loss = {min(loss_vect[-1], loss_adam):.8e}")
    model.training_recap = {"Loss_vect": loss_vect, "training_time": t_total, "n_adam": len(loss_vect)}
    return loss_vect


def porosity_of_h(micro_data, h):
    """Porosity of the RVE for wall thickness(es) h: 1 - solid area / cell area (exact, via the mapping)."""
    h = torch.as_tensor(h, dtype=torch.float64).reshape(-1)
    t = ((h - micro_data["h_a"]) / (micro_data["h_b"] - micro_data["h_a"]))[None, :, None, None]
    F_phi = micro_data["Fa"][:, None] + t * (micro_data["Fb"] - micro_data["Fa"])[:, None]   # [Nx, Nh, 2, 2]
    A_solid = (micro_data["w"][:, None] * torch.abs(torch.linalg.det(F_phi))).sum(0)          # [Nh]
    return (1 - A_solid / micro_data["area_Y"]).numpy()

def add_porosity_to_vtk(vtk_in, vtk_out, micro_data, h_range=(0.05, 0.14)):
    """Read the exported file, add wall thickness h and porosity as point data, write .vtu."""
    m = meshio.read(vtk_in)
    pts = torch.tensor(m.points[:, :2], dtype=torch.float64)
    h = get_lin_h_values(pts, list(h_range)).numpy()                 # same field as in training
    m.point_data["h"] = h
    m.point_data["porosity"] = porosity_of_h(micro_data, h)
    if "displacement" in m.point_data:                               # CHECK: name used by ExportFinalResult_VTK
        u = m.point_data["displacement"]
        m.point_data["displacement_norm"] = numpy.linalg.norm(u[:, :2], axis=1)
    meshio.write(vtk_out, m)
    print(f"written {vtk_out}: fields {list(m.point_data.keys())}")