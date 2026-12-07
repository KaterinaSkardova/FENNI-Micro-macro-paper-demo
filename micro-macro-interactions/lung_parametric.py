"""
Parametric macro lung model: u(x, p) = sum_i u_i(x) lambda_i(p), p = applied pressure (Neumann).

Constitutive law at each macro Gauss point = homogenized energy of the trained micro NN-PGD:
    W_tilde(eps_tilde, h) = 1/|Y| int_{Omega_R} W(F_micro) J_phi dOmega_R
with eps_tilde = U_tilde - I (right stretch of the macro F minus identity, as used to train the micro model).

Loss (averaged over a random subset of pressure samples every n_switch epochs):
    L = mean_k [ int_Omega W_tilde(eps_tilde(x, p_k), h(x)) dOmega + t(p_k) int_Gamma n . u(x, p_k) dS ]
with the same sign convention for the Neumann term as Training_2D_Integral (t = sign * p).

Requires from the NeuROM library: NeuROM model with Space_modes[m]() -> (u_m, xg, detJ),
Para_modes[m][0](p) -> lambda_m(p), AddMode(), AddMode2Optimizer(), UnfreezeTruncated(),
and, on the space modes, the Neumann edge data used in Training_2D_Integral
(relation_BC_edges, relation_BC_values, relation_BC_normal_vectors, nodal_values, mapping_free_x/y, coordinates_all).
"""

import math
import time

import numpy
import torch

import copy


from neurom.src.PDE_Library import Strain_full, Hexa_mapping, get_lin_h_values


# =============================================================================
# 0. Micro constitutive law (same energies as used to train the micro model)
# =============================================================================
def safe_log(J, j_eps=1e-2):
    d = J - j_eps
    ext = math.log(j_eps) + d / j_eps - d**2 / (2 * j_eps**2)
    return torch.where(J > j_eps, torch.log(torch.clamp(J, min=j_eps)), ext)


def W_linear(F, lmbda, mu):
    I = torch.eye(2, dtype=F.dtype, device=F.device)
    eps = 0.5 * ((F - I) + (F - I).transpose(-1, -2))
    tr = eps[..., 0, 0] + eps[..., 1, 1]
    return 0.5 * lmbda * tr**2 + mu * (eps * eps).sum((-1, -2))


def W_OCG(F, lmbda, mu):
    J = torch.linalg.det(F)
    trC = (F * F).sum((-1, -2))
    lJ = safe_log(J)
    return 0.5 * mu * (trC - 2 - 2 * lJ) + 0.25 * lmbda * (J**2 - 1 - 2 * lJ)


# =============================================================================
# 1. Precomputation of the micro data (done once; micro model is frozen)
# =============================================================================
def precompute_micro_data(micro_ROM, h0, h_a, h_b):
    """
    Spatial-mode gradients, quadrature weights and the geometric mapping of the micro model.
    The mapping X = X_end + (h/h0)(X_R - X_end) is affine in h, so F_phi(h) is exactly
    interpolated from its values at h_a and h_b.
    """
    for p in micro_ROM.parameters():
        p.requires_grad_(False)
    micro_ROM.train()                                   # Space_modes() -> values at Gauss points

    Nm = micro_ROM.n_modes_truncated
    grads = []
    for m in range(Nm):
        u_m, xg, detJ = micro_ROM.Space_modes[m]()
        grads.append(Strain_full(u_m, xg).detach())     # [Nx, 4]
    Nx = grads[0].shape[0]
    g = torch.stack(grads, dim=1).reshape(Nx, Nm, 2, 2)  # grad[i, j] = d u_i / d x_j
    w = torch.abs(detJ).reshape(Nx).detach()

    mesh = micro_ROM.Space_modes[0].mesh
    xg0 = xg.detach().clone().requires_grad_(True)
    _, Fa, _, _ = Hexa_mapping(mesh, xg0, h0, h_a)
    _, Fb, _, _ = Hexa_mapping(mesh, xg0, h0, h_b)
    dtype = g.dtype
    Fa = torch.stack([torch.as_tensor(f, dtype=dtype) for f in Fa])   # [Nx, 2, 2]
    Fb = torch.stack([torch.as_tensor(f, dtype=dtype) for f in Fb])

    xy = torch.as_tensor(mesh.Nodes, dtype=dtype)[:, 1:3]
    area_Y = (xy[:, 0].max() - xy[:, 0].min()) * (xy[:, 1].max() - xy[:, 1].min())

    return dict(g=g, w=w, Fa=Fa, Fb=Fb, h_a=h_a, h_b=h_b, area_Y=area_Y, Nm=Nm)


def micro_homogenized_energy(micro_ROM, micro_data, h_states, eps_states, W_fn, lmbda_s, mu_s):
    """
    Homogenized energy per unit cell area for a batch of states.
    h_states   : [S]      wall thickness at each state
    eps_states : [S, 3]   (eps_xx, eps_xy, eps_yy) -- gradients flow back to the macro model
    returns    : [S]
    """
    d = micro_data
    S = h_states.shape[0]
    Nm = d["Nm"]

    lam = torch.stack([
        micro_ROM.Para_modes[m][0](h_states[:, None]).reshape(S)
        * micro_ROM.Para_modes[m][1](eps_states[:, 0:1]).reshape(S)
        * micro_ROM.Para_modes[m][2](eps_states[:, 1:2]).reshape(S)
        * micro_ROM.Para_modes[m][3](eps_states[:, 2:3]).reshape(S)
        for m in range(Nm)])                                               # [Nm, S]
    grad_U = torch.einsum("xmij,ms->xsij", d["g"], lam)                     # [Nx, S, 2, 2]

    t = ((h_states - d["h_a"]) / (d["h_b"] - d["h_a"]))[None, :, None, None]
    F_phi = d["Fa"][:, None] + t * (d["Fb"] - d["Fa"])[:, None]            # [Nx, S, 2, 2]
    J_phi = torch.abs(torch.linalg.det(F_phi))                              # [Nx, S]
    grad_U = grad_U @ torch.linalg.inv(F_phi)

    I = torch.eye(2, dtype=eps_states.dtype, device=eps_states.device)
    E_mac = torch.stack([torch.stack([eps_states[:, 0], eps_states[:, 1]], -1),
                         torch.stack([eps_states[:, 1], eps_states[:, 2]], -1)], -2)   # [S, 2, 2]
    F = grad_U + (I + E_mac)[None]

    W = W_fn(F, lmbda_s, mu_s)                                              # [Nx, S]
    return (W * d["w"][:, None] * J_phi).sum(0) / d["area_Y"]               # [S]


# =============================================================================
# 2. Macro kinematics: eps_tilde = U - I (right stretch), closed form in 2D
# =============================================================================
def stretch_minus_identity(F):
    """F [..., 2, 2] -> (U - I) [..., 2, 2], with U = (C + sqrt(det C) I) / sqrt(tr C + 2 sqrt(det C))."""
    C = F.transpose(-1, -2) @ F
    s = torch.sqrt(torch.linalg.det(C))
    trC = C[..., 0, 0] + C[..., 1, 1]
    I = torch.eye(2, dtype=F.dtype, device=F.device)
    U = (C + s[..., None, None] * I) / torch.sqrt(trC + 2 * s)[..., None, None]
    return U - I


# =============================================================================
# 3. Neumann (pressure) term, per space mode
# =============================================================================
def precompute_neumann_edges(space_mode, pressure_sign):
    """
    Index arrays of the pressure edges, each edge counted once.

    space_mode    : MeshNN_2D (non-parametric model) or model.Space_modes[0] (parametric model)
    pressure_sign : +1 or -1, sign convention of the pressure (from the config).
                    It is NOT read from the model, since the stored BC values can be
                    zeroed (NeuROM: SetBCs([0]*...)) or duplicated.
    """
    ia_x, ib_x, ia_y, ib_y, nx, ny, dx = [], [], [], [], [], [], []
    seen = set()
    for i, edges in enumerate(space_mode.relation_BC_edges):
        if len(space_mode.relation_BC_values[i]) != 1:          # pressure entries only (scalar value)
            continue
        for edge, n in zip(edges, space_mode.relation_BC_normal_vectors[i]):
            a, b = int(edge[0]), int(edge[1])
            key = (min(a, b), max(a, b))
            if key in seen:                                      # skip duplicated edges
                continue
            seen.add(key)
            ia_x.append(int(space_mode.mapping_free_x[a - 1])); ib_x.append(int(space_mode.mapping_free_x[b - 1]))
            ia_y.append(int(space_mode.mapping_free_y[a - 1])); ib_y.append(int(space_mode.mapping_free_y[b - 1]))
            nx.append(float(n[0])); ny.append(float(n[1]))
            dx.append(float(torch.norm(space_mode.coordinates_all[b - 1] - space_mode.coordinates_all[a - 1])))

    print(f"Neumann data: {len(dx)} unique pressure edges, total length {sum(dx):.4e}, "
          f"sign {int(pressure_sign):+d}")

    T = lambda v, dt: torch.tensor(v, dtype=dt)
    return dict(ia_x=T(ia_x, torch.long), ib_x=T(ib_x, torch.long),
                ia_y=T(ia_y, torch.long), ib_y=T(ib_y, torch.long),
                nx=T(nx, torch.float64), ny=T(ny, torch.float64),
                sign=torch.full((len(dx),), float(pressure_sign), dtype=torch.float64),
                dx=T(dx, torch.float64))

def neumann_work_per_mode(model, nd):
    """B_m = sum_edges sign * (n . mean(u_m on edge)) * |edge|, for each mode m -> [Nm]."""
    B = []
    for m in range(model.n_modes_truncated):
        sm = model.Space_modes[m]
        xf = sm.nodal_values.x_free
        yf = sm.nodal_values.y_free
        xf = torch.stack(list(xf)).reshape(-1) if not torch.is_tensor(xf) else xf.reshape(-1)
        yf = torch.stack(list(yf)).reshape(-1) if not torch.is_tensor(yf) else yf.reshape(-1)
        un = nd["nx"] * 0.5 * (xf[nd["ia_x"]] + xf[nd["ib_x"]]) + nd["ny"] * 0.5 * (yf[nd["ia_y"]] + yf[nd["ib_y"]])
        B.append((nd["sign"] * un * nd["dx"]).sum())
    return torch.stack(B)


# =============================================================================
# 4. Parametric macro loss
# =============================================================================
def MacroEnergy_pressure_para(model, p_samples, micro_ROM, micro_data, neumann_data,
                              lmbda_s, mu_s, h_range, W_fn=W_OCG, kinematics="finite", weights=None):
    """
    p_samples : [Np] pressure values
    returns loss (scalar), and the max/min macro strain for monitoring
    """
    Nm = model.n_modes_truncated
    Np = p_samples.shape[0]

    grads = []
    for m in range(Nm):
        u_m, xg, detJ = model.Space_modes[m]()
        grads.append(Strain_full(u_m, xg))                                   # [Nxg, 4]
    Nxg = grads[0].shape[0]
    G = torch.stack(grads, dim=1).reshape(Nxg, Nm, 2, 2)
    detJ = torch.abs(detJ).reshape(Nxg)

    lam = torch.stack([model.Para_modes[m][0](p_samples[:, None]).reshape(Np) for m in range(Nm)])  # [Nm, Np]
    grad_u = torch.einsum("xmij,mp->xpij", G, lam)                           # [Nxg, Np, 2, 2]

    if kinematics == "finite":
        I = torch.eye(2, dtype=grad_u.dtype, device=grad_u.device)
        eps = stretch_minus_identity(I + grad_u)                            # U - I
    else:
        eps = 0.5 * (grad_u + grad_u.transpose(-1, -2))                      # small strain
    eps_states = torch.stack([eps[..., 0, 0], eps[..., 0, 1], eps[..., 1, 1]], -1).reshape(-1, 3)

    h = get_lin_h_values(xg.detach(), h_range).reshape(Nxg)
    h_states = h[:, None].expand(Nxg, Np).reshape(-1)

    W_t = micro_homogenized_energy(micro_ROM, micro_data, h_states, eps_states, W_fn, lmbda_s, mu_s)
    E_int = (W_t.reshape(Nxg, Np) * detJ[:, None]).sum(0)                    # [Np]

    B = neumann_work_per_mode(model, neumann_data)                           # [Nm]
    E_ext = p_samples * (B[:, None] * lam).sum(0)                            # [Np], t = sign * p

    E_tot = E_int + E_ext                                                  # [Np]
    loss = (weights * E_tot).sum() if weights is not None else E_tot.mean()


    eps_all = eps_states.detach().reshape(Nxg, Np, 3)
    stats = {"min": eps_all.reshape(-1, 3).min(0).values,
             "max": eps_all.reshape(-1, 3).max(0).values,
             "eps": eps_all}                                   # [Nxg, Np, 3]
    return loss, stats


def pressure_gauss_points(p_min, p_max, n_nodes, n_gauss=2):
    """Gauss-Legendre points and weights on each element of the pressure mesh (n_nodes nodes)."""
    nodes = torch.linspace(p_min, p_max, n_nodes, dtype=torch.float64)
    xi, wi = numpy.polynomial.legendre.leggauss(n_gauss)
    xi = torch.tensor((xi + 1) / 2, dtype=torch.float64)
    wi = torch.tensor(wi / 2, dtype=torch.float64)
    width = nodes[1:] - nodes[:-1]
    p = (nodes[:-1, None] + width[:, None] * xi).reshape(-1)
    w = (width[:, None] * wi).reshape(-1)
    return p, w / w.sum() 


# # =============================================================================
# # 5. Training loop: static Gauss sampling of the pressure + greedy mode addition
# #    (same strategy as the non-stochastic Training_NeuROM)
# # =============================================================================
# def Training_lung_pressure(model, micro_ROM, config, micro_config, micro_Mat, h0,
#                            h_range=(0.05, 0.14), W_fn=W_OCG, kinematics="finite"):
#     prm = config["parameters"]
#     trn = config["training"]

#     # static pressure samples: Gauss-Legendre points on each element of the pressure mesh
#     p_samples, p_weights = pressure_gauss_points(prm["para_1_min"], prm["para_1_max"],
#                                                  prm["N_para_1"], trn.get("n_gauss_pressure", 2))
#     print(f"static pressure samples ({p_samples.shape[0]}): {numpy.round(p_samples.numpy(), 4)}")

#     n_max             = trn["n_epochs"]
#     loss_decrease_c   = trn["loss_decrease_c"]          # stagnation threshold on the relative loss decrease
#     loss_counter_max  = trn.get("loss_counter_max", 100)
#     stagnation_max    = 5
#     multi_mode        = trn.get("multi_mode_training", True)

#     micro_data   = precompute_micro_data(micro_ROM, h0, h_range[0], h_range[1])
#     neumann_data = precompute_neumann_edges(model.Space_modes[0])

#     optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=trn["learning_rate"])

#     stagnancy_counter     = 0        # consecutive epochs with |relative decrease| < loss_decrease_c
#     loss_counter          = 0        # consecutive epochs without a new minimum
#     usefulness            = 0        # consecutive epochs with decreasing loss since last mode
#     flag_mode_useful      = True     # the last added mode helped the convergence
#     flag_added_mode       = False
#     addition_epoch        = None
#     loss_old, loss_min    = None, float("inf")
#     loss_vect, mode_vect, decrease_vect = [], [], []
#     t0 = time.time()

#     # training range of the micro surrogate: (eps_xx, eps_xy, eps_yy)
#     mp = micro_config["parameters"]
#     eps_lo = torch.tensor([mp["para_2_min"], mp["para_3_min"], mp["para_4_min"]], dtype=torch.float64)
#     eps_hi = torch.tensor([mp["para_2_max"], mp["para_3_max"], mp["para_4_max"]], dtype=torch.float64)
#     names = ["xx", "xy", "yy"]

#     def report(epoch, L, stats, n_modes, extra=""):
#         rng = ", ".join(f"{n} [{stats['min'][k]:.3f}, {stats['max'][k]:.3f}]" for k, n in enumerate(names))
#         print(f"epoch {epoch}: loss = {L:.6e}, modes = {n_modes}, eps: {rng}{extra}")
#         out = (stats["eps"] < eps_lo) | (stats["eps"] > eps_hi)          # [Nxg, Np, 3]
#         if out.any():
#             n_pts = int(out.any(-1).any(-1).sum())                        # Gauss points affected (any pressure)
#             per_comp = ", ".join(f"{n}: {int(out[..., k].any(-1).sum())}"
#                                  for k, n in enumerate(names) if out[..., k].any())
#             per_p = out.any(-1).any(0)                                    # [Np]: pressures causing excursions
#             p_bad = ", ".join(f"{p:.4f}" for p, b in zip(p_samples.tolist(), per_p.tolist()) if b)
#             print(f"   WARNING: {n_pts} of {out.shape[0]} Gauss points outside the training range "
#                   f"of the micro surrogate ({per_comp}") #; pressures: {p_bad}")
            

#     epoch = 0
#     while epoch < n_max and loss_counter < loss_counter_max:

#         # stop: stagnation that adding a mode did not (or cannot) resolve
#         if stagnancy_counter > stagnation_max and (not flag_mode_useful or model.n_modes_truncated >= model.n_modes) \
#                 and epoch > 50:
#             print(f"epoch {epoch}: training ends (stagnancy = {stagnancy_counter}, last mode useful = {flag_mode_useful})")
#             break

#         loss, stats = MacroEnergy_pressure_para(model, p_samples, micro_ROM, micro_data, neumann_data,
#                                                 micro_Mat.lmbda, micro_Mat.mu, h_range, W_fn, kinematics,
#                                                 weights=p_weights)
        
#         L = loss.item()

#         # stagnation and usefulness (as in Training_NeuROM)
#         if loss_old is not None:
#             loss_decrease = (loss_old - L) / numpy.abs(0.5 * (loss_old + L))
#             decrease_vect.append(loss_decrease)
#             if numpy.abs(loss_decrease) < loss_decrease_c:
#                 stagnancy_counter += 1
#                 usefulness = 0
#             else:
#                 stagnancy_counter = 0
#                 if loss_decrease >= 0:
#                     usefulness += 1
#                     if usefulness >= 15 and not flag_mode_useful:
#                         print(f"epoch {epoch}: last added mode is useful")
#                         flag_mode_useful = True
#         loss_old = L

#         if L < loss_min:
#             loss_min, loss_counter = L, 0
#         else:
#             loss_counter += 1

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         loss_vect.append(L); mode_vect.append(int(model.n_modes_truncated))

#         # mode addition
#         if (stagnancy_counter > stagnation_max or loss_counter > 0.9 * loss_counter_max) \
#                 and model.n_modes_truncated < model.n_modes and flag_mode_useful:
#             print(f"epoch {epoch}: mode added -> {int(model.n_modes_truncated) + 1} modes "
#                   f"(stagnancy = {stagnancy_counter}, loss counter = {loss_counter})")
#             model.AddMode()
#             model.AddMode2Optimizer(optimizer)
#             addition_epoch    = epoch
#             flag_added_mode   = True
#             flag_mode_useful  = False
#             stagnancy_counter = 0
#             usefulness        = 0

#         if flag_added_mode and epoch == addition_epoch + 2:
#             model.UnfreezeTruncated()
#             if not multi_mode:
#                 model.Freeze_N_1()
#             stagnancy_counter = 0

#         if epoch % 20 == 0:
#             report(epoch, L, stats, int(model.n_modes_truncated), extra=f", stagnancy = {stagnancy_counter}")

#         epoch += 1

#     t_adam = time.time() - t0
#     n_adam = len(loss_vect)
#     print(f"[Adam] done: {n_adam} epochs, {int(model.n_modes_truncated)} modes, "
#           f"loss = {loss_vect[-1]:.8e}, {t_adam:.1f} s")

#     # ------------------------------------------------------------------
#     # Stage 2: L-BFGS refinement with a fixed number of modes
#     # ------------------------------------------------------------------
#     n_lbfgs        = trn.get("n_epochs_lbfgs", 200)
#     lbfgs_c        = trn.get("loss_decrease_c_lbfgs", 1e-9)

#     model.UnfreezeTruncated()                     # all used modes trainable (space and parameter)
#     if not multi_mode:
#         model.Freeze_N_1()
#     params = [q for q in model.parameters() if q.requires_grad]

#     state_adam = copy.deepcopy(model.state_dict())
#     loss_adam  = loss_vect[-1]

#     optimizer = torch.optim.LBFGS(params, line_search_fn="strong_wolfe", max_iter=20, history_size=50)
#     last = {}
#     def closure():
#         optimizer.zero_grad()
#         loss, stats = MacroEnergy_pressure_para(model, p_samples, micro_ROM, micro_data, neumann_data,
#                                                 micro_Mat.lmbda, micro_Mat.mu, h_range, W_fn, kinematics,
#                                                 weights=p_weights)
#         loss.backward()
#         last["stats"] = stats
#         return loss

#     loss_old = loss_adam
#     for it in range(n_lbfgs):
#         L = optimizer.step(closure).item()
#         if not numpy.isfinite(L):
#             print(f"[L-BFGS] non-finite loss at step {it} -> reverting to the Adam solution")
#             model.load_state_dict(state_adam)
#             break
#         loss_vect.append(L); mode_vect.append(int(model.n_modes_truncated))
#         report(f"L-BFGS {it}", L, last["stats"], int(model.n_modes_truncated))
#         d_loss = 2 * abs(L - loss_old) / abs(L + loss_old)
#         if d_loss < lbfgs_c:
#             print(f"[L-BFGS] converged (relative decrease {d_loss:.2e})")
#             break
#         loss_old = L

#     if loss_vect[-1] > loss_adam:
#         print("[L-BFGS] final loss higher than after Adam -> reverting to the Adam solution")
#         model.load_state_dict(state_adam)

#     t_total = time.time() - t0
#     print(f"Training time: {t_total:.1f} s (Adam {t_adam:.1f} s, L-BFGS {t_total - t_adam:.1f} s)")
#     model.training_recap = {"Loss_vect": loss_vect, "Mode_vect": mode_vect,
#                             "Loss_decrease_vect": decrease_vect, "training_time": t_total,
#                             "n_adam": n_adam}
#     return loss_vect, mode_vect





# # =============================================================================
# # 5. Training: per mode, Adam warm-up + L-BFGS convergence, greedy mode addition
# # =============================================================================
# def Training_lung_pressure(model, micro_ROM, config, micro_config, micro_Mat, h0,
#                            h_range=(0.05, 0.14), W_fn=W_OCG, kinematics="finite"):
#     prm = config["parameters"]
#     trn = config["training"]

#     # static pressure samples: Gauss-Legendre points on each element of the pressure mesh
#     p_samples, p_weights = pressure_gauss_points(prm["para_1_min"], prm["para_1_max"],
#                                                  prm["N_para_1"], trn.get("n_gauss_pressure", 2))
#     print(f"static pressure samples ({p_samples.shape[0]}): {numpy.round(p_samples.numpy(), 4)}")

#     n_adam      = trn.get("n_epochs_adam", 100)       # Adam epochs after each mode addition
#     n_lbfgs     = trn.get("n_epochs_lbfgs", 200)        # max L-BFGS steps per mode
#     lbfgs_c     = trn.get("loss_decrease_c_lbfgs", 1e-9)
#     mode_c      = trn.get("mode_improvement_c", 1e-4)   # min relative improvement brought by a new mode
#     multi_mode  = trn.get("multi_mode_training", True)
#     lr          = trn["learning_rate"]

#     micro_data   = precompute_micro_data(micro_ROM, h0, h_range[0], h_range[1])
#     pressure_sign = int(config["training"]["pressure_sign"])
#     neumann_data  = precompute_neumann_edges(model.Space_modes[0], pressure_sign)

#     # training range of the micro surrogate: (eps_xx, eps_xy, eps_yy)
#     mp = micro_config["parameters"]
#     eps_lo = torch.tensor([mp["para_2_min"], mp["para_3_min"], mp["para_4_min"]], dtype=torch.float64)
#     eps_hi = torch.tensor([mp["para_2_max"], mp["para_3_max"], mp["para_4_max"]], dtype=torch.float64)
#     names = ["xx", "xy", "yy"]

#     def report(label, L, stats, n_modes):
#         rng = ", ".join(f"{n} [{stats['min'][k]:.3f}, {stats['max'][k]:.3f}]" for k, n in enumerate(names))
#         print(f"[{label}] loss = {L:.8e}, modes = {n_modes}, eps: {rng}")
#         out = (stats["eps"] < eps_lo) | (stats["eps"] > eps_hi)          # [Nxg, Np, 3]
#         if out.any():
#             n_pts = int(out.any(-1).any(-1).sum())
#             per_comp = ", ".join(f"{n}: {int(out[..., k].any(-1).sum())}"
#                                  for k, n in enumerate(names) if out[..., k].any())
#             per_p = out.any(-1).any(0)
#             p_bad = ", ".join(f"{p:.4f}" for p, b in zip(p_samples.tolist(), per_p.tolist()) if b)
#             print(f"   WARNING: {n_pts} of {out.shape[0]} Gauss points outside the training range "
#                   f"of the micro surrogate ({per_comp}); pressures: {p_bad}")

#     def evaluate():
#         return MacroEnergy_pressure_para(model, p_samples, micro_ROM, micro_data, neumann_data,
#                                          micro_Mat.lmbda, micro_Mat.mu, h_range, W_fn, kinematics,
#                                          weights=p_weights)

#     def trainable():
#         return [q for q in model.parameters() if q.requires_grad]

#     def set_trainable_all_modes():
#         model.UnfreezeTruncated()
#         if not multi_mode:
#             model.Freeze_N_1()

#     loss_vect, mode_vect, loss_per_mode = [], [], []
#     t0 = time.time()
#     state_prev, loss_prev = None, None

#     while True:
#         n_modes = int(model.n_modes_truncated)
#         print(f"\n===== {n_modes} mode(s) =====")

#         # ---------------- Adam warm-up ----------------
#         # (first 2 epochs: only the newly added mode, as in the library; then all used modes)
#         optimizer = torch.optim.Adam(trainable(), lr=lr)
#         for epoch in range(n_adam):
#             if epoch == 2:
#                 set_trainable_all_modes()
#                 optimizer = torch.optim.Adam(trainable(), lr=lr)
#             loss, stats = evaluate()
#             optimizer.zero_grad(); loss.backward(); optimizer.step()
#             loss_vect.append(loss.item()); mode_vect.append(n_modes)
#             if epoch % 20 == 0:
#                 report(f"Adam {epoch}", loss.item(), stats, n_modes)
#         set_trainable_all_modes()

#         # ---------------- L-BFGS convergence ----------------
#         state_adam, loss_adam = copy.deepcopy(model.state_dict()), loss_vect[-1]
#         optimizer = torch.optim.LBFGS(trainable(), line_search_fn="strong_wolfe", max_iter=20, history_size=50)
#         last = {}
#         def closure():
#             optimizer.zero_grad()
#             loss, stats = evaluate()
#             loss.backward()
#             last["stats"] = stats
#             return loss

#         loss_old = loss_adam
#         for it in range(n_lbfgs):
#             L = optimizer.step(closure).item()
#             if not numpy.isfinite(L):
#                 print(f"[L-BFGS] non-finite loss at step {it} -> back to the Adam state")
#                 model.load_state_dict(state_adam)
#                 L = loss_adam
#                 break
#             loss_vect.append(L); mode_vect.append(n_modes)
#             if it % 5 == 0:
#                 report(f"L-BFGS {it}", L, last["stats"], n_modes)
#             d_loss = 2 * abs(L - loss_old) / abs(L + loss_old)
#             if d_loss < lbfgs_c:
#                 report(f"L-BFGS {it}", L, last["stats"], n_modes)
#                 print(f"[L-BFGS] converged (relative decrease {d_loss:.2e})")
#                 break
#             loss_old = L
#         loss_conv = min(L, loss_adam)
#         if L > loss_adam:
#             model.load_state_dict(state_adam)
#         loss_per_mode.append(loss_conv)

#         # ---------------- greedy decision ----------------
#         if loss_prev is not None:
#             improvement = (loss_prev - loss_conv) / abs(loss_prev)
#             print(f"mode {n_modes}: converged loss = {loss_conv:.8e}, relative improvement = {improvement:.2e}")
#             if improvement < mode_c:
#                 print(f"-> mode {n_modes} not useful: reverting to {n_modes - 1} mode(s) and stopping")
#                 model.load_state_dict(state_prev)              # restores the modes and n_modes_truncated
#                 model.FreezeAll(); set_trainable_all_modes()
#                 loss_per_mode.pop()
#                 break
#         else:
#             print(f"mode {n_modes}: converged loss = {loss_conv:.8e}")

#         if n_modes >= model.n_modes:
#             print("-> maximum number of modes reached")
#             break

#         state_prev, loss_prev = copy.deepcopy(model.state_dict()), loss_conv
#         model.AddMode()                                         # new mode trainable, previous ones frozen

#     t_total = time.time() - t0
#     print(f"\nTraining time: {t_total:.1f} s, final number of modes: {int(model.n_modes_truncated)}, "
#           f"final loss: {loss_per_mode[-1]:.8e}")
#     model.training_recap = {"Loss_vect": loss_vect, "Mode_vect": mode_vect,
#                             "Loss_per_mode": loss_per_mode, "training_time": t_total}
#     return loss_vect, mode_vect

# =============================================================================
# 5. Training: Adam warm-up at the start, then L-BFGS with greedy mode addition
# =============================================================================
def Training_lung_pressure(model, micro_ROM, config, micro_config, micro_Mat, h0,
                           h_range=(0.05, 0.14), W_fn=W_OCG, kinematics="finite"):
    prm = config["parameters"]
    trn = config["training"]

    # static pressure samples: Gauss-Legendre points on each element of the pressure mesh
    p_samples, p_weights = pressure_gauss_points(prm["para_1_min"], prm["para_1_max"],
                                                 prm["N_para_1"], trn.get("n_gauss_pressure", 2))
    print(f"static pressure samples ({p_samples.shape[0]}): {numpy.round(p_samples.numpy(), 4)}")

    n_adam      = trn.get("n_epochs_adam", 500)          # Adam epochs at the very start
    n_lbfgs     = trn.get("n_epochs_lbfgs", 500)         # max L-BFGS steps in total
    lbfgs_c     = trn.get("loss_decrease_c_lbfgs", 1e-8) # stagnation threshold (relative decrease per step)
    stagn_steps = trn.get("stagnation_steps", 3)         # consecutive stagnating steps -> stagnation
    mode_c      = trn.get("mode_improvement_c", 1e-4)    # a new mode must improve the loss by more than this
    multi_mode  = trn.get("multi_mode_training", True)
    lr          = trn["learning_rate"]

    micro_data    = precompute_micro_data(micro_ROM, h0, h_range[0], h_range[1])
    pressure_sign = int(trn["pressure_sign"])
    neumann_data  = precompute_neumann_edges(model.Space_modes[0], pressure_sign)

    # training range of the micro surrogate: (eps_xx, eps_xy, eps_yy)
    mp = micro_config["parameters"]
    eps_lo = torch.tensor([mp["para_2_min"], mp["para_3_min"], mp["para_4_min"]], dtype=torch.float64)
    eps_hi = torch.tensor([mp["para_2_max"], mp["para_3_max"], mp["para_4_max"]], dtype=torch.float64)
    names = ["xx", "xy", "yy"]

    def report(label, L, stats, n_modes):
        rng = ", ".join(f"{n} [{stats['min'][k]:.3f}, {stats['max'][k]:.3f}]" for k, n in enumerate(names))
        print(f"[{label}] loss = {L:.8e}, modes = {n_modes}, eps: {rng}")
        out = (stats["eps"] < eps_lo) | (stats["eps"] > eps_hi)          # [Nxg, Np, 3]
        if out.any():
            n_pts = int(out.any(-1).any(-1).sum())
            per_comp = ", ".join(f"{n}: {int(out[..., k].any(-1).sum())}"
                                 for k, n in enumerate(names) if out[..., k].any())
            per_p = out.any(-1).any(0)
            p_bad = ", ".join(f"{p:.4f}" for p, b in zip(p_samples.tolist(), per_p.tolist()) if b)
            print(f"   WARNING: {n_pts} of {out.shape[0]} Gauss points outside the training range "
                  f"of the micro surrogate ({per_comp}); pressures: {p_bad}")

    def evaluate():
        return MacroEnergy_pressure_para(model, p_samples, micro_ROM, micro_data, neumann_data,
                                         micro_Mat.lmbda, micro_Mat.mu, h_range, W_fn, kinematics,
                                         weights=p_weights)

    def trainable():
        return [q for q in model.parameters() if q.requires_grad]

    def set_trainable_all_modes():
        model.UnfreezeTruncated()
        if not multi_mode:
            model.Freeze_N_1()

    loss_vect, mode_vect = [], []
    t0 = time.time()

    # ------------------------------------------------------------------
    # Stage 1: Adam warm-up (first mode only)
    # ------------------------------------------------------------------
    set_trainable_all_modes()
    optimizer = torch.optim.Adam(trainable(), lr=lr)
    for epoch in range(n_adam):
        loss, stats = evaluate()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        loss_vect.append(loss.item()); mode_vect.append(int(model.n_modes_truncated))
        if epoch % 10 == 0:
            report(f"Adam {epoch}", loss.item(), stats, int(model.n_modes_truncated))
    t_adam = time.time() - t0
    print(f"[Adam] done: loss = {loss_vect[-1]:.8e}, {t_adam:.1f} s")

    # ------------------------------------------------------------------
    # Stage 2: L-BFGS with greedy mode addition
    # ------------------------------------------------------------------
    last = {}
    def make_lbfgs():
        opt = torch.optim.LBFGS(trainable(), line_search_fn="strong_wolfe", max_iter=20, history_size=50)
        def closure():
            opt.zero_grad()
            loss, stats = evaluate()
            loss.backward()
            last["stats"] = stats
            return loss
        return opt, closure

    optimizer, closure = make_lbfgs()
    state_good     = copy.deepcopy(model.state_dict())   # last state with a finite loss
    state_prev     = None                                 # state before the last mode addition
    loss_at_add    = None                                 # loss when the last mode was added
    loss_old       = loss_vect[-1]
    stagnancy      = 0
    useful_criterion = trn.get("useful_criterion", "improvement")   # "improvement" or "consecutive"
    useful_steps     = trn.get("useful_steps", 3)
    remove_last      = trn.get("RemoveLastMode", True)
    loss_at_add      = None
    usefulness, max_usefulness = 0, 0

    for it in range(n_lbfgs):
        n_modes = int(model.n_modes_truncated)
        L = optimizer.step(closure).item()

        if not numpy.isfinite(L):
            print(f"[L-BFGS {it}] non-finite loss -> back to the last good state and stop")
            model.load_state_dict(state_good)
            break
        state_good = copy.deepcopy(model.state_dict())
        loss_vect.append(L); mode_vect.append(n_modes)
        if it % 5 == 0:
            report(f"L-BFGS {it}", L, last["stats"], n_modes)

        # stagnation of the loss
        d_loss = 2 * abs(L - loss_old) / abs(L + loss_old)
        stagnancy = stagnancy + 1 if d_loss < lbfgs_c else 0
        loss_old = L
        max_usefulness = max(max_usefulness, usefulness)
        if stagnancy < stagn_steps:
            continue

        # stagnation reached: did the last added mode resolve the previous stagnation?
        report(f"L-BFGS {it}", L, last["stats"], n_modes)
        if loss_at_add is not None:
            improvement = (loss_at_add - L) / abs(loss_at_add)
            print(f"stagnation with {n_modes} modes, improvement brought by mode {n_modes}: {improvement:.2e}")
            if improvement < mode_c:
                print(f"-> mode {n_modes} does not resolve the stagnation: reverting to {n_modes - 1} mode(s), stop")
                model.load_state_dict(state_prev)            # restores the modes and n_modes_truncated
                model.FreezeAll(); set_trainable_all_modes()
                break
        else:
            print(f"stagnation with {n_modes} mode(s), loss = {L:.8e}")

        if n_modes >= model.n_modes:
            print("-> maximum number of modes reached, stop")
            break

        # add a mode and restart L-BFGS with the new parameters
        state_prev, loss_at_add = copy.deepcopy(model.state_dict()), L
        model.AddMode()
        with torch.no_grad():                                 # new mode must be able to activate:
            for pm in model.Para_modes[n_modes]:              # non-zero parametric mode, zero space mode
                if pm.InterpoLayer.weight.abs().max() == 0:
                    pm.InterpoLayer.weight.fill_(0.1)
        set_trainable_all_modes()
        optimizer, closure = make_lbfgs()
        stagnancy = 0
        print(f"-> mode added: {int(model.n_modes_truncated)} modes")

    t_total = time.time() - t0
    print(f"\nTraining time: {t_total:.1f} s (Adam {t_adam:.1f} s, L-BFGS {t_total - t_adam:.1f} s), "
          f"final number of modes: {int(model.n_modes_truncated)}")
    model.training_recap = {"Loss_vect": loss_vect, "Mode_vect": mode_vect,
                            "training_time": t_total, "n_adam": n_adam}
    return loss_vect, mode_vect