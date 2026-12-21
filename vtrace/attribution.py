import torch

CHUNK = 512
EPS = 1e-8


def layer_edge(W, V, O, alpha, delta, img, txt):
    """Add one layer's pairwise attribution (Eq. 2-4) to W[receiver, source].

    V: [T, H, d] values, O: [H, d, hidden] output projection, alpha: [H, T, T] attention,
    delta: [T, hidden] attention update, img / txt: (start, end) spans of the two input modalities.
    """
    # f = vO is linear in v: centre v per modality (Eq. 3) and contract O with delta first, never forming f
    for s, e in (img, txt):
        V[s:e] -= V[s:e].mean(0)
    G = O @ delta.T
    Vt = V.transpose(0, 1)
    E = torch.empty_like(W)
    for i in range(0, W.shape[0], CHUNK):
        E[i:i + CHUNK] = (alpha[:, i:i + CHUNK] * (G[:, :, i:i + CHUNK].mT @ Vt.mT)).sum(0)
    W += (E / (delta.norm(dim=1, keepdim=True) + EPS)).clamp(min=0).tril(-1)


def multi_hop(W, targets):
    """(1 + In) * Out over R = (I - W_hat)^-1 - I (Eq. 5-7), for every position before the first target."""
    A = torch.eye(len(W), device=W.device) - W.T / (W.max() + 1e-12)
    E = torch.zeros(len(W), len(targets), device=W.device)
    E[targets, torch.arange(len(targets))] = 1.0
    out = (torch.linalg.solve_triangular(A, E, upper=True, unitriangular=True) - E).sum(1)
    ones = torch.ones(len(W), 1, device=W.device)
    inflow = torch.linalg.solve_triangular(A.mT, ones, upper=False, unitriangular=True).squeeze(1)
    u = inflow * out
    u[min(targets):] = 0.0
    return torch.nan_to_num(u).abs().double().cpu().numpy()


def shapley(d_img, d_txt, d_both):
    """Two-player Shapley split of the joint damage (Eq. 9)."""
    return 0.5 * (d_img + d_both - d_txt), 0.5 * (d_txt + d_both - d_img)


def rescale(u, imgs, txts, phi_img, phi_txt):
    """Scale image scores so the image share of the total matches phi_img / (phi_img + phi_txt) (Eq. 10-11)."""
    mi, mt = u[imgs].sum(), u[txts].sum()
    if mi > 0 and mt > 0 and phi_img > 0 and phi_txt > 0:
        u[imgs] *= phi_img / phi_txt * mt / mi
    return u
