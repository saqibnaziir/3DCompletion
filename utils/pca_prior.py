"""
PCA shape prior for residual diffusion (Exp4).

A linear PCA model completes the global shape of a partial mesh in closed form;
the diffusion model then only generates the residual (true - PCA) inside the
hole. This module holds the PCA models and the batched GPU fit.

Fit (MAP under a Gaussian prior on the coefficients, per graph):
    x = mu + W z,   W = principal directions scaled by their std   (3N, K)
    z = (W_k^T W_k + s^2 I)^-1 W_k^T (y_k - mu_k)        k = known rows
The prior equals the input on known vertices, so the residual there is 0.

All coordinates are in the dataset's normalised space (vertices minus the
training mean, metres). The prior file is written by
research/revision/exp4_pca_prior/build_pca_prior.py and holds F cross-fitted
models (each fitted without 2 training subjects) plus one full model (index F,
fitted on every training mesh), used at test time.
"""
import torch


class PCAPrior:
    def __init__(self, path, device):
        d = torch.load(path, map_location='cpu', weights_only=False)
        self.path = path
        self.mean = d['mean'].float().to(device)            # (F+1, 3N)
        self.W = d['W'].float().to(device)                  # (F+1, 3N, K)
        self.sigma_m = float(d['sigma_m'])
        self.full_index = int(d['full_index'])
        self.fold_of = {k: d[f'fold_of_{k}'].long().to(device) for k in ('train', 'eval')}
        self.K = self.W.shape[-1]
        self.n_models = self.W.shape[0]

    def model_for(self, split, sample_idx, full_prob=0.0):
        """Model index per graph: its cross-fitted fold, or the full model with
        probability `full_prob` (so the network also sees seen-subject priors)."""
        idx = self.fold_of[split][sample_idx]
        if full_prob > 0.0:
            use_full = torch.rand(idx.shape[0], device=idx.device) < full_prob
            idx = torch.where(use_full, torch.full_like(idx, self.full_index), idx)
        return idx

    @torch.no_grad()
    def fit(self, y, missing, model_idx):
        """
        y        : (B, N, 3) normalised vertices (missing rows are ignored)
        missing  : (B, N) bool, True = missing
        model_idx: (B,) long, which PCA model to use per graph
        returns  : (B, N, 3) prior; equal to y on known vertices
        """
        B, N, _ = y.shape
        mu = self.mean[model_idx]                                   # (B, 3N)
        W = self.W[model_idx]                                       # (B, 3N, K)
        known = (~missing).repeat_interleave(3, dim=1).to(W.dtype)  # (B, 3N)
        Wk = W * known.unsqueeze(-1)
        G = torch.bmm(Wk.transpose(1, 2), W).double()               # (B, K, K)
        r = torch.bmm(Wk.transpose(1, 2),
                      (y.reshape(B, -1) - mu).unsqueeze(-1)).double()
        G = G + (self.sigma_m ** 2) * torch.eye(self.K, device=G.device, dtype=G.dtype)
        z = torch.linalg.solve(G, r).to(W.dtype)                    # (B, K, 1)
        prior = (mu.unsqueeze(-1) + torch.bmm(W, z)).reshape(B, N, 3)
        return torch.where(missing.unsqueeze(-1), prior, y)
