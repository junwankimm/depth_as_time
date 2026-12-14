"""Exactly marginal-matched categorical joint/product priors.

The same M x L codebook defines both distributions. Joint sampling draws one
uniform row index; product sampling draws an independent uniform row index at
each position. Repeated rows/tokens retain their multiplicities. Consequently
the token marginals are exactly identical, including for random codebooks with
collisions. No model, data, or initialization seed is silently generated here.

The Torch adapter supplies sample(B), denoiser(x,t), L and V. Training wrappers
must call sample(B) instead of toy.sample_x1's finite-support X indexing; X is
deliberately not exposed, since it would misrepresent the product distribution.
"""
import itertools
import numpy as np


class MatchedCategoricalPrior:
    def __init__(self, codebook, vocab, coupling):
        values = np.asarray(codebook)
        if values.ndim != 2 or min(values.shape) < 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError('Codebook must be a nonempty integer M x L matrix')
        if not isinstance(vocab, int) or vocab < 1 or np.any(values < 0) or np.any(values >= vocab):
            raise ValueError('Codebook token outside vocabulary')
        if coupling not in ('joint', 'product'):
            raise ValueError('Coupling must be joint or product')
        self.codebook = values.astype(np.int64, copy=True)
        self.V, self.coupling = vocab, coupling
        self.M, self.L = self.codebook.shape
        self.centers = np.eye(vocab)[self.codebook]

    def marginals(self):
        return self.centers.mean(0)

    def sample_tokens(self, n, rng):
        if n <= 0:
            raise ValueError('Sample count must be positive')
        # Draw the same-size index tensor in both cases for paired RNG streams.
        indices = rng.integers(self.M, size=(n, self.L))
        if self.coupling == 'joint':
            indices = np.broadcast_to(indices[:, :1], indices.shape)
        return self.codebook[indices, np.arange(self.L)[None, :]]

    def support(self, max_states=100000):
        """Small CPU verification only; training/denoising never enumerates products."""
        if self.coupling == 'joint':
            support, counts = np.unique(self.codebook, axis=0, return_counts=True)
            return support, counts / self.M
        probabilities = self.marginals()
        options = [np.flatnonzero(p) for p in probabilities]
        count = int(np.prod([len(x) for x in options]))
        if count > max_states:
            raise ValueError('Product enumeration exceeds max_states; use analytic posterior')
        support = np.asarray(list(itertools.product(*options)))
        weights = np.prod(probabilities[np.arange(self.L)[None, :], support], axis=1)
        return support, weights

    def denoiser(self, x, t):
        x = np.asarray(x, dtype=float)
        if x.ndim != 3 or x.shape[1:] != (self.L, self.V):
            raise ValueError('Input must have shape B x L x V')
        times = np.broadcast_to(np.asarray(t, dtype=float), (len(x),))
        if not np.isfinite(x).all() or not np.isfinite(times).all() or np.any((times < 0) | (times > 1)):
            raise ValueError('Require finite inputs and time in [0,1]')
        scores = np.einsum('blv,mlv->bm' if self.coupling == 'joint' else 'blv,mlv->blm', x, self.centers)
        scale = times / np.maximum((1 - times) ** 2, 1e-30)
        scaled = scores * scale.reshape((-1,) + (1,) * (scores.ndim - 1))
        scaled -= scaled.max(-1, keepdims=True)
        weights = np.exp(scaled)
        weights /= weights.sum(-1, keepdims=True)
        # At t=1 use the exact limiting argmax, splitting identical-mode ties.
        boundary = times == 1
        if boundary.any():
            ties = scores[boundary] == scores[boundary].max(-1, keepdims=True)
            weights[boundary] = ties / ties.sum(-1, keepdims=True)
        return np.einsum('bm,mlv->blv' if self.coupling == 'joint' else 'blm,mlv->blv', weights, self.centers)

    def torch(self, device):
        return TorchMatchedPrior(self, device)


class TorchMatchedPrior:
    def __init__(self, prior, device):
        import torch
        self.L, self.V, self.M, self.coupling = prior.L, prior.V, prior.M, prior.coupling
        self.codebook = torch.tensor(prior.codebook, device=device)
        self.centers = torch.nn.functional.one_hot(self.codebook, self.V).float()

    def sample(self, n, generator=None):
        import torch
        if n <= 0:
            raise ValueError('Sample count must be positive')
        indices = torch.randint(self.M, (n, self.L), device=self.codebook.device, generator=generator)
        if self.coupling == 'joint':
            indices = indices[:, :1].expand_as(indices)
        tokens = self.codebook[indices, torch.arange(self.L, device=self.codebook.device)[None, :]]
        return torch.nn.functional.one_hot(tokens, self.V).float()

    def denoiser(self, x, t):
        import torch
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.L, self.V):
            raise ValueError('Input must have shape B x L x V')
        times = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(x.shape[0])
        if not torch.isfinite(x).all() or not torch.isfinite(times).all() or ((times < 0) | (times > 1)).any():
            raise ValueError('Require finite inputs and time in [0,1]')
        centers = self.centers.to(dtype=x.dtype)
        scores = torch.einsum('blv,mlv->bm' if self.coupling == 'joint' else 'blv,mlv->blm', x, centers)
        scale = times / (1 - times).square().clamp_min(1e-30)
        weights = torch.softmax(scores * scale.reshape((-1,) + (1,) * (scores.ndim - 1)), -1)
        boundary = times == 1
        if boundary.any():
            ties = scores[boundary] == scores[boundary].amax(-1, keepdim=True)
            weights[boundary] = ties.to(x.dtype) / ties.sum(-1, keepdim=True)
        return torch.einsum('bm,mlv->blv' if self.coupling == 'joint' else 'blm,mlv->blv', weights, centers)
