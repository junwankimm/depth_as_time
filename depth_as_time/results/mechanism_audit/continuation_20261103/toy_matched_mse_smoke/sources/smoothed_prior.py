"""Continuous-support control for matched categorical joint/product priors.

X_1 = onehot(S) + sigma * epsilon, with independent standard Gaussian epsilon.
The prespecified sigma is 0.25; distinct one-hot centers are sqrt(2) apart.
Joint/product mode coupling is the only difference at each sigma. Their entire
per-position Gaussian-mixture marginals match, not merely their first moments.

For x_t=(1-t)z+tX_1, v_t=(1-t)^2+t^2 sigma^2, mode weights are proportional to
exp(t <x,center>/v_t). Equal center norms remove a common logit term. The exact
posterior mean is a_t*x+(1-a_t*t)*E[center|x], a_t=t*sigma^2/v_t.

This tests support geometry within the same small Transformer experiment. It
does not isolate natural language or prove a language-exclusive mechanism.
All four future cells must use the same raw head and MSE objective; comparing
categorical softmax/CE directly with continuous raw/MSE would confound them.
No training is launched by this module. The existing CE experiment is unchanged.
"""
import numpy as np

try:
    from .matched_prior import MatchedCategoricalPrior, TorchMatchedPrior
except ImportError:
    from matched_prior import MatchedCategoricalPrior, TorchMatchedPrior


DEFAULT_SIGMA = 0.25


class SmoothedCategoricalPrior(MatchedCategoricalPrior):
    def __init__(self, codebook, vocab, coupling, sigma=DEFAULT_SIGMA):
        super().__init__(codebook, vocab, coupling)
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError('Smoothing sigma must be finite and nonnegative')
        self.sigma = float(sigma)

    def support(self, max_states=100000):
        if self.sigma > 0:
            raise ValueError('Continuous support cannot be enumerated; center_support lists latent centers')
        return super().support(max_states)

    def center_support(self, max_states=100000):
        return super().support(max_states)

    def sample(self, n, rng):
        centers = np.eye(self.V)[self.sample_tokens(n, rng)]
        # Draw even at sigma=0 so all four cells consume identical RNG lengths.
        return centers + self.sigma * rng.normal(size=centers.shape)

    def moments(self):
        mean = self.centers.mean(0)
        centered = (self.centers - mean).reshape(self.M, -1)
        covariance = centered.T @ centered / self.M
        if self.coupling == 'product':
            same_position = np.repeat(np.arange(self.L), self.V)
            covariance *= same_position[:, None] == same_position[None, :]
        covariance += self.sigma**2 * np.eye(self.L * self.V)
        return mean, covariance

    def _posterior_center(self, x, t):
        x = np.asarray(x, dtype=float)
        if x.ndim != 3 or x.shape[1:] != (self.L, self.V):
            raise ValueError('Input must have shape B x L x V')
        times = np.broadcast_to(np.asarray(t, dtype=float), (len(x),))
        if not np.isfinite(x).all() or not np.isfinite(times).all() or np.any((times < 0) | (times > 1)):
            raise ValueError('Require finite inputs and time in [0,1]')
        variance = (1-times)**2 + times**2 * self.sigma**2
        if np.any(variance == 0):
            raise ValueError('Categorical velocity is not defined at t=1; use denoiser limit')
        scores = np.einsum('blv,mlv->bm' if self.coupling == 'joint' else 'blv,mlv->blm', x, self.centers)
        scores *= (times / variance).reshape((-1,) + (1,) * (scores.ndim - 1))
        scores -= scores.max(-1, keepdims=True)
        w = np.exp(scores); w /= w.sum(-1, keepdims=True)
        center = np.einsum('bm,mlv->blv' if self.coupling == 'joint' else 'blm,mlv->blv', w, self.centers)
        return x, times[:, None, None], variance[:, None, None], center

    def denoiser(self, x, t):
        if self.sigma == 0:
            return super().denoiser(x, t)
        x, t, variance, center = self._posterior_center(x, t)
        a = t * self.sigma**2 / variance
        return a*x + (1-a*t)*center

    def velocity(self, x, t):
        """Exact flow velocity, algebraically stable at t=1 when sigma>0."""
        x, t, variance, center = self._posterior_center(x, t)
        return ((t*self.sigma**2-(1-t))*x + (1-t)*center) / variance

    def torch(self, device):
        return TorchSmoothedPrior(self, device)


class TorchSmoothedPrior(TorchMatchedPrior):
    def __init__(self, prior, device):
        super().__init__(prior, device)
        self.sigma = prior.sigma

    def sample(self, n, generator=None, noise_generator=None):
        import torch
        centers = super().sample(n, generator)
        noise = torch.randn(centers.shape, device=centers.device, dtype=centers.dtype,
                            generator=generator if noise_generator is None else noise_generator)
        return centers + self.sigma*noise

    def _posterior_center(self, x, t):
        import torch
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.L, self.V):
            raise ValueError('Input must have shape B x L x V')
        times = torch.as_tensor(t, device=x.device, dtype=x.dtype).expand(x.shape[0])
        if not torch.isfinite(x).all() or not torch.isfinite(times).all() or ((times < 0) | (times > 1)).any():
            raise ValueError('Require finite inputs and time in [0,1]')
        variance = (1-times).square() + times.square()*self.sigma**2
        if (variance == 0).any():
            raise ValueError('Categorical velocity is not defined at t=1; use denoiser limit')
        centers = self.centers.to(dtype=x.dtype)
        scores = torch.einsum('blv,mlv->bm' if self.coupling == 'joint' else 'blv,mlv->blm', x, centers)
        weights = torch.softmax(scores * (times/variance).reshape((-1,) + (1,)*(scores.ndim-1)), -1)
        center = torch.einsum('bm,mlv->blv' if self.coupling == 'joint' else 'blm,mlv->blv', weights, centers)
        return x, times[:, None, None], variance[:, None, None], center

    def denoiser(self, x, t):
        if self.sigma == 0:
            return super().denoiser(x, t)
        x, t, variance, center = self._posterior_center(x, t)
        a = t*self.sigma**2/variance
        return a*x + (1-a*t)*center

    def velocity(self, x, t):
        x, t, variance, center = self._posterior_center(x, t)
        return ((t*self.sigma**2-(1-t))*x + (1-t)*center)/variance
