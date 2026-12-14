"""Fixed-(0,1) Gaussian input elimination; distributional, not same-seed compression.

For iid standard Gaussian row noise z, zE has covariance E.T E. Replacing
the vocabulary embedding by a covariance factor preserves the generator's law
in real arithmetic. FP32 implementations are checked numerically. This wrapper
does not accept vocabulary states, token indices, conditioning data, or times.
"""
import copy

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None


def gaussian_factor(embedding):
    e = np.asarray(embedding, dtype=np.float64)
    if e.ndim != 2 or not np.isfinite(e).all():
        raise ValueError('Embedding must be a finite vocabulary x hidden matrix')
    covariance = e.T @ e
    eigenvalues = np.linalg.eigvalsh(covariance)
    rank_floor = np.finfo(np.float64).eps * len(eigenvalues) * eigenvalues[-1]
    if eigenvalues[0] <= max(rank_floor, 0.):
        raise ValueError('Embedding covariance is rank deficient; no jitter is permitted')
    factor = np.linalg.cholesky(covariance)
    factor32 = factor.astype(np.float32).astype(np.float64)
    scale = np.linalg.norm(covariance)
    return factor, {
        'min_eigenvalue': float(eigenvalues[0]), 'max_eigenvalue': float(eigenvalues[-1]),
        'condition_number': float(eigenvalues[-1] / eigenvalues[0]),
        'relative_covariance_error_float64': float(np.linalg.norm(factor @ factor.T - covariance) / scale),
        'relative_covariance_error_stored_float32': float(np.linalg.norm(factor32 @ factor32.T - covariance) / scale),
        'jitter': 0., 'source_embedding_shape': list(e.shape)}


def coupled_standard_noise(hidden, factor):
    hidden, factor = np.asarray(hidden, dtype=np.float64), np.asarray(factor, dtype=np.float64)
    if factor.ndim != 2 or factor.shape[0] != factor.shape[1] or hidden.shape[-1] != len(factor):
        raise ValueError('Hidden vectors must match the square covariance factor')
    return np.linalg.solve(factor, hidden.reshape(-1, len(factor)).T).T.reshape(hidden.shape)


def storage_counts(model):
    """Count persistent buffers and deduplicate tied serialized tensor storage."""
    parameters = sum(p.numel() for p in model.parameters())
    state = model.state_dict()
    persistent_names = set(state)
    buffers = sum(b.numel() for name, b in model.named_buffers() if name in persistent_names)
    storage = {}
    for tensor in state.values():
        s = tensor.untyped_storage()
        storage[(str(tensor.device), s.data_ptr(), s.nbytes())] = s.nbytes()
    return {'parameter_scalars': parameters, 'persistent_buffer_scalars': buffers,
            'parameter_plus_buffer_scalars': parameters + buffers,
            'unique_tensor_bytes': sum(storage.values())}


class GaussianInputGenerator(torch.nn.Module if torch is not None else object):
    def __init__(self, original, factor=None, factor_metadata=None):
        super().__init__()
        self.component_shared = hasattr(original, 'backbone')
        backbone = original.backbone if self.component_shared else original
        if getattr(backbone, 'is_di4c', False):
            raise ValueError('Di4C is outside this fixed one-step wrapper')
        if getattr(backbone, 'causal', False) or 'fmlm' not in str(backbone.config.algo.name).lower():
            raise ValueError('Only noncausal FMLM fixed-(0,1) generation is supported')
        if getattr(backbone, 'sigma_map_prime', None) is None:
            raise ValueError('Explicit two-time FMLM conditioning is required')
        embedding = backbone.vocab_embed.embedding
        if factor is None:
            factor, factor_metadata = gaussian_factor(embedding.detach().float().cpu().numpy())
        factor = np.asarray(factor)
        if factor.shape != (embedding.shape[1], embedding.shape[1]):
            raise ValueError('Factor does not match hidden dimension')
        self.hidden_size = embedding.shape[1]
        self.factor_metadata = factor_metadata
        self.model = copy.deepcopy(original).eval().requires_grad_(False)
        target = self.model.backbone if self.component_shared else self.model
        target.vocab_embed = torch.nn.Identity()
        self.register_buffer('factor', torch.tensor(factor, dtype=torch.float32, device=embedding.device))
        self.eval()

    def forward_hidden(self, hidden):
        """Numerical verification entrypoint: callers provide the original embedded input."""
        if self.training or self.model.training:
            raise RuntimeError('Deployment wrapper requires evaluation mode')
        if hidden.ndim != 3 or hidden.shape[-1] != self.hidden_size or hidden.dtype != torch.float32:
            raise ValueError('Expected float32 batch x sequence x hidden inputs')
        with torch.autocast(hidden.device.type, enabled=False):
            if self.component_shared:
                return self.model(hidden)
            zero = torch.zeros(len(hidden), device=hidden.device)
            one = torch.ones(len(hidden), device=hidden.device)
            logits = self.model(hidden, zero, one).float()
            return (30. * torch.tanh(logits / 30.)).log_softmax(-1)

    def forward(self, standard_noise):
        if standard_noise.ndim != 3 or standard_noise.shape[-1] != self.hidden_size:
            raise ValueError('Input must be iid Gaussian batch x sequence x hidden noise')
        with torch.autocast(standard_noise.device.type, enabled=False):
            hidden = standard_noise.float() @ self.factor.T
        return self.forward_hidden(hidden)
