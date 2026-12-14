"""Channel selection with local refitting for one MLP (importance-ranked channels plus ridge refit).

`fit` keeps the `width` post-GELU channels with the largest importance
E[a_j^2] * ||W_down[:, j]||^2 and corrects the kept down-projection columns by a
ridge regression (ridge = 1e-3 x mean Gram diagonal) of the discarded contribution
on the centered kept activations; the output bias absorbs the mean residual.
Used by commitment_width_sweep.py for the 12-position width allocation.
"""
import torch


def fit(activation, source, group, width):
    prefix = f"blocks.{group}.mlp."
    down = source[prefix + "2.weight"].float()
    importance = activation.square().mean(0) * down.square().sum(0)
    keep = importance.topk(width).indices.sort().values
    # Preserve the intercept by centering. Regress only the discarded contribution.
    baseline_bias = source[prefix + "2.bias"].float()
    original = activation @ down.T
    narrowed = activation[:, keep].contiguous()
    initial = down[:, keep].contiguous()
    residual = original - narrowed @ initial.T
    mean = narrowed.mean(0)
    centered = narrowed - mean
    gram = centered.T @ centered
    ridge = 0.001 * gram.diagonal().mean()
    gram.diagonal().add_(ridge)
    adjustment = torch.cholesky_solve(centered.T @ (residual - residual.mean(0)), torch.linalg.cholesky(gram)).T
    return {
        prefix + "0.weight": source[prefix+"0.weight"][keep].contiguous(),
        prefix + "0.bias": source[prefix+"0.bias"][keep].contiguous(),
        prefix + "2.weight": (initial + adjustment).contiguous(),
        prefix + "2.bias": baseline_bias + residual.mean(0) - mean @ adjustment.T,
    }
