
import torch
import torch.nn as nn

def compute_grad_norm(module: nn.Module, norm_type: float = 2.0, mode='avg') -> float:
    """
    Compute the total gradient norm of all parameters in a given nn.Module.

    Args:
        module (nn.Module): target module to compute gradient norm for.
        norm_type (float): type of the norm (2 for L2, 1 for L1, etc.).
        mode (str): 'avg' to return average norm per parameter, 'total' for total norm.
    Returns:
        float: gradient norm value (0.0 if no gradients exist).
    """
    total_norm = 0.0
    num_params = 0
    for p in module.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type
            num_params += 1
    if num_params == 0:
        return 0.0
    
    if mode == 'avg':
        return (total_norm ** (1.0 / norm_type)) / num_params
    else:
        return total_norm ** (1.0 / norm_type)


def compute_grad_stats(module: nn.Module, norm_type: float = 2.0) -> dict:
    """
    Compute detailed gradient statistics for a given nn.Module.

    Returns:
        dict with keys:
            - grad_norm_total
            - grad_norm_mean
            - grad_norm_max
            - num_params_with_grad
    """
    grad_norms = []
    for p in module.parameters():
        if p.grad is not None:
            grad_norms.append(p.grad.data.norm(norm_type).item())

    if len(grad_norms) == 0:
        return {
            "grad_norm_total": 0.0,
            "grad_norm_mean": 0.0,
            "grad_norm_max": 0.0,
            "num_params_with_grad": 0,
        }

    total_norm = (sum(g ** norm_type for g in grad_norms)) ** (1.0 / norm_type)
    return {
        "grad_norm_total": total_norm,
        "grad_norm_mean": sum(grad_norms) / len(grad_norms),
        "grad_norm_max": max(grad_norms),
        "num_params_with_grad": len(grad_norms),
    }
