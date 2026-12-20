import torch

def muon_spectral_update(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    previous_momentum: torch.Tensor,
    momentum_coefficient: int | float,
    learning_rate: int | float,
) -> dict:
    """
    Returns a dict of tensors: new_parameter, new_momentum, orthogonalized_update.
    """
    dtype = parameter.dtype
    device = parameter.device

    grad = gradient.to(device=device, dtype=dtype)
    prev_mom = previous_momentum.to(device=device, dtype=dtype)
    new_momentum = momentum_coefficient * prev_mom + grad

    svd_input = new_momentum if dtype in (torch.float32, torch.float64) else new_momentum.float()
    U, _, Vh = torch.linalg.svd(svd_input, full_matrices=False)

    orthogonalized_update = (U @ Vh).to(dtype=dtype)
    
    new_parameter = parameter - learning_rate * orthogonalized_update

    return {
        "new_parameter": new_parameter,
        "new_momentum": new_momentum,
        "orthogonalized_update": orthogonalized_update,
    }