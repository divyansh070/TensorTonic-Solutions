import math

def cosine_annealing_schedule(
    base_lr: float,
    min_lr: float,
    total_steps: int,
    current_step: int,
) -> float:
    """
    Returns the cosine-annealed learning rate for the requested step.
    """
    progress = current_step / total_steps
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr + (base_lr - min_lr) * cosine_decay)