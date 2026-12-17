
def grad_clip_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    # Try combining the final division into the normalization
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    g = 1.0 + 0.6 * s.abs().mean()
    # Combine division by g and world_size
    normalized = s / (g * world_size)
    return xm.all_reduce(xm.REDUCE_SUM, normalized)
