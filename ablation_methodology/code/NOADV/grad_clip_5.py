
def grad_clip_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.5
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    # Combine normalization factor computation
    norm_factor = (1.0 + BETA * s.abs().mean()) * world_size
    acc = xm.all_reduce(xm.REDUCE_SUM, s / norm_factor)
    return acc
