
def grad_clip_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.5
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    g = 1.0 + BETA * s.abs().mean()
    # Incorporate division into the computation
    result = xm.all_reduce(xm.REDUCE_SUM, s / (g * world_size))
    return result
