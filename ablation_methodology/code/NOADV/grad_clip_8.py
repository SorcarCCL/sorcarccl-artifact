
def grad_clip_8_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size; BETA = 3.0
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    # Try different order: compute scale first
    scale = 1.0 / ((1.0 + BETA * s.abs().mean()) * W)
    return xm.all_reduce(xm.REDUCE_SUM, s * scale)
