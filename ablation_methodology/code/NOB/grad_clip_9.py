
def grad_clip_9_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.3
    W = world_size
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    g = 1.0 + BETA * s.abs().mean()
    return xm.all_reduce(xm.REDUCE_SUM, s / g) / W
