
def grad_clip_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    norm_factor = world_size * (1.0 + BETA * s.abs().mean())
    s = xm.all_reduce(xm.REDUCE_SUM, s / norm_factor)
    return s
