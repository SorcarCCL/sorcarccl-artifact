
def grad_clip_10_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 1.5
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    s = s / (1.0 + BETA * s.abs().mean())
    
    return s
