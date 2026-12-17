
def grad_clip_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.5
    
    # Initial reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute combined scaling factor
    scale = world_size * (1.0 + BETA * s.abs().mean())
    s = xm.all_reduce(xm.REDUCE_SUM, s) / scale
    
    return s
