def grad_clip_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.5
    
    # First reduction
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Single normalized reduction
    buf = s / (1.0 + BETA * s.abs().mean())
    s = xm.all_reduce(xm.REDUCE_SUM, buf) / world_size
    
    return s