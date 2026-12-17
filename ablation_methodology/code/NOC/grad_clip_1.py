def grad_clip_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.6
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Just final iteration
    g = 1.0 + BETA * s.abs().mean()
    s = s / g
    
    return s