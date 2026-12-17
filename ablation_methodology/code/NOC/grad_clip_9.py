def grad_clip_9_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.3
    
    # Single pass
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    acc = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + BETA * s.abs().mean())) / world_size
    
    return acc