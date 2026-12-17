def grad_clip_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.5
    W = world_size
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    acc = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + BETA * s.abs().mean())) / W
    
    return acc