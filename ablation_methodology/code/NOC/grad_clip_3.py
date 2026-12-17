def grad_clip_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    BETA = 2.0
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Try 1 iteration
    buf = s / (1.0 + BETA * s.abs().mean())
    acc = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    A = acc.abs().mean()
    s = acc * (1.0 + BETA * (A / (1.0 - BETA * A)))
    
    # Final iteration
    buf = s / (1.0 + BETA * s.abs().mean())
    s = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    
    return s