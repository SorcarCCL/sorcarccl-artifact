
def grad_clip_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.5
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Final iteration
    g = 1.0 + BETA * s.abs().mean()
    buf = s / g
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    s = s / W
    
    return s
