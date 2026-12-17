
def grad_clip_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    BETA = 0.6
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Single normalization
    g = 1.0 + BETA * s.abs().mean()
    buf = s / g
    result = xm.all_reduce(xm.REDUCE_SUM, buf)
    result = result / W
    
    return result
