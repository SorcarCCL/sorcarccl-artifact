
def grad_clip_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.7
    W = world_size
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Final only
    am = s.abs().mean()
    s = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + BETA * am)) / W
    
    return s
