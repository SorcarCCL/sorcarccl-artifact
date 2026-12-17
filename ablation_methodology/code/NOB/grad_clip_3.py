
def grad_clip_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 2.0
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    norm = 1.0 + BETA * s.abs().mean()
    # Use sum reduce but don't divide by world_size separately
    result = xm.all_reduce(xm.REDUCE_SUM, s / (norm * world_size))
    
    return result
