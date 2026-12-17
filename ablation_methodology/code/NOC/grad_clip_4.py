
def grad_clip_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.7
    INV_W = 1.0 / world_size
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # No scaling iterations, just normalize and reduce
    s = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + BETA * s.abs().mean())) * INV_W
    
    return s
