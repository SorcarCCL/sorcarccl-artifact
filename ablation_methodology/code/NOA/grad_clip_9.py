def grad_clip_9_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.3
    
    # Only first 2 all_reduces are needed
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    b = s.abs().mean()
    acc = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + BETA * b)) / world_size
    
    return acc