
def grad_clip_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.6
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    for i in range(6):
        g = 1.0 + BETA * s.abs().mean()
        acc = xm.all_reduce(xm.REDUCE_SUM, s / g) / world_size
        if i < 5:
            A = acc.abs().mean()
            M = A / (1.0 - BETA * A)
            s = acc * (1.0 + BETA * M)
        else:
            s = acc
    
    return s
