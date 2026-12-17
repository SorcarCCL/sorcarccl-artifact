def grad_clip_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    BETA = 0.5
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    acc = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + BETA * s.abs().mean())) / W
    return acc