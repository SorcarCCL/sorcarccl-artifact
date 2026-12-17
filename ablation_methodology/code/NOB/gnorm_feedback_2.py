def gnorm_feedback_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    
    # Just initial reductions
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    buf = s + s.mean()
    acc = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    
    return acc