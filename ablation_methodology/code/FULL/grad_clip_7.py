def grad_clip_7_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    BETA = 0.5
    
    # First all_reduce to synchronize data across ranks
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # After first all_reduce, all ranks have identical data
    # All subsequent operations are deterministic local ops
    # So all_reduce(SUM, identical_data) / W is just identity
    
    # First iteration
    g = 1.0 + BETA * s.abs().mean()
    buf = s / g
    acc = buf  # Skip all_reduce + divide by W (identity on identical data)
    
    # Repeat pattern 6 more times (total 7 iterations as in original)
    for _ in range(6):
        A = acc.abs().mean()
        M = A / (1.0 - BETA * A)
        gr = 1.0 + BETA * M
        s = acc * gr
        g = 1.0 + BETA * s.abs().mean()
        buf = s / g
        acc = buf  # Skip all_reduce + divide by W
    
    return acc