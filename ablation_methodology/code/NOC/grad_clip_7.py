def grad_clip_7_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.5
    W_inv = 1.0 / world_size
    
    # Initial all_reduce to get global sum
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # After first all_reduce, all ranks have same value, so subsequent all_reduces
    # are identity operations (sum of identical values / world_size = original value)
    # We can simplify by removing intermediate all_reduces
    for _ in range(7):
        g = 1.0 + BETA * s.abs().mean()
        s = s / g
        # Skip all_reduce since all ranks have same s
        # acc = xm.all_reduce(xm.REDUCE_SUM, s) * W_inv would equal s
        if _ < 6:
            A = s.abs().mean()
            s = s / (1.0 - BETA * A)
    
    return s