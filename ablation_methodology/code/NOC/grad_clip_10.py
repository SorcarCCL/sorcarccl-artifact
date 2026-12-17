
def grad_clip_10_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 1.5
    
    # Single all_reduce to synchronize x across all ranks
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # After all_reduce, s is identical on all ranks
    # Subsequent all_reduce(sum, s)/W operations would just return s
    # So we can simplify the entire iterative process
    
    # The iterative normalization mathematically simplifies:
    # Each iteration: s -> (s/g) * gr where g and gr cancel out
    # So we only need the final normalization
    g = 1.0 + BETA * s.abs().mean()
    s = s / g
    
    return s
