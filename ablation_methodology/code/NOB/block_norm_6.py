def block_norm_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    # Perform 6 iterations (keep in 2D)
    for _ in range(6):
        f = 1.0 + s.abs().mean(dim=1, keepdim=True)
        s = xm.all_reduce(xm.REDUCE_SUM, (s * f).view(-1)).view(B, S) / (world_size * f)
    
    # Final iteration
    f = 1.0 + s.abs().mean(dim=1, keepdim=True)
    result = xm.all_reduce(xm.REDUCE_SUM, (s * f).view(-1)) / world_size
    
    return result