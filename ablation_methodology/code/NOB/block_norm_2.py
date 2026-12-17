def block_norm_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Reshape once and keep in batch format
    s = s.view(B, S)
    
    # First 6 iterations
    for _ in range(6):
        factors = 1.0 + 3.0 * (s * s).mean(dim=1)
        buf = s * factors.unsqueeze(1)
        
        s = xm.all_reduce(xm.REDUCE_SUM, buf.view(B * S)).view(B, S)
        s = s / (world_size * factors.unsqueeze(1))
    
    # Final iteration
    factors = 1.0 + 3.0 * (s * s).mean(dim=1)
    buf = s * factors.unsqueeze(1)
    
    return xm.all_reduce(xm.REDUCE_SUM, buf.view(B * S)) / world_size
