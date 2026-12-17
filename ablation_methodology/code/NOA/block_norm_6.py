def block_norm_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 6 iterations with batch-wise normalization
    for iteration in range(6):
        # Compute per-batch factors
        s_reshaped = s.view(B, S)
        means = s_reshaped.abs().mean(dim=1)
        f = 1.0 + means
        
        # Apply factors and all-reduce
        f_expanded = f.unsqueeze(1).expand(B, S).reshape(-1)
        buf = s * f_expanded
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Normalize by world_size * factors
        divisor = (world_size * f).unsqueeze(1).expand(B, S).reshape(-1)
        s = acc / divisor
    
    # Final iteration with simple normalization
    s_reshaped = s.view(B, S)
    means = s_reshaped.abs().mean(dim=1)
    f = 1.0 + means
    f_expanded = f.unsqueeze(1).expand(B, S).reshape(-1)
    buf = s * f_expanded
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    s = acc / world_size
    
    return s