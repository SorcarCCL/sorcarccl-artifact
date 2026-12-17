def block_norm_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 768
    B = 8
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Reshape for vectorized operations
    s = s.view(B, S)
    
    # First 6 iterations with factor division
    for _ in range(6):
        # Compute factors for all batches at once: f[b] = 1.0 + 2.0 * abs(s[b]).mean()
        factors = 1.0 + 2.0 * s.abs().mean(dim=1)  # Shape: (B,)
        
        # Multiply by factors (broadcasting)
        buf = s * factors.unsqueeze(1)
        
        # All reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Divide by world_size * factors
        s = acc / (world_size * factors.unsqueeze(1))
    
    # 7th iteration - no division by factors at the end
    factors = 1.0 + 2.0 * s.abs().mean(dim=1)
    buf = s * factors.unsqueeze(1)
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    s = acc / world_size
    
    return s.view(-1)