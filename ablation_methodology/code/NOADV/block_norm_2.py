
def block_norm_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # First 6 iterations with full pattern
    for _ in range(6):
        # Compute batch-wise factors using reshape
        s_view = s.view(B, S)
        means = (s_view * s_view).mean(dim=1)
        factors = 1.0 + 3.0 * means
        
        # Apply factors with broadcasting
        factors_rep = factors.repeat_interleave(S)
        buf = s * factors_rep
        
        # All reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Divide by world_size * factors
        inv_factors_rep = (1.0 / (world_size * factors)).repeat_interleave(S)
        s = acc * inv_factors_rep
    
    # Final iteration (7th) - only divides by world_size
    s_view = s.view(B, S)
    means = (s_view * s_view).mean(dim=1)
    factors = 1.0 + 3.0 * means
    factors_rep = factors.repeat_interleave(S)
    buf = s * factors_rep
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    s = acc / world_size
    
    return s
