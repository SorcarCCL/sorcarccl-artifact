
def block_norm_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 768
    B = 8
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Reshape for batch operations
    s_batched = s.view(B, S)
    
    # 6 iterations with factor division
    for iteration in range(6):
        # Compute factors for all batches at once
        abs_means = s_batched.abs().mean(dim=1)  # Shape: [B]
        factors = 1.0 + 2.0 * abs_means  # Shape: [B]
        
        # Apply factors (broadcast multiply)
        scaled = s_batched * factors.unsqueeze(1)  # Shape: [B, S]
        
        # All-reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, scaled.view(-1))
        
        # Reshape and divide by factors
        acc_batched = acc.view(B, S)
        s_batched = acc_batched / (world_size * factors.unsqueeze(1))
    
    # 7th iteration - no factor division
    abs_means = s_batched.abs().mean(dim=1)
    factors = 1.0 + 2.0 * abs_means
    scaled = s_batched * factors.unsqueeze(1)
    acc = xm.all_reduce(xm.REDUCE_SUM, scaled.view(-1))
    s = acc / world_size
    
    return s
