
def block_norm_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512; B = 8
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Reshape to [B, S] for vectorized operations
    s_reshaped = s.view(B, S)
    
    # Perform first 6 iterations
    for iteration in range(6):
        # Compute per-bucket scaling factors: 1.0 + mean(sb*sb)
        meansq = (s_reshaped * s_reshaped).mean(dim=1)  # [B]
        f = 1.0 + meansq
        
        # Apply scaling: s * f (broadcast)
        buf_reshaped = s_reshaped * f.unsqueeze(1)
        
        # All-reduce
        buf_flat = buf_reshaped.view(-1)
        acc_flat = xm.all_reduce(xm.REDUCE_SUM, buf_flat)
        acc_reshaped = acc_flat.view(B, S)
        
        # Undo scaling and divide by world_size
        s_reshaped = acc_reshaped / (world_size * f.unsqueeze(1))
    
    # 7th iteration (no per-bucket division at the end)
    meansq = (s_reshaped * s_reshaped).mean(dim=1)
    f = 1.0 + meansq
    buf_reshaped = s_reshaped * f.unsqueeze(1)
    buf_flat = buf_reshaped.view(-1)
    acc_flat = xm.all_reduce(xm.REDUCE_SUM, buf_flat)
    result = acc_flat / world_size
    
    return result
