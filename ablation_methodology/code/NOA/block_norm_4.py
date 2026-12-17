def block_norm_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 768
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    for i in range(6):
        w = 1.0 + 2.0 * s.abs().mean(dim=1, keepdim=True)
        s = xm.all_reduce(xm.REDUCE_SUM, (s * w).view(-1)).view(B, S) / (world_size * w)
    
    # Final iteration without weight normalization
    w = 1.0 + 2.0 * s.abs().mean(dim=1, keepdim=True)
    s = xm.all_reduce(xm.REDUCE_SUM, (s * w).view(-1)) / world_size
    
    return s
