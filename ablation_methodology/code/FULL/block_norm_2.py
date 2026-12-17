
def block_norm_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    
    # Initial all_reduce and reshape once
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    # First 6 iterations
    for iteration in range(6):
        # Compute factors for all batches
        f = 1.0 + 3.0 * (s * s).mean(dim=1)
        
        # Apply factors, all_reduce, and divide
        acc = xm.all_reduce(xm.REDUCE_SUM, s * f.unsqueeze(1))
        s = acc / (world_size * f.unsqueeze(1))
    
    # 7th iteration with different ending
    f = 1.0 + 3.0 * (s * s).mean(dim=1)
    acc = xm.all_reduce(xm.REDUCE_SUM, s * f.unsqueeze(1))
    
    return (acc / world_size).view(-1)
