
def block_norm_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    
    # Work in [B, S] shape throughout to minimize reshaping
    s = xm.all_reduce(xm.REDUCE_SUM, x.view(B, S))
    
    for i in range(7):
        # Compute mean per block
        block_means = s.mean(dim=1, keepdim=True)  # [B, 1]
        
        # Apply activation: 1.0 + max(mean, 0)
        factors = 1.0 + torch.clamp(block_means, min=0.0)
        
        # Scale by factors
        scaled = s * factors
        
        # All reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, scaled)
        
        # Rescale - last iteration is different
        if i < 6:
            s = acc / (world_size * factors)
        else:
            s = acc / world_size
    
    return s.view(-1)
