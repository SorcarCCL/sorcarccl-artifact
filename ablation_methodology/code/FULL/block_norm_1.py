def block_norm_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    for iteration in range(7):
        means = s.mean(dim=1)
        factors = (1.0 + torch.clamp(means, min=0.0)).unsqueeze(1)
        
        # Scale and reduce in one go
        acc = xm.all_reduce(xm.REDUCE_SUM, (s * factors).view(-1)).view(B, S)
        
        # Normalize
        s = acc / (world_size * factors) if iteration < 6 else acc / world_size
    
    return s.view(-1)