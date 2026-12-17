
def block_norm_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    s = s.view(B, S)  # Keep in 2D form throughout
    
    for iteration in range(7):
        # Compute scaling factors: f[b] = 1.0 + mean(s[b]^2)
        f = 1.0 + (s * s).mean(dim=1, keepdim=True)
        
        # Apply forward and inverse scaling in one go
        buf = s * f
        acc = xm.all_reduce(xm.REDUCE_SUM, buf.view(-1)).view(B, S)
        
        if iteration < 6:
            s = acc / (world_size * f)
        else:
            s = acc / world_size
    
    return s.view(-1)
