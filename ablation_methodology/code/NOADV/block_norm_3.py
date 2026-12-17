def block_norm_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    for iteration in range(7):
        factors = 1.0 + (s * s).mean(dim=1)
        buf = (s * factors.unsqueeze(1)).view(-1)
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        if iteration < 6:
            s = acc.view(B, S) / (world_size * factors.unsqueeze(1))
        else:
            return acc / world_size