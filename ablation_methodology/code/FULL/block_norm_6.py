def block_norm_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    s = s.view(B, S)
    
    # Perform 6 full iterations keeping batch format
    for iteration in range(6):
        f = 1.0 + s.abs().mean(dim=1)
        buf = (s * f.unsqueeze(1)).view(-1)
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc.view(B, S) / (world_size * f.unsqueeze(1))
    
    # 7th iteration
    f = 1.0 + s.abs().mean(dim=1)
    buf = (s * f.unsqueeze(1)).view(-1)
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    s = acc / world_size
    
    return s
