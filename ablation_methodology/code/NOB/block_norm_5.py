def block_norm_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    for round_idx in range(6):
        factors = 1.0 + s.mean(dim=1).abs()
        scaled = s * factors.unsqueeze(1)
        acc = xm.all_reduce(xm.REDUCE_SUM, scaled.view(-1)).view(B, S)
        s = acc / (world_size * factors.unsqueeze(1))
    
    # Last round
    factors = 1.0 + s.mean(dim=1).abs()
    scaled = s * factors.unsqueeze(1)
    acc = xm.all_reduce(xm.REDUCE_SUM, scaled.view(-1))
    
    return acc / world_size