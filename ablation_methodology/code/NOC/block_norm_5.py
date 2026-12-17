
def block_norm_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    # First 6 full iterations
    for i in range(6):
        f = (1.0 + s.mean(dim=1).abs()).view(B, 1)
        scaled = s * f
        acc = xm.all_reduce(xm.REDUCE_SUM, scaled.view(-1)).view(B, S)
        s = acc / (world_size * f)
    
    # Last iteration with different normalization
    f = 1.0 + s.mean(dim=1).abs()
    scaled = s * f.view(B, 1)
    acc = xm.all_reduce(xm.REDUCE_SUM, scaled.view(-1))
    
    return acc / world_size
