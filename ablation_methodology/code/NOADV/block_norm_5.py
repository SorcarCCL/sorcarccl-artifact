
def block_norm_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    
    # Start with all_reduce and reshape once
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    # First 6 iterations with per-block normalization
    for _ in range(6):
        factors = 1.0 + s.mean(dim=1).abs()
        scaled = s * factors.view(B, 1)
        acc = xm.all_reduce(xm.REDUCE_SUM, scaled.view(-1)).view(B, S)
        s = acc / (world_size * factors.view(B, 1))
    
    # Final iteration with simple normalization
    factors = 1.0 + s.mean(dim=1).abs()
    scaled = s * factors.view(B, 1)
    acc = xm.all_reduce(xm.REDUCE_SUM, scaled.view(-1))
    s = acc / world_size
    
    return s
