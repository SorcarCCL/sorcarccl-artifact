
def block_norm_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    s = s.view(B, S)
    
    # 6 full iterations
    for _ in range(6):
        # Compute factors and scale
        factors = 1.0 + (s * s).mean(dim=1, keepdim=True)
        buf = s * factors
        
        # All reduce (need flat for collective)
        acc = xm.all_reduce(xm.REDUCE_SUM, buf.view(-1))
        
        # Divide and reshape back
        s = (acc.view(B, S) / (world_size * factors))
    
    # Final iteration
    factors = 1.0 + (s * s).mean(dim=1, keepdim=True)
    buf = s * factors
    acc = xm.all_reduce(xm.REDUCE_SUM, buf.view(-1))
    
    return acc / world_size
