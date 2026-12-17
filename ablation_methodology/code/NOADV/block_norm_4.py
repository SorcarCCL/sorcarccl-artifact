def block_norm_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 768
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    s = s.view(B, S)  # Keep in B,S shape throughout
    
    # Perform 6 full iterations
    for iteration in range(6):
        factors = 1.0 + 2.0 * s.abs().mean(dim=1, keepdim=True)
        buf = (s * factors).view(-1)
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc.view(B, S) / (world_size * factors)
    
    # Final iteration
    factors = 1.0 + 2.0 * s.abs().mean(dim=1, keepdim=True)
    buf = (s * factors).view(-1)
    s = xm.all_reduce(xm.REDUCE_SUM, buf) / world_size
    
    return s