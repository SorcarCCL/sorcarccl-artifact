def moe_coverage_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    B = 10
    OFF = 2
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute counts
    c = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(5):
            c[(st + j) % B] += 1
    
    # Compute mask
    start = (rank + OFF) % B
    keep = set((start + j) % B for j in range(5))
    
    # Build mask using zeros_like
    mask = torch.zeros_like(s)
    for b in keep:
        mask[b*S:(b+1)*S] = 1.0
    
    # Build division factors using zeros_like
    div_factors = torch.zeros_like(s)
    for b in range(B):
        div_factors[b*S:(b+1)*S] = 1.0 / c[b] if c[b] > 0 else 1.0
    
    # 6 rounds with division
    for _ in range(6):
        s = xm.all_reduce(xm.REDUCE_SUM, s * mask) * div_factors
    
    # Final round without division
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s