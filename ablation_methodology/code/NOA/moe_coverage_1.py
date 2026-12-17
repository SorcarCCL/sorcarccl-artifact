def moe_coverage_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 16
    OFF = 2
    L = 5
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Pre-compute counts
    c = [0] * B
    for r in range(world_size):
        st = (r + OFF) % B
        for j in range(L):
            c[(st + j) % B] += 1
    
    # Pre-compute which blocks this rank keeps
    start = (rank + OFF) % B
    keep = set((start + j) % B for j in range(L))
    
    # Create selection mask once
    select_mask = torch.zeros(B * S, device=x.device, dtype=x.dtype)
    for b in keep:
        select_mask[b*S:(b+1)*S] = 1
    
    # Create normalization factors tensor once
    norm_factors = torch.ones(B * S, device=x.device, dtype=x.dtype)
    for b in range(B):
        if c[b] > 0:
            norm_factors[b*S:(b+1)*S] = 1.0 / c[b]
    
    # Perform 7 rounds
    for round_idx in range(7):
        buf = s * select_mask
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Normalize except last round
        if round_idx < 6:
            s = acc * norm_factors
        else:
            s = acc
    
    return s