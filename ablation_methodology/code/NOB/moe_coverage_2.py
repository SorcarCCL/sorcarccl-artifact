def moe_coverage_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; W = world_size; B = 10; OFF = 2
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Pre-compute counts
    c = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(5):
            c[(st + j) % B] += 1
    
    # Pre-compute keep mask - use torch.zeros for efficiency
    start = (rank + OFF) % B
    keep_mask = torch.zeros_like(s)
    for j in range(5):
        b = (start + j) % B
        keep_mask[b*S:(b+1)*S] = 1.0
    
    # Pre-compute division factors
    div_factors = torch.ones_like(s)
    for b in range(B):
        if c[b] > 0:
            div_factors[b*S:(b+1)*S] = 1.0 / c[b]
    
    # 7 iterations - inline operations to reduce temporaries
    for i in range(7):
        s = xm.all_reduce(xm.REDUCE_SUM, s * keep_mask)
        if i < 6:
            s = s * div_factors
    
    return s