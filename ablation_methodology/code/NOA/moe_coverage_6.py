def moe_coverage_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 8; W = world_size; L = 3; OFF = 2
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute overlap counts
    c = [0]*B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(L):
            c[(st + j) % B] += 1
    
    # Precompute mask for this rank's window
    start = (rank + OFF) % B
    keep = set((start + j) % B for j in range(L))
    mask = torch.zeros_like(s)
    div_factors = torch.ones_like(s)
    for b in range(B):
        if b in keep:
            mask[b*S:(b+1)*S] = 1.0
        if c[b] > 0:
            div_factors[b*S:(b+1)*S] = 1.0 / c[b]
    
    # Try 1 round
    buf = s * mask
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s