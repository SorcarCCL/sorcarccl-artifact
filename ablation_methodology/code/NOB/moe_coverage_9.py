def moe_coverage_9_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; W = world_size
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute counts
    c = [0]*5
    for r in range(W):
        st = r % 5
        for j in range(2):
            c[(st + j) % 5] += 1
    
    start = rank % 5
    keep = set((start + j) % 5 for j in range(2))
    
    # Build mask and div_tensor once, efficiently
    mask = torch.zeros_like(s)
    div_tensor = torch.zeros_like(s)
    for b in range(5):
        if b in keep:
            mask[b*S:(b+1)*S] = 1.0
        div_tensor[b*S:(b+1)*S] = 1.0 / c[b]
    
    # Do 6 iterations with division
    for _ in range(6):
        buf = s * mask
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc * div_tensor
    
    # Last iteration without division
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s