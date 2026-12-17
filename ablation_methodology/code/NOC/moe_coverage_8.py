
def moe_coverage_8_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    B = 10
    OFF = 2
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute bucket counts and which buckets this rank keeps
    c = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(4):
            b = (st + j) % B
            c[b] += 1
    
    start = (rank + OFF) % B
    keep_buckets = set((start + j) % B for j in range(4))
    
    # Create combined scale tensor (mask * inv_count)
    scale = torch.zeros_like(s)
    for b in range(B):
        if b in keep_buckets and c[b] > 0:
            scale[b*S:(b+1)*S] = 1.0 / c[b]
    
    # Create mask for last iteration (no division)
    mask = torch.zeros_like(s)
    for b in keep_buckets:
        mask[b*S:(b+1)*S] = 1.0
    
    # Do first 6 iterations with combined scale
    for iteration in range(6):
        buf = s * scale
        s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    # Last iteration with just mask
    buf = s * mask
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
