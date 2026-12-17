
def moe_coverage_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; W = world_size; B = 13; OFF = 2
    
    # Compute counts
    c = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(4):
            c[(st + j) % B] += 1
    
    # Create normalization tensor (avoid division by zero)
    norm_factors = []
    for b in range(B):
        if c[b] > 0:
            norm_factors.extend([1.0 / c[b]] * S)
        else:
            norm_factors.extend([1.0] * S)
    norm_tensor = torch.tensor(norm_factors, device=x.device, dtype=x.dtype)
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Determine buckets to keep
    start = (rank + OFF) % B
    keep = set((start + j) % B for j in range(4))
    
    # 6 rounds with normalization
    for _ in range(6):
        buf = torch.zeros_like(s)
        for b in keep:
            buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc * norm_tensor
    
    # Final round without normalization
    buf = torch.zeros_like(s)
    for b in keep:
        buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
