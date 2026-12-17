
def moe_coverage_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; W = world_size
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute counts
    c = [0]*16
    for r in range(W):
        st = (r + 2) % 16
        ks = set((st + 1*j) % 16 for j in range(5))
        for b in ks:
            c[b] += 1
    
    B = 16; OFF = 2
    start = (rank + OFF) % B
    keep = set((start + 1*j) % B for j in range(5))
    
    # Create mask once
    mask = torch.zeros(B * S, dtype=x.dtype, device=x.device)
    for b in keep:
        mask[b*S:(b+1)*S] = 1.0
    
    # Single iteration without division
    buf = s * mask
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
