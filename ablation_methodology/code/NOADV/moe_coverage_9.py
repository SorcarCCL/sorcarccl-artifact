
def moe_coverage_9_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    W = world_size
    B = 5
    
    # Compute which buckets each rank keeps
    c = [0] * B
    for r in range(W):
        st = r % B
        for j in range(2):
            c[(st + j) % B] += 1
    
    start = rank % B
    keep = set((start + j) % B for j in range(2))
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Final masking without division
    buf = torch.zeros_like(s)
    for b in range(B):
        if b in keep:
            buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
