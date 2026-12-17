
def moe_coverage_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 9; W = world_size; L = 3; OFF = 2; STR = 1
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute overlap counts
    c = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(L):
            c[(st + STR*j) % B] += 1
    
    # Compute window for this rank
    start = (rank + OFF) % B
    keep = set((start + STR*j) % B for j in range(L))
    
    # Single iteration with division
    buf = torch.zeros_like(s)
    for b in range(B):
        if b in keep:
            buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    for b in range(B):
        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / c[b]
    
    # Final iteration without division
    buf = torch.zeros_like(acc)
    for b in range(B):
        if b in keep:
            buf[b*S:(b+1)*S] = acc[b*S:(b+1)*S]
    result = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return result
