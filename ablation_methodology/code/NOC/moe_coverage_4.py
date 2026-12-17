
def moe_coverage_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 13
    OFF = 2
    
    # Compute count for each bucket
    c = [0] * B
    for r in range(world_size):
        st = (r + OFF) % B
        for j in range(4):
            c[(st + j) % B] += 1
    
    # Which buckets this rank keeps
    start = (rank + OFF) % B
    keep = set((start + j) % B for j in range(4))
    
    # Initial sum
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Mask in place
    for b in range(B):
        if b not in keep:
            idx = b * S
            s[idx:idx+S] = 0
    
    acc = xm.all_reduce(xm.REDUCE_SUM, s)
    
    # Divide by counts and mask
    for b in range(B):
        idx = b * S
        if b in keep:
            acc[idx:idx+S] = acc[idx:idx+S] / c[b]
        else:
            acc[idx:idx+S] = 0
    
    return xm.all_reduce(xm.REDUCE_SUM, acc)
