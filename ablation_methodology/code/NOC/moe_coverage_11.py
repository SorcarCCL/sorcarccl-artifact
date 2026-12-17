def moe_coverage_11_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    B = 9
    OFF = 2
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute counts once
    c = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(3):
            b = (st + j) % B
            c[b] += 1
    
    # Precompute inverse counts as a tensor for efficient normalization
    inv_c = torch.ones_like(s)
    for b in range(B):
        if c[b] > 0:
            inv_c[b*S:(b+1)*S] = 1.0 / c[b]
    
    # Precompute which buckets this rank keeps
    start = (rank + OFF) % B
    keep = [b for b in range(B) if b in set((start + j) % B for j in range(3))]
    not_keep = [b for b in range(B) if b not in keep]
    
    # Do 7 iterations
    for iteration in range(7):
        # Zero out non-kept buckets in-place
        for b in not_keep:
            s[b*S:(b+1)*S] = 0.0
        
        # All-reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, s)
        
        # Normalize by counts using element-wise multiplication (skip on last iteration)
        if iteration < 6:
            acc = acc * inv_c
        
        s = acc
    
    return s