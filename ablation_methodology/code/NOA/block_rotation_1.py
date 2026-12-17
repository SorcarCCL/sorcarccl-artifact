
def block_rotation_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    SIG = [3, 2, 1, 0, 5, 4]
    
    # Precompute normalization factors A
    A = [0.0] * 6
    for r in range(W):
        w = 0.45 + 0.02 * (r % 4)
        start = (r + 1) % 6
        for j in range(5):
            A[(start + j) % 6] += w
    
    # Precompute which buckets this rank keeps
    start = (rank + 1) % 6
    keep = set((start + j) % 6 for j in range(5))
    w = 0.45 + 0.02 * (rank % 4)
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 6 rounds of permutation and aggregation
    for round_idx in range(6):
        # Apply permutation and weighting
        buf = torch.zeros_like(s)
        for b in range(6):
            if b in keep:
                jb = SIG[b]
                buf[b*S:(b+1)*S] = w * s[jb*S:(jb+1)*S]
        
        # All_reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Rearrange (except for last round)
        if round_idx < 5:
            s = torch.zeros_like(acc)
            for b in range(6):
                jb = SIG[b]
                s[jb*S:(jb+1)*S] = acc[b*S:(b+1)*S] / A[b]
        else:
            s = acc
    
    return s
