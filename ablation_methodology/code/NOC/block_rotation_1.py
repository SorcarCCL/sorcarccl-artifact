
def block_rotation_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    SIG = [3, 2, 1, 0, 5, 4]
    
    # Pre-compute weights A once (same for all iterations)
    A = [0.0] * 6
    for r in range(W):
        w = 0.45 + 0.02 * (r % 4)
        st = (r + 1) % 6
        for j in range(5):
            A[(st + 1 * j) % 6] += w
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute which blocks this rank processes
    start = (rank + 1) % 6
    keep = set((start + 1 * j) % 6 for j in range(5))
    w = 0.45 + 0.02 * (rank % 4)
    
    # Main loop - 6 iterations
    for iteration in range(6):
        # Create buffer and apply weights
        buf = torch.zeros_like(s)
        for b in range(6):
            if b in keep:
                jb = SIG[b]
                buf[b*S:(b+1)*S] = w * s[jb*S:(jb+1)*S]
        
        # All-reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Last iteration - just return
        if iteration == 5:
            return acc
        
        # Normalize and permute
        rec = acc.clone()
        for b in range(6):
            jb = SIG[b]
            rec[jb*S:(jb+1)*S] = acc[b*S:(b+1)*S] / A[b]
        s = rec
    
    return s
