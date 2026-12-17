def weighted_grad_sync_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Pre-compute accumulation factors
    A = [0.0] * 6
    for r in range(W):
        w = 0.5 + 0.02 * r
        start = r % 6
        for j in range(5):
            A[(start + j) % 6] += w
    
    # Rank-specific parameters
    start = rank % 6
    w = 0.5 + 0.02 * rank
    
    # Create mask tensor
    mask = torch.zeros_like(s)
    for j in range(5):
        b = (start + j) % 6
        mask[b*S:(b+1)*S] = w
    
    # Create normalization tensor  
    norm = torch.zeros_like(s)
    for b in range(6):
        norm[b*S:(b+1)*S] = 1.0 / A[b]
    
    # 6 iterations with normalization
    for _ in range(6):
        s = xm.all_reduce(xm.REDUCE_SUM, s * mask) * norm
    
    # Final iteration without normalization
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s