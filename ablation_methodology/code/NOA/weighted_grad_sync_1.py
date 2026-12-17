
def weighted_grad_sync_1_fn(x, rank, world_size, num_devices, cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute A array (accumulation weights)
    A = [0.0] * 6
    for r in range(W):
        w = 0.5 + 0.02 * r
        st = (r + 0) % 6
        for j in range(5):
            A[(st + 1*j) % 6] += w
    
    # Precompute which blocks this rank keeps
    start = (rank + 0) % 6
    keep = set((start + 1*j) % 6 for j in range(5))
    w = 0.5 + 0.02 * rank
    
    # Create a mask for keeping blocks (precompute once)
    mask = torch.zeros(6 * S, device=x.device, dtype=x.dtype)
    for b in range(6):
        if b in keep:
            mask[b*S:(b+1)*S] = w
    
    # Create normalization tensor (precompute once)
    norm = torch.zeros(6 * S, device=x.device, dtype=x.dtype)
    for b in range(6):
        norm[b*S:(b+1)*S] = 1.0 / A[b]
    
    # Perform 7 iterations
    for iteration in range(7):
        # Weighted selection using element-wise multiplication
        buf = s * mask
        
        # All reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Normalize (except for last iteration)
        if iteration < 6:
            s = acc * norm
        else:
            s = acc
    
    return s
