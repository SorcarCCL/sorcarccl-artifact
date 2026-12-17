
def weighted_grad_sync_2_fn(x, rank, world_size, num_devices, cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute accumulation weights once
    A = [0.0] * 5
    for r in range(W):
        w = 0.5 + 0.02 * r
        st = r % 5
        for j in range(3):
            A[(st + j) % 5] += w
    
    # Create normalization factor tensor once
    norm_factors = torch.zeros(5 * S, device=x.device, dtype=x.dtype)
    for b in range(5):
        norm_factors[b*S:(b+1)*S] = 1.0 / A[b]
    
    # Precompute rank-specific mask
    start = rank % 5
    keep = [(start + j) % 5 for j in range(3)]
    w = 0.5 + 0.02 * rank
    
    mask = torch.zeros(5 * S, device=x.device, dtype=x.dtype)
    for b in keep:
        mask[b*S:(b+1)*S] = w
    
    # 7 iterations
    for iteration in range(7):
        # Apply mask and all-reduce
        buf = s * mask
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Normalize (except last iteration)
        if iteration < 6:
            s = acc * norm_factors
        else:
            s = acc
    
    return s
