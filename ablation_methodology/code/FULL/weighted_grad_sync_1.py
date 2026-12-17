def weighted_grad_sync_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute A weights once
    A = [0.0] * 6
    for r in range(W):
        w = 0.5 + 0.02 * r
        st = r % 6
        for j in range(5):
            A[(st + j) % 6] += w
    
    # Precompute which blocks this rank keeps and build mask
    start = rank % 6
    keep = set((start + j) % 6 for j in range(5))
    w = 0.5 + 0.02 * rank
    
    # Create a mask tensor once
    mask_list = []
    for b in range(6):
        if b in keep:
            mask_list.extend([w] * S)
        else:
            mask_list.extend([0.0] * S)
    mask = torch.tensor(mask_list, device=x.device, dtype=x.dtype)
    
    # Create inverse A tensor for division
    A_inv = torch.zeros(6 * S, device=x.device, dtype=x.dtype)
    for b in range(6):
        A_inv[b*S:(b+1)*S] = 1.0 / A[b]
    
    # First 6 iterations with division
    for iteration in range(6):
        buf = s * mask
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc * A_inv
    
    # 7th iteration without division
    buf = s * mask
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return acc