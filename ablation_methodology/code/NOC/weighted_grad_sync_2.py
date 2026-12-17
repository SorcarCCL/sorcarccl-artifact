
def weighted_grad_sync_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; W = world_size
    
    # Compute weight accumulation for each block
    A = [0.0]*5
    for r in range(W):
        w = 0.5 + 0.02*r
        st = r % 5
        for j in range(3):
            A[(st + j) % 5] += w
    
    # Precompute this rank's parameters
    start = rank % 5
    w = 0.5 + 0.02*rank
    keep_blocks = set((start + j) % 5 for j in range(3))
    
    # Create mask and norm blocks together
    all_blocks = []
    for b in range(5):
        mask_val = w if b in keep_blocks else 0.0
        all_blocks.append(torch.full((S,), mask_val, dtype=x.dtype, device=x.device))
    for b in range(5):
        all_blocks.append(torch.full((S,), 1.0/A[b], dtype=x.dtype, device=x.device))
    
    combined = torch.cat(all_blocks)
    mask = combined[:5*S]
    norm = combined[5*S:]
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 6 iterations with normalization
    for _ in range(6):
        s = norm * xm.all_reduce(xm.REDUCE_SUM, mask * s)
    
    # Final iteration without normalization
    s = xm.all_reduce(xm.REDUCE_SUM, mask * s)
    
    return s
