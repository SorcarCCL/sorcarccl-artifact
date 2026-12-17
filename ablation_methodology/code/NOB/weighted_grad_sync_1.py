
def weighted_grad_sync_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute accumulated weights for all blocks
    A = [0.0] * 6
    for r in range(world_size):
        w = 0.5 + 0.02 * r
        start = r % 6
        for j in range(5):
            A[(start + j) % 6] += w
    
    # Create a mask for which blocks this rank contributes to
    start = rank % 6
    mask = torch.zeros(6 * S, device=x.device, dtype=x.dtype)
    w = 0.5 + 0.02 * rank
    for j in range(5):
        b = (start + j) % 6
        mask[b*S:(b+1)*S] = w
    
    # Create normalization tensor
    norm = torch.zeros(6 * S, device=x.device, dtype=x.dtype)
    for b in range(6):
        norm[b*S:(b+1)*S] = 1.0 / A[b]
    
    # Perform 6 iterations with normalization
    for iteration in range(6):
        buf = s * mask
        s = xm.all_reduce(xm.REDUCE_SUM, buf) * norm
    
    # Final iteration without normalization
    buf = s * mask
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
