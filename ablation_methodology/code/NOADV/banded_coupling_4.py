
def banded_coupling_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute global A and C arrays
    A = [0.0] * 6
    C = [0.0] * 6
    for r in range(W):
        wd = 0.7 + 0.03 * (r % 5)
        wo = 0.2 + 0.01 * (r % 7)
        sd = (r + 2) % 6
        for j in range(5):
            A[(sd + j) % 6] += wd
        so = (r + 3) % 6
        for j in range(2):
            b = (so + j) % 6
            if b >= 1:
                C[b] += wo
    
    # Precompute rank-specific parameters
    sd = (rank + 2) % 6
    kd_set = set((sd + j) % 6 for j in range(5))
    so = (rank + 3) % 6
    ko_set = set((so + j) % 6 for j in range(2) if (so + j) % 6 >= 1)
    wd_val = 0.7 + 0.03 * (rank % 5)
    wo_val = 0.2 + 0.01 * (rank % 7)
    
    # Create weight vectors for vectorized operations
    diag_weights = torch.zeros(6 * S, device=x.device, dtype=x.dtype)
    for b in kd_set:
        diag_weights[b*S:(b+1)*S] = wd_val
    
    # Main iteration loop
    for iteration in range(7):
        # Build local contribution buffer using vectorized multiply
        buf = diag_weights * s
        
        # Apply off-diagonal contributions
        for b in ko_set:
            buf[b*S:(b+1)*S] = buf[b*S:(b+1)*S] + wo_val * s[(b-1)*S:b*S]
        
        # All-reduce to gather contributions
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Solve tridiagonal-like system (skip on last iteration)
        if iteration < 6:
            s = torch.zeros_like(acc)
            s[0:S] = acc[0:S] / A[0]
            for b in range(1, 6):
                s[b*S:(b+1)*S] = (acc[b*S:(b+1)*S] - C[b] * s[(b-1)*S:b*S]) / A[b]
        else:
            s = acc
    
    return s
