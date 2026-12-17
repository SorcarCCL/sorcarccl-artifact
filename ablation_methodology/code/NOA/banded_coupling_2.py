
def banded_coupling_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Precompute coefficients
    A = [0.0] * 5
    C = [0.0] * 5
    for r in range(W):
        wd = 0.8 + 0.02 * r
        wo = 0.15 + 0.01 * (r % 5)
        sd = r % 5
        for j in range(4):
            A[(sd + j) % 5] += wd
        so = (r + 1) % 5
        for j in range(2):
            b = (so + j) % 5
            if b >= 1:
                C[b] += wo
    
    # Precompute rank-specific values
    sd = rank % 5
    so = (rank + 1) % 5
    wd = 0.8 + 0.02 * rank
    wo = 0.15 + 0.01 * (rank % 5)
    
    # Create weight masks - optimized by setting common value first
    kd = set((sd + j) % 5 for j in range(4))
    ko = set((so + j) % 5 for j in range(2) if (so + j) % 5 >= 1)
    
    # Most blocks get wd (4 out of 5), so set all to wd then zero the exception
    w_diag = torch.full((5 * S,), wd, device=x.device, dtype=x.dtype)
    for b in range(5):
        if b not in kd:
            w_diag[b*S:(b+1)*S] = 0.0
    
    # Most blocks get 0 for w_off, so use zeros and set exceptions
    w_off = torch.zeros(5 * S, device=x.device, dtype=x.dtype)
    for b in ko:
        w_off[b*S:(b+1)*S] = wo
    
    # Precompute inverse coefficients
    A_inv = [1.0/a for a in A]
    
    # Initial all reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    s_shift = torch.zeros_like(s)
    
    # 6 iterations with solve
    for iteration in range(6):
        s_shift[S:] = s[:4*S]
        
        buf = w_diag * s + w_off * s_shift
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Solve recurrence using cat
        p0 = acc[0:S] * A_inv[0]
        p1 = (acc[S:2*S] - C[1] * p0) * A_inv[1]
        p2 = (acc[2*S:3*S] - C[2] * p1) * A_inv[2]
        p3 = (acc[3*S:4*S] - C[3] * p2) * A_inv[3]
        p4 = (acc[4*S:5*S] - C[4] * p3) * A_inv[4]
        s = torch.cat([p0, p1, p2, p3, p4])
    
    # Final iteration
    s_shift[S:] = s[:4*S]
    buf = w_diag * s + w_off * s_shift
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
