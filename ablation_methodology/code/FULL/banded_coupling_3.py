
def banded_coupling_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute global coefficients once
    A = [0.0] * 5
    C = [0.0] * 5
    for r in range(W):
        wd = 0.7 + 0.03 * (r % 5)
        wo = 0.2 + 0.01 * (r % 7)
        sd = (r + 1) % 5
        for j in range(4):
            A[(sd + j) % 5] += wd
        so = (r + 2) % 5
        for j in range(2):
            b = (so + j) % 5
            if b >= 1:
                C[b] += wo
    
    # Precompute rank-specific parameters
    sd = (rank + 1) % 5
    kd = set((sd + j) % 5 for j in range(4))
    so = (rank + 2) % 5
    ko = set((so + j) % 5 for j in range(2))
    wd_val = 0.7 + 0.03 * (rank % 5)
    wo_val = 0.2 + 0.01 * (rank % 7)
    
    # Create weight tensors for vectorized operations
    wd_weight = torch.zeros(5 * S, device=s.device, dtype=s.dtype)
    wo_weight = torch.zeros(5 * S, device=s.device, dtype=s.dtype)
    
    for b in range(5):
        if b in kd:
            wd_weight[b*S:(b+1)*S] = wd_val
        if b in ko and b >= 1:
            wo_weight[b*S:(b+1)*S] = wo_val
    
    # Allocate s_shifted once
    s_shifted = torch.zeros_like(s)
    
    # 6 iterations with tridiagonal solve
    for iteration in range(6):
        # Update shifted version (unrolled)
        s_shifted[0:S] = 0.0
        s_shifted[S:5*S] = s[0:4*S]
        
        # Vectorized buffer construction
        buf = wd_weight * s + wo_weight * s_shifted
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Solve tridiagonal - build blocks directly
        b0 = acc[0:S] / A[0]
        b1 = (acc[S:2*S] - C[1] * b0) / A[1]
        b2 = (acc[2*S:3*S] - C[2] * b1) / A[2]
        b3 = (acc[3*S:4*S] - C[3] * b2) / A[3]
        b4 = (acc[4*S:5*S] - C[4] * b3) / A[4]
        s = torch.cat([b0, b1, b2, b3, b4], dim=0)
    
    # Final iteration without solve
    s_shifted[0:S] = 0.0
    s_shifted[S:5*S] = s[0:4*S]
    buf = wd_weight * s + wo_weight * s_shifted
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
