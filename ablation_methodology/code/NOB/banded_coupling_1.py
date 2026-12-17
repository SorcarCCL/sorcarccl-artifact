
def banded_coupling_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute A and C arrays
    A = [0.0] * 5
    C = [0.0] * 5
    for r in range(W):
        wd = 0.8 + 0.02 * r
        wo = 0.18 + 0.01 * (r % 5)
        sd = r % 5
        for j in range(5):
            A[(sd + j) % 5] += wd
        so = (r + 1) % 5
        for j in range(2):
            b = (so + j) % 5
            if b >= 1:
                C[b] += wo
    
    # Precompute rank-specific constants
    so = (rank + 1) % 5
    ko = [(so + j) % 5 for j in range(2) if (so + j) % 5 >= 1]
    wd = 0.8 + 0.02 * rank
    wo = 0.18 + 0.01 * (rank % 5)
    
    # Precompute scale factors
    A_inv = [1.0 / a for a in A]
    
    # Perform 6 iterations with solve
    for _ in range(6):
        # Create buffer - kd covers all blocks, so just scale s by wd
        buf = wd * s
        # Add off-diagonal contributions
        for b in ko:
            buf[b*S:(b+1)*S] += wo * s[(b-1)*S:b*S]
        
        # All-reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Solve tridiagonal system in-place
        acc[0:S] = acc[0:S] * A_inv[0]
        for b in range(1, 5):
            acc[b*S:(b+1)*S] = (acc[b*S:(b+1)*S] - C[b] * acc[(b-1)*S:b*S]) * A_inv[b]
        
        s = acc
    
    # Final iteration without solve
    buf = wd * s
    for b in ko:
        buf[b*S:(b+1)*S] += wo * s[(b-1)*S:b*S]
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
