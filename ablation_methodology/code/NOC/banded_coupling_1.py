def banded_coupling_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Pre-compute A and C arrays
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
    
    # Pre-compute rank-specific parameters
    so = (rank + 1) % 5
    ko = [(so + j) % 5 for j in range(2)]  # Use list instead of set
    wd = 0.8 + 0.02 * rank
    wo = 0.18 + 0.01 * (rank % 5)
    
    # Perform 6 iterations with solve
    for _ in range(6):
        # Build buffer: kd is always {0,1,2,3,4}, so apply wd to entire tensor
        buf = wd * s
        # Add off-diagonal contributions
        for b in ko:
            if b >= 1:
                buf[b*S:(b+1)*S] = buf[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        rec = acc.clone()
        rec[0:S] = acc[0:S] / A[0]
        for b in range(1, 5):
            rec[b*S:(b+1)*S] = (acc[b*S:(b+1)*S] - C[b] * rec[(b-1)*S:b*S]) / A[b]
        s = rec
    
    # Final iteration without solve
    buf = wd * s
    for b in ko:
        if b >= 1:
            buf[b*S:(b+1)*S] = buf[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s