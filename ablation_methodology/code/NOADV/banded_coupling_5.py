
def banded_coupling_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 1024
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Pre-compute A and C coefficients
    A = [0.0] * 5
    C = [0.0] * 5
    for r in range(W):
        wd = 0.9 + 0.04 * (r % 3)
        wo = 0.25 + 0.01 * (r % 3)
        sd = r % 5
        for j in range(4):
            A[(sd + j) % 5] += wd
        so = (r + 1) % 5
        for j in range(2):
            b = (so + j) % 5
            if b >= 1:
                C[b] += wo
    
    # Pre-compute rank-specific constants
    sd = rank % 5
    kd_set = set((sd + j) % 5 for j in range(4))
    so = (rank + 1) % 5
    ko_set = set((so + j) % 5 for j in range(2) if (so + j) % 5 >= 1)
    wd = 0.9 + 0.04 * (rank % 3)
    wo = 0.25 + 0.01 * (rank % 3)
    
    # Perform 6 iterations
    for iteration in range(6):
        # Build buffer with combined operations
        buf = torch.zeros_like(s)
        for b in range(5):
            if b in kd_set:
                if b in ko_set:
                    # Both diagonal and off-diagonal
                    buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
                else:
                    # Only diagonal
                    buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
            elif b in ko_set:
                # Only off-diagonal
                buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        
        # All reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Reconstruction step (except for last iteration)
        if iteration < 5:
            acc[0:S] = acc[0:S] / A[0]
            for b in range(1, 5):
                acc[b*S:(b+1)*S] = (acc[b*S:(b+1)*S] - C[b] * acc[(b-1)*S:b*S]) / A[b]
            s = acc
        else:
            s = acc
    
    return s
