
def banded_coupling_2_fn(x, rank, world_size, num_devices, cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute global coefficients once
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
    
    # Precompute rank-specific values once
    sd = rank % 5
    kd = set((sd + j) % 5 for j in range(4))
    so = (rank + 1) % 5
    ko = set((so + j) % 5 for j in range(2))
    wd = 0.8 + 0.02 * rank
    wo = 0.15 + 0.01 * (rank % 5)
    
    # Precompute which blocks get both contributions
    both = kd & ko
    
    # Perform 6 iterations with full recurrence
    for _ in range(6):
        # Build contribution buffer (optimized)
        buf = torch.zeros_like(s)
        for b in range(5):
            if b in both and b >= 1:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
            elif b in kd:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
            elif b in ko and b >= 1:
                buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        
        # Collective sum
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Forward substitution using cat
        block0 = acc[0:S] / A[0]
        block1 = (acc[S:2*S] - C[1] * block0) / A[1]
        block2 = (acc[2*S:3*S] - C[2] * block1) / A[2]
        block3 = (acc[3*S:4*S] - C[3] * block2) / A[3]
        block4 = (acc[4*S:5*S] - C[4] * block3) / A[4]
        s = torch.cat([block0, block1, block2, block3, block4], dim=0)
    
    # Final iteration without recurrence
    buf = torch.zeros_like(s)
    for b in range(5):
        if b in both and b >= 1:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        elif b in kd:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
        elif b in ko and b >= 1:
            buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
