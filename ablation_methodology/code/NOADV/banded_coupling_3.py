
def banded_coupling_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute global coefficients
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
    
    # Rank-specific parameters
    sd = (rank + 1) % 5
    so = (rank + 2) % 5
    wd = 0.7 + 0.03 * (rank % 5)
    wo = 0.2 + 0.01 * (rank % 7)
    
    kd_set = set((sd + j) % 5 for j in range(4))
    ko_set = set((so + j) % 5 for j in range(2) if (so + j) % 5 >= 1)
    A_inv = [1.0 / a for a in A]
    C_over_A = [C[b] * A_inv[b] for b in range(5)]
    
    # Precompute block contributions
    bc = []
    for b in range(5):
        if b in kd_set and b in ko_set:
            bc.append(3)
        elif b in kd_set:
            bc.append(1)
        elif b in ko_set:
            bc.append(2)
        else:
            bc.append(0)
    
    # Main loop
    for _ in range(5):
        buf = torch.zeros_like(s)
        for b in range(5):
            if bc[b] == 1:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
            elif bc[b] == 2:
                buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
            elif bc[b] == 3:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Try to avoid clone by computing directly into a new structure
        s0 = acc[0:S] * A_inv[0]
        s1 = (acc[S:2*S] - C[1] * s0) * A_inv[1]
        s2 = (acc[2*S:3*S] - C[2] * s1) * A_inv[2]
        s3 = (acc[3*S:4*S] - C[3] * s2) * A_inv[3]
        s4 = (acc[4*S:5*S] - C[4] * s3) * A_inv[4]
        s = torch.cat([s0, s1, s2, s3, s4], dim=0)
    
    # Final iteration
    buf = torch.zeros_like(s)
    for b in range(5):
        if bc[b] == 1:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
        elif bc[b] == 2:
            buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        elif bc[b] == 3:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
    
    return xm.all_reduce(xm.REDUCE_SUM, buf)
