
def banded_coupling_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute A and C matrices once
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
    
    # Precompute rank-specific constants
    sd = (rank + 1) % 5
    kd = set((sd + j) % 5 for j in range(4))
    so = (rank + 2) % 5
    ko = set((so + j) % 5 for j in range(2))
    wd = 0.7 + 0.03 * (rank % 5)
    wo = 0.2 + 0.01 * (rank % 7)
    
    # Precompute active blocks
    kd_list = sorted(list(kd))
    ko_list = sorted([b for b in ko if b >= 1])
    
    # Precompute inverse of A for faster division
    A_inv = [1.0 / a for a in A]
    
    # Main iteration loop (6 iterations with triangular solve)
    for iteration in range(6):
        # Build buffer
        buf = torch.zeros_like(s)
        for b in kd_list:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
        for b in ko_list:
            buf[b*S:(b+1)*S] = buf[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Triangular solve - build slices sequentially
        s0 = acc[0:S] * A_inv[0]
        s1 = (acc[S:2*S] - C[1] * s0) * A_inv[1]
        s2 = (acc[2*S:3*S] - C[2] * s1) * A_inv[2]
        s3 = (acc[3*S:4*S] - C[3] * s2) * A_inv[3]
        s4 = (acc[4*S:5*S] - C[4] * s3) * A_inv[4]
        s = torch.cat([s0, s1, s2, s3, s4], dim=0)
    
    # Final iteration
    buf = torch.zeros_like(s)
    for b in kd_list:
        buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
    for b in ko_list:
        buf[b*S:(b+1)*S] = buf[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
