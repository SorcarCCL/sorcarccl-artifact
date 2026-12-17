
def banded_coupling_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute A and C arrays
    A = [0.0]*5
    C = [0.0]*5
    for r in range(W):
        wd = 0.7 + 0.03*(r % 5)
        wo = 0.2 + 0.01*(r % 7)
        sd = (r + 1) % 5
        for j in range(4):
            A[(sd + j) % 5] += wd
        so = (r + 2) % 5
        for j in range(2):
            b = (so + j) % 5
            if b >= 1:
                C[b] += wo
    
    # Precompute this rank's indices and weights
    sd = (rank + 1) % 5
    kd = set((sd + j) % 5 for j in range(4))
    so = (rank + 2) % 5
    ko_set = set((so + j) % 5 for j in range(2))
    wd = 0.7 + 0.03*(rank % 5)
    wo = 0.2 + 0.01*(rank % 7)
    
    # Precompute buffer computation strategy for each block
    buf_ops = []
    for b in range(5):
        in_kd = b in kd
        in_ko = b in ko_set and b >= 1
        buf_ops.append((in_kd, in_ko))
    
    # Create buffer once
    buf = torch.zeros_like(s)
    
    # 6 full iterations with recovery
    for _ in range(6):
        # Compute weighted buffer with precomputed operations
        for b in range(5):
            in_kd, in_ko = buf_ops[b]
            if in_kd and in_ko:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
            elif in_kd:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
            elif in_ko:
                buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
            else:
                buf[b*S:(b+1)*S] = 0.0
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Recover - build from slices
        b0 = acc[0:S] / A[0]
        b1 = (acc[S:2*S] - C[1] * b0) / A[1]
        b2 = (acc[2*S:3*S] - C[2] * b1) / A[2]
        b3 = (acc[3*S:4*S] - C[3] * b2) / A[3]
        b4 = (acc[4*S:5*S] - C[4] * b3) / A[4]
        s = torch.cat([b0, b1, b2, b3, b4], dim=0)
    
    # Final iteration without recovery
    for b in range(5):
        in_kd, in_ko = buf_ops[b]
        if in_kd and in_ko:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        elif in_kd:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
        elif in_ko:
            buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        else:
            buf[b*S:(b+1)*S] = 0.0
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
