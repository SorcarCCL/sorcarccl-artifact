
def banded_coupling_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 1024
    W = world_size
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Pre-compute coefficients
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
    
    # Rank parameters
    wd = 0.9 + 0.04 * (rank % 3)
    wo = 0.25 + 0.01 * (rank % 3)
    sd = rank % 5
    so = (rank + 1) % 5
    kd = set((sd + j) % 5 for j in range(4))
    ko = set((so + j) % 5 for j in range(2) if (so + j) % 5 >= 1)
    
    # Check if blocks overlap
    overlap = kd & ko
    only_kd = kd - ko
    only_ko = ko - kd
    
    # 6 iterations with tridiagonal solve
    for _ in range(6):
        buf = torch.zeros_like(s)
        # Blocks with only diagonal weight
        for b in only_kd:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
        # Blocks with only off-diagonal weight  
        for b in only_ko:
            buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        # Blocks with both weights
        for b in overlap:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        rec = acc.clone()
        rec[0:S] = acc[0:S] / A[0]
        for b in range(1, 5):
            rec[b*S:(b+1)*S] = (acc[b*S:(b+1)*S] - C[b] * rec[(b-1)*S:b*S]) / A[b]
        s = rec
    
    # Final iteration
    buf = torch.zeros_like(s)
    for b in only_kd:
        buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
    for b in only_ko:
        buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
    for b in overlap:
        buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    return s
