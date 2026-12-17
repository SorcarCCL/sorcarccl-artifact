
def banded_coupling_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 1024
    W = world_size
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute A and C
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
    
    # Precompute rank params
    sd = rank % 5
    kd_set = set((sd + j) % 5 for j in range(4))
    so = (rank + 1) % 5
    ko_set = set((so + j) % 5 for j in range(2) if (so + j) % 5 >= 1)
    wd = 0.9 + 0.04 * (rank % 3)
    wo = 0.25 + 0.01 * (rank % 3)
    
    # Identify block types
    both = kd_set & ko_set
    only_kd = kd_set - ko_set
    only_ko = ko_set - kd_set
    
    # 7 iterations
    for iter_idx in range(7):
        buf = torch.zeros_like(s)
        # Blocks with only diagonal contribution
        for b in only_kd:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
        # Blocks with only off-diagonal contribution
        for b in only_ko:
            buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        # Blocks with both contributions
        for b in both:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        if iter_idx == 6:
            s = acc
        else:
            parts = [acc[0:S] / A[0]]
            for b in range(1, 5):
                parts.append((acc[b*S:(b+1)*S] - C[b] * parts[b-1]) / A[b])
            s = torch.cat(parts, dim=0)
    
    return s
