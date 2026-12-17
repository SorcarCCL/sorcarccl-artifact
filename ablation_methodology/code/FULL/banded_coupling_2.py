
def banded_coupling_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; W = world_size
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    A = [0.0]*5
    C = [0.0]*5
    for r in range(W):
        wd = 0.8 + 0.02*r
        wo = 0.15 + 0.01*(r % 5)
        sd = r % 5
        for j in range(4):
            A[(sd + j) % 5] += wd
        so = (r + 1) % 5
        for j in range(2):
            b = (so + j) % 5
            if b >= 1:
                C[b] += wo
    
    sd = rank % 5
    kd = set((sd + j) % 5 for j in range(4))
    so = (rank + 1) % 5
    ko_all = set((so + j) % 5 for j in range(2))
    ko = ko_all - {0}
    wd = 0.8 + 0.02*rank
    wo = 0.15 + 0.01*(rank % 5)
    
    both = kd & ko
    only_kd = kd - ko
    only_ko = ko - kd
    
    # Just the final iteration without back-substitution
    buf = torch.zeros_like(s)
    for b in only_kd:
        buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
    for b in only_ko:
        buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
    for b in both:
        buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
