
def banded_coupling_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; W = world_size
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    A = [0.0]*6
    C = [0.0]*6
    for r in range(W):
        wd = 0.7 + 0.03*(r % 5)
        wo = 0.2 + 0.01*(r % 7)
        sd = (r + 2) % 6
        for j in range(5):
            A[(sd + j) % 6] += wd
        so = (r + 3) % 6
        for j in range(2):
            b = (so + j) % 6
            if b >= 1:
                C[b] += wo
    
    sd = (rank + 2) % 6
    kd_list = [(sd + j) % 6 for j in range(5)]
    so = (rank + 3) % 6
    ko_list = [(so + j) % 6 for j in range(2) if (so + j) % 6 >= 1]
    wd = 0.7 + 0.03*(rank % 5)
    wo = 0.2 + 0.01*(rank % 7)
    
    # Pre-compute inverse of A for efficiency
    A_inv = [1.0/A[i] for i in range(6)]
    
    # Pre-compute block operations
    block_ops = []
    for b in range(6):
        has_d = b in kd_list
        has_o = (b in ko_list)
        block_ops.append((has_d, has_o))
    
    for _ in range(6):
        buf = torch.zeros_like(s)
        for b in range(6):
            has_d, has_o = block_ops[b]
            if has_d and has_o:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
            elif has_d:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
            elif has_o:
                buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        rec = torch.zeros_like(acc)
        # Unroll solve to potentially help XLA optimize
        prev = acc[0:S] * A_inv[0]
        rec[0:S] = prev
        prev = (acc[S:2*S] - C[1] * prev) * A_inv[1]
        rec[S:2*S] = prev
        prev = (acc[2*S:3*S] - C[2] * prev) * A_inv[2]
        rec[2*S:3*S] = prev
        prev = (acc[3*S:4*S] - C[3] * prev) * A_inv[3]
        rec[3*S:4*S] = prev
        prev = (acc[4*S:5*S] - C[4] * prev) * A_inv[4]
        rec[4*S:5*S] = prev
        prev = (acc[5*S:6*S] - C[5] * prev) * A_inv[5]
        rec[5*S:6*S] = prev
        s = rec
    
    buf = torch.zeros_like(s)
    for b in range(6):
        has_d, has_o = block_ops[b]
        if has_d and has_o:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        elif has_d:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
        elif has_o:
            buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
    return xm.all_reduce(xm.REDUCE_SUM, buf)
