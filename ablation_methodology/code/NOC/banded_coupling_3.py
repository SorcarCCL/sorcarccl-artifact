
def banded_coupling_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Pre-compute global coefficients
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
    
    # Pre-compute rank-specific block operations
    sd = (rank + 1) % 5
    so = (rank + 2) % 5
    wd = 0.7 + 0.03 * (rank % 5)
    wo = 0.2 + 0.01 * (rank % 7)
    
    # Pre-compute which blocks get which operations
    blocks_d = [(sd + j) % 5 for j in range(4)]
    blocks_o = [(so + j) % 5 for j in range(2) if (so + j) % 5 >= 1]
    
    # Convert to operation type per block
    block_ops = {}  # block -> (use_d, use_o)
    for b in range(5):
        use_d = b in blocks_d
        use_o = b in blocks_o
        if use_d or use_o:
            block_ops[b] = (use_d, use_o)
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 6 full iterations
    for _ in range(6):
        buf = torch.zeros_like(s)
        for b, (use_d, use_o) in block_ops.items():
            if use_d and use_o:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
            elif use_d:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
            else:  # use_o
                buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Solve tridiagonal system
        s = torch.zeros_like(acc)
        s[0:S] = acc[0:S] / A[0]
        for b in range(1, 5):
            s[b*S:(b+1)*S] = (acc[b*S:(b+1)*S] - C[b] * s[(b-1)*S:b*S]) / A[b]
    
    # Final iteration
    buf = torch.zeros_like(s)
    for b, (use_d, use_o) in block_ops.items():
        if use_d and use_o:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        elif use_d:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
        else:
            buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
