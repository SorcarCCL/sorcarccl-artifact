
def banded_coupling_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Precompute global coefficients
    A = [0.0] * 6
    C = [0.0] * 6
    for r in range(W):
        wd = 0.7 + 0.03 * (r % 5)
        wo = 0.2 + 0.01 * (r % 7)
        sd = (r + 2) % 6
        for j in range(5):
            A[(sd + j) % 6] += wd
        so = (r + 3) % 6
        for j in range(2):
            b = (so + j) % 6
            if b >= 1:
                C[b] += wo
    
    # Rank-specific parameters
    sd = (rank + 2) % 6
    so = (rank + 3) % 6
    wd = 0.7 + 0.03 * (rank % 5)
    wo = 0.2 + 0.01 * (rank % 7)
    
    # Precompute which buckets get which contributions
    diag_set = {(sd + j) % 6 for j in range(5)}
    off_set = {(so + j) % 6 for j in range(2) if (so + j) % 6 >= 1}
    both_set = diag_set & off_set
    diag_only = diag_set - off_set
    off_only = off_set - diag_set
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 7 iterations
    for iter_idx in range(7):
        # Build buffer
        buf = torch.zeros_like(s)
        
        for b in diag_only:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
        
        for b in off_only:
            buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        
        for b in both_set:
            buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        
        # All-reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Solve or assign
        if iter_idx < 6:
            # Build solution using cat to avoid clone
            pieces = []
            pieces.append(acc[0:S] / A[0])
            for b in range(1, 6):
                prev = pieces[b-1]
                pieces.append((acc[b*S:(b+1)*S] - C[b] * prev) / A[b])
            s = torch.cat(pieces, dim=0)
        else:
            s = acc
    
    return s
