
def banded_coupling_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute global coefficients A and C once
    A = [0.0] * 5
    C = [0.0] * 5
    for r in range(W):
        wd = 0.8 + 0.02 * r
        wo = 0.18 + 0.01 * (r % 5)
        sd = r % 5
        for j in range(5):
            A[(sd + j) % 5] += wd
        so = (r + 1) % 5
        for j in range(2):
            b = (so + j) % 5
            if b >= 1:
                C[b] += wo
    
    # Compute local parameters once
    wd = 0.8 + 0.02 * rank
    wo = 0.18 + 0.01 * (rank % 5)
    so = (rank + 1) % 5
    ko_list = [(so + j) % 5 for j in range(2)]  # Two consecutive blocks
    
    # Perform 6 iterations of the solver
    for iteration in range(6):
        # Build buffer efficiently
        buf = wd * s
        
        # Add offset contributions (ko contains exactly 2 consecutive blocks)
        for b in ko_list:
            if b >= 1:
                buf[b*S:(b+1)*S] = buf[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
        
        # All-reduce to collect contributions
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Solve tridiagonal system using torch.cat to avoid clone
        blocks = [acc[0:S] / A[0]]
        for b in range(1, 5):
            prev_block = blocks[-1]
            blocks.append((acc[b*S:(b+1)*S] - C[b] * prev_block) / A[b])
        s = torch.cat(blocks, dim=0)
    
    # Final iteration (no solve)
    buf = wd * s
    for b in ko_list:
        if b >= 1:
            buf[b*S:(b+1)*S] = buf[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
