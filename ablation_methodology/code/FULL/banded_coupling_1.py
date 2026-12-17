
def banded_coupling_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute coefficients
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
    
    # Rank parameters
    wd = 0.8 + 0.02 * rank
    wo = 0.18 + 0.01 * (rank % 5)
    sd = rank % 5
    so = (rank + 1) % 5
    
    # Determine contributing blocks using Python lists
    diag_blocks = [(sd + j) % 5 for j in range(5)]
    off_blocks = [(so + j) % 5 for j in range(2) if (so + j) % 5 >= 1]
    
    # Main iterations
    for iteration in range(7):
        # Use view for vectorized operations
        s_view = s.view(5, S)
        buf_view = torch.zeros_like(s_view)
        
        # Apply diagonal weights
        for b in diag_blocks:
            buf_view[b] = wd * s_view[b]
        
        # Apply off-diagonal weights
        for b in off_blocks:
            buf_view[b] = buf_view[b] + wo * s_view[b-1]
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf_view.view(-1))
        
        if iteration == 6:
            return acc
        
        # Forward substitution
        acc_view = acc.view(5, S)
        s_view = acc_view.clone()
        s_view[0] = acc_view[0] / A[0]
        for b in range(1, 5):
            s_view[b] = (acc_view[b] - C[b] * s_view[b-1]) / A[b]
        s = s_view.view(-1)
    
    return s
