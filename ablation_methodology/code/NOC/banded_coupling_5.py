def banded_coupling_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 1024
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Pre-compute global normalization factors A and C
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
    
    # Pre-compute this rank's contribution pattern
    sd = rank % 5
    kd = set((sd + j) % 5 for j in range(4))
    so = (rank + 1) % 5
    ko = set((so + j) % 5 for j in range(2))
    wd = 0.9 + 0.04 * (rank % 3)
    wo = 0.25 + 0.01 * (rank % 3)
    
    # Perform 6 iterations
    for _ in range(6):
        # Build weighted contribution more efficiently
        buf = torch.zeros_like(s)
        for b in range(5):
            start = b * S
            end = (b + 1) * S
            val = None
            if b in kd:
                val = wd * s[start:end]
            if b in ko and b >= 1:
                contrib = wo * s[(b - 1) * S:b * S]
                val = contrib if val is None else val + contrib
            if val is not None:
                buf[start:end] = val
        
        # All reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Solve tridiagonal system
        rec = acc.clone()
        rec[0:S] = acc[0:S] / A[0]
        for b in range(1, 5):
            start = b * S
            end = (b + 1) * S
            rec[start:end] = (acc[start:end] - C[b] * rec[(b - 1) * S:b * S]) / A[b]
        
        s = rec
    
    # Final weighted contribution
    buf = torch.zeros_like(s)
    for b in range(5):
        start = b * S
        end = (b + 1) * S
        val = None
        if b in kd:
            val = wd * s[start:end]
        if b in ko and b >= 1:
            contrib = wo * s[(b - 1) * S:b * S]
            val = contrib if val is None else val + contrib
        if val is not None:
            buf[start:end] = val
    
    result = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return result