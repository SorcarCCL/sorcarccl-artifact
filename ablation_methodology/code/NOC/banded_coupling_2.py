
def banded_coupling_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; W = world_size
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute coefficients A and C
    A = [0.0]*5
    C = [0.0]*5
    for r in range(W):
        wd = 0.8 + 0.02*r
        wo = 0.15 + 0.01*(r % 5)
        sd = (r + 0) % 5
        for j in range(4):
            A[(sd + j) % 5] += wd
        so = (r + 1) % 5
        for j in range(2):
            b = (so + j) % 5
            if b >= 1:
                C[b] += wo
    
    # Precompute rank-specific constants
    sd = rank % 5
    kd = set((sd + j) % 5 for j in range(4))
    so = (rank + 1) % 5
    ko = set((so + j) % 5 for j in range(2))
    wd = 0.8 + 0.02*rank
    wo = 0.15 + 0.01*(rank % 5)
    
    # Main iteration loop (7 times)
    for iteration in range(7):
        buf = torch.zeros_like(s)
        
        # Build buffer
        for b in range(5):
            if b in kd and b in ko and b >= 1:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S] + wo * s[(b-1)*S:b*S]
            elif b in kd:
                buf[b*S:(b+1)*S] = wd * s[b*S:(b+1)*S]
            elif b in ko and b >= 1:
                buf[b*S:(b+1)*S] = wo * s[(b-1)*S:b*S]
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # For iterations 0-5, do the solve; for iteration 6, just use acc
        if iteration < 6:
            # Try building rec using list comprehension and torch.cat
            parts = []
            parts.append(acc[0:S] / A[0])
            for b in range(1, 5):
                prev = parts[-1] if b == 1 else parts[b-1]
                parts.append((acc[b*S:(b+1)*S] - C[b] * prev) / A[b])
            s = torch.cat(parts, dim=0)
        else:
            s = acc
    
    return s
