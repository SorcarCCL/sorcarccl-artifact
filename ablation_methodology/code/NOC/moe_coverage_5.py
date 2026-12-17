def moe_coverage_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 9; W = world_size; L = 3; OFF = 2; STR = 1
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute overlap counts
    c = [0]*B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(L):
            c[(st + STR*j) % B] += 1
    
    # Compute keep set and create mask once
    start = (rank + OFF) % B
    keep = [(start + STR*j) % B for j in range(L)]
    
    # Create division factors tensor
    div_factors = torch.ones_like(s)
    for b in range(B):
        div_factors[b*S:(b+1)*S] = c[b]
    
    # First iteration with normalization
    buf = s.clone()
    for b in range(B):
        if b not in keep:
            buf[b*S:(b+1)*S] = 0
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    acc = acc / div_factors
    
    # Second iteration without normalization
    for b in range(B):
        if b not in keep:
            acc[b*S:(b+1)*S] = 0
    s = xm.all_reduce(xm.REDUCE_SUM, acc)
    
    return s