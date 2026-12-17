def moe_coverage_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    B = 10
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute counts
    c = [0]*10
    for r in range(W):
        st = (r + 2) % 10
        ks = set((st + 1*j) % 10 for j in range(5))
        for b in ks:
            c[b] += 1
    
    # Compute keep set
    OFF = 2
    start = (rank + OFF) % B
    keep = set((start + 1*j) % B for j in range(5))
    
    # Create flat mask by repeating each value S times
    mask_flat = []
    for b in range(B):
        mask_flat.extend([1.0 if b in keep else 0.0] * S)
    mask = torch.tensor(mask_flat, device=x.device, dtype=x.dtype)
    
    # Create flat division factors by repeating each value S times
    div_flat = []
    for b in range(B):
        div_flat.extend([1.0/c[b] if c[b] > 0 else 0.0] * S)
    div_factors = torch.tensor(div_flat, device=x.device, dtype=x.dtype)
    
    # 7 iterations
    for iteration in range(7):
        buf = s * mask
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        if iteration < 6:
            s = acc * div_factors
        else:
            s = acc
    
    return s