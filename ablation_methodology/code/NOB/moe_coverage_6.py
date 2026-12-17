
def moe_coverage_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 8; W = world_size; L = 3; OFF = 2
    
    # Start with global sum
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute overlap counts once
    c = [0]*B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(L):
            c[(st + j) % B] += 1
    
    # Create a mask tensor once (1 for owned blocks, 0 otherwise)
    start = (rank + OFF) % B
    mask = torch.zeros_like(s)
    for j in range(L):
        b = (start + j) % B
        mask[b*S:(b+1)*S] = 1.0
    
    # Create division factors tensor once
    div_factors = torch.zeros_like(s)
    for b in range(B):
        div_factors[b*S:(b+1)*S] = 1.0 / c[b] if c[b] > 0 else 0.0
    
    # Apply 6 iterations with division
    for _ in range(6):
        buf = s * mask
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc * div_factors
    
    # Final iteration without division
    buf = s * mask
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
