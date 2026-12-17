
def moe_coverage_8_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; W = world_size; B = 10; OFF = 2
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute counts once
    c = [0]*10
    for r in range(W):
        st = (r + 2) % 10
        ks = set((st + 1*j) % 10 for j in range(4))
        for b in ks:
            c[b] += 1
    
    # Protect against division by zero
    for b in range(10):
        if c[b] == 0:
            c[b] = 1
    
    # Create division vector once
    div_vec = torch.zeros(B * S, device=x.device, dtype=x.dtype)
    for b in range(10):
        div_vec[b*S:(b+1)*S] = 1.0 / c[b]
    
    # Compute keep set once
    start = (rank + OFF) % B
    keep = set((start + 1*j) % B for j in range(4))
    
    # 6 iterations with division
    for _ in range(6):
        buf = torch.zeros_like(s)
        for b in range(10):
            if b in keep:
                buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc * div_vec
    
    # Final iteration without division
    buf = torch.zeros_like(s)
    for b in range(10):
        if b in keep:
            buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
