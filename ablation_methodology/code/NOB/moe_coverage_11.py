def moe_coverage_11_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 9
    OFF = 2
    
    # Compute which blocks this rank keeps
    start = (rank + OFF) % B
    keep = set((start + j) % B for j in range(3))
    
    # Compute counts
    c = [0] * B
    for r in range(world_size):
        st = (r + OFF) % B
        for j in range(3):
            c[(st + j) % B] += 1
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create a scaling tensor
    scale = torch.ones_like(s)
    for b in range(B):
        if c[b] > 0:
            scale[b*S:(b+1)*S] = 1.0 / c[b]
    
    # Create a keep mask once
    mask = torch.zeros_like(s)
    for b in keep:
        mask[b*S:(b+1)*S] = 1.0
    
    # Apply selective aggregation 7 times
    for iteration in range(7):
        # Use mask multiplication instead of zeros_like + slicing
        buf = s * mask
        
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        if iteration < 6:
            s = acc * scale
        else:
            s = acc
    
    return s