def moe_coverage_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 16
    OFF = 2
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute which buckets this rank keeps
    start = (rank + OFF) % B
    keep_buckets = [(start + j) % B for j in range(5)]
    
    # Compute counts for each bucket
    c = [0] * B
    for r in range(world_size):
        st = (r + OFF) % B
        for j in range(5):
            b = (st + j) % B
            c[b] += 1
    
    # Create mask tensor (1.0 for kept buckets, 0.0 for others)
    mask = torch.zeros(B * S, dtype=x.dtype, device=x.device)
    for b in keep_buckets:
        mask[b*S:(b+1)*S] = 1.0
    
    # Create count tensor for division (avoid division by zero)
    c_tensor = torch.ones(B * S, dtype=x.dtype, device=x.device)
    for b in range(B):
        if c[b] > 0:
            c_tensor[b*S:(b+1)*S] = float(c[b])
    
    # Perform 7 iterations
    for iteration in range(7):
        # Apply mask to keep only selected buckets
        buf = s * mask
        
        # All reduce
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        
        # Divide by counts (except last iteration)
        if iteration < 6:
            s = acc / c_tensor
        else:
            s = acc
    
    return s