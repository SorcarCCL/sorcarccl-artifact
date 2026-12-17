def moe_coverage_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 12
    OFF = 2
    
    # Compute which buckets this rank handles
    start = (rank + OFF) % B
    keep_list = [(start + j) % B for j in range(5)]
    
    # Compute counts for each bucket
    c = [0] * B
    for r in range(world_size):
        st = (r + OFF) % B
        for j in range(5):
            b = (st + j) % B
            c[b] += 1
    
    # Pre-compute mask tensor with torch.full
    mask = torch.full((B * S,), 0.0, device=x.device, dtype=x.dtype)
    for b in keep_list:
        mask[b*S:(b+1)*S] = 1.0
    
    # Pre-compute normalization tensor with torch.full
    c_inv = torch.full((B * S,), 0.0, device=x.device, dtype=x.dtype)
    for b in range(B):
        if c[b] > 0:
            c_inv[b*S:(b+1)*S] = 1.0 / c[b]
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Perform 7 iterations
    for iteration in range(7):
        s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
        if iteration < 6:
            s = s * c_inv
    
    return s