def moe_coverage_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    B = 13
    OFF = 2
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute counts
    c = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(4):
            c[(st + j) % B] += 1
    
    # Create count tensor for vectorized division
    c_tensor = torch.ones_like(s)
    for b in range(B):
        if c[b] > 0:
            c_tensor[b*S:(b+1)*S] = float(c[b])
    
    # Create mask tensor
    start = (rank + OFF) % B
    keep_buckets = [(start + j) % B for j in range(4)]
    mask = torch.zeros_like(s)
    for b in keep_buckets:
        mask[b*S:(b+1)*S] = 1.0
    
    # 7 rounds
    for round_idx in range(7):
        buf = s * mask
        s = xm.all_reduce(xm.REDUCE_SUM, buf)
        if round_idx < 6:
            s = s / c_tensor
    
    return s