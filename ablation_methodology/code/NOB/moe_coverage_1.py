def moe_coverage_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    B = 16
    OFF = 2
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute counts for each bucket
    c = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(5):
            c[(st + j) % B] += 1
    
    # Determine which buckets this rank keeps
    start = (rank + OFF) % B
    keep_set = set((start + j) % B for j in range(5))
    
    # Create mask by starting with zeros and filling kept buckets
    mask = torch.zeros_like(s)
    div_tensor = torch.ones_like(s)
    
    for b in range(B):
        if b in keep_set:
            mask[b*S:(b+1)*S] = 1.0
        if c[b] > 0:
            div_tensor[b*S:(b+1)*S] = float(c[b])
    
    # Iterative refinement - 7 rounds
    for it in range(7):
        buf = s * mask
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        if it < 6:
            s = acc / div_tensor
        else:
            s = acc
    
    return s