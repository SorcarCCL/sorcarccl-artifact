def moe_coverage_8_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 10
    OFF = 2
    
    # Compute counts
    c = [0] * B
    for r in range(world_size):
        st = (r + OFF) % B
        for j in range(4):
            c[(st + j) % B] += 1
    
    # Determine which buckets this rank keeps
    start = (rank + OFF) % B
    keep_list = [(start + j) % B for j in range(4)]
    keep_set = set(keep_list)
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # First pass: create masked version by zeroing non-kept buckets
    buf = s.clone()
    for b in range(B):
        if b not in keep_set:
            buf[b*S:(b+1)*S] = 0
    
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    for b in range(B):
        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / c[b]
    
    # Second pass: zero out non-kept buckets
    for b in range(B):
        if b not in keep_set:
            acc[b*S:(b+1)*S] = 0
    
    result = xm.all_reduce(xm.REDUCE_SUM, acc)
    return result