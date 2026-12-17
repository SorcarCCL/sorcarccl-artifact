def weighted_grad_sync_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Pre-compute normalization weights
    A = [0.0] * 5
    for r in range(W):
        w = 0.5 + 0.02 * r
        st = r % 5
        for j in range(3):
            A[(st + j) % 5] += w
    
    # Pre-compute this rank's weight and buckets to zero
    w = 0.5 + 0.02 * rank
    start = rank % 5
    keep = set((start + j) % 5 for j in range(3))
    zero_buckets = [b for b in range(5) if b not in keep]
    
    # 6 full iterations
    for _ in range(6):
        buf = w * s
        for b in zero_buckets:
            buf[b*S:(b+1)*S] = 0.0
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        for b in range(5):
            acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / A[b]
        s = acc
    
    # Final iteration
    buf = w * s
    for b in zero_buckets:
        buf[b*S:(b+1)*S] = 0.0
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s