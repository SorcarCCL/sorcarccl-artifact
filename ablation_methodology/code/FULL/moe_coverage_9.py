
def moe_coverage_9_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    W = world_size
    B = 5
    
    # Compute counts
    c = [0] * B
    for r in range(W):
        st = r % B
        for j in range(2):
            c[(st + j) % B] += 1
    
    start = rank % B
    keep_buckets = [(start + j) % B for j in range(2)]
    
    # Build mask
    mask = torch.zeros(B * S, device=x.device, dtype=x.dtype)
    for b in keep_buckets:
        mask[b*S:(b+1)*S] = 1.0
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Final iteration without normalization
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s
