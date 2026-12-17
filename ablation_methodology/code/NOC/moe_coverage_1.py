
def moe_coverage_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 16
    OFF = 2
    
    # Precompute which buckets to keep
    start = (rank + OFF) % B
    keep_list = [(start + j) % B for j in range(5)]
    
    # Precompute counts per bucket
    c = [0] * B
    for r in range(world_size):
        st = (r + OFF) % B
        for j in range(5):
            b = (st + j) % B
            c[b] += 1
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create mask by slicing only - build it differently
    mask = torch.zeros_like(s)
    for b in keep_list:
        mask[b*S:(b+1)*S] = 1.0
    
    # Create division factor - only set non-one values if that saves ops
    div_factor = torch.ones_like(s)
    for b in range(B):
        if c[b] > 0 and c[b] != 1:
            div_factor[b*S:(b+1)*S] = 1.0 / c[b]
    
    # 6 iterations with division
    for _ in range(6):
        s = xm.all_reduce(xm.REDUCE_SUM, s * mask) * div_factor
    
    # Final iteration without division
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s
