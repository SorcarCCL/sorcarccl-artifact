
def moe_coverage_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 13
    OFF = 2
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Determine which buckets this rank keeps
    start = (rank + OFF) % B
    keep_list = [(start + j) % B for j in range(4)]
    
    # Create mask by cloning s and zeroing non-kept buckets
    buf = s.clone()
    for b in range(B):
        if b not in keep_list:
            buf[b*S:(b+1)*S] = 0.0
    
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return acc
