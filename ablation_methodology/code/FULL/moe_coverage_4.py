
def moe_coverage_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 13
    OFF = 2
    
    # Compute keep pattern once
    start = (rank + OFF) % B
    keep = set((start + j) % B for j in range(4))
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create mask and apply in-place
    for b in range(B):
        if b not in keep:
            s[b*S:(b+1)*S] = 0
    
    result = xm.all_reduce(xm.REDUCE_SUM, s)
    
    return result
