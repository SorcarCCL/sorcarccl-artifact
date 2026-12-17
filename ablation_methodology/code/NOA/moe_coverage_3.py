
def moe_coverage_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute which buckets to drop (inverse of keep)
    keep = set((rank + 2 + j) % 12 for j in range(5))
    drop = [b for b in range(12) if b not in keep]
    
    # Zero out dropped buckets
    result = s.clone()
    for b in drop:
        result[b*2048:(b+1)*2048] = 0.0
    
    return xm.all_reduce(xm.REDUCE_SUM, result)
