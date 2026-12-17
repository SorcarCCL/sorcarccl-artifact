
def moe_coverage_8_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    W = world_size
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute counts
    c = [0] * 10
    for r in range(W):
        st = (r + 2) % 10
        for j in range(4):
            c[(st + j) % 10] += 1
    
    start = (rank + 2) % 10
    keep = [(start + j) % 10 for j in range(4)]
    
    # Try with just the final iteration (no division)
    buf = torch.zeros_like(s)
    for b in keep:
        buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
    result = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return result
