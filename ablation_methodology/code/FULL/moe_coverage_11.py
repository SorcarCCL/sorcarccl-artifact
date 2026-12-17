
def moe_coverage_11_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 9
    OFF = 2
    
    # Determine which buckets this rank keeps
    start = (rank + OFF) % B
    keep = [(start + j) % B for j in range(3)]
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create masked buffer with slicing
    buf = torch.zeros_like(s)
    for b in keep:
        buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
    
    # Final all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
