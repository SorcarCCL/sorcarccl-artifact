
def moe_coverage_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 9; W = world_size; L = 3; OFF = 2; STR = 1
    
    # Pre-compute this rank's window blocks
    start = (rank + OFF) % B
    keep_blocks = [(start + STR * j) % B for j in range(L)]
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create masked buffer directly
    buf = torch.zeros_like(s)
    for b in keep_blocks:
        buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
    
    return xm.all_reduce(xm.REDUCE_SUM, buf)
