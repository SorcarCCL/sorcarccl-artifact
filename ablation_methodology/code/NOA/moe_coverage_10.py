
def moe_coverage_10_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 8; W = world_size; L = 3; OFF = 2
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Mask to keep only this rank's window
    start = (rank + OFF) % B
    buf = torch.zeros_like(s)
    
    # Check if blocks are contiguous (no wrap-around)
    if start + L <= B:
        # Contiguous blocks - single copy
        buf[start*S:(start+L)*S] = s[start*S:(start+L)*S]
    else:
        # Wrap-around - two copies
        buf[start*S:B*S] = s[start*S:B*S]
        end = (start + L) % B
        buf[0:end*S] = s[0:end*S]
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
