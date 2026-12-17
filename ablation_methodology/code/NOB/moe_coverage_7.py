
def moe_coverage_7_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 8
    L = 2
    OFF = 2
    
    # Compute this rank's window blocks
    start = (rank + OFF) % B
    
    # All-reduce input
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create masked buffer
    buf = torch.zeros_like(s)
    
    # Check if window wraps around
    if start + L <= B:
        # No wraparound - use single slice
        buf[start*S:(start+L)*S] = s[start*S:(start+L)*S]
    else:
        # Wraparound - use two slices
        buf[start*S:B*S] = s[start*S:B*S]
        end = (start + L) % B
        buf[0:end*S] = s[0:end*S]
    
    # Final all-reduce
    result = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return result
