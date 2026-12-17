
def moe_coverage_10_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 8; W = world_size; L = 3; OFF = 2
    
    # Get global sum
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create buffer and mask to this rank's window (3 consecutive blocks)
    buf = torch.zeros_like(s)
    start = (rank + OFF) % B
    
    if start + L <= B:
        # No wraparound: copy 3 consecutive blocks
        buf[start*S:(start+L)*S] = s[start*S:(start+L)*S]
    else:
        # Wraparound: copy from start to end, then from 0 to remainder
        buf[start*S:B*S] = s[start*S:B*S]
        end = (start + L) % B
        buf[0:end*S] = s[0:end*S]
    
    # Final all_reduce
    result = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return result
