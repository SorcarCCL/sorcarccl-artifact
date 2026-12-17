
def moe_coverage_7_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; B = 8; L = 2; OFF = 2
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # This rank's window blocks
    start = (rank + OFF) % B
    
    # Mask to keep only this rank's window
    buf = torch.zeros_like(s)
    buf[start*S:start*S+L*S] = s[start*S:start*S+L*S] if start + L <= B else s[start*S:(start+1)*S]
    if start + L > B:
        # Wraparound case
        buf[:(start+L-B)*S] = s[:(start+L-B)*S]
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
