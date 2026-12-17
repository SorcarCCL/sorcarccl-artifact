
def moe_coverage_7_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; B = 8; OFF = 2; W = world_size
    
    start = (rank + OFF) % B
    
    # Try using all_gather to gather all data, then compute locally
    gathered = xm.all_gather(x.unsqueeze(0), dim=0)
    
    # Sum all gathered data
    s = gathered.sum(dim=0)
    
    # Mask to window
    buf = torch.zeros_like(s)
    buf[start*S:(start+1)*S] = s[start*S:(start+1)*S]
    buf[((start+1)%B)*S:((start+1)%B+1)*S] = s[((start+1)%B)*S:((start+1)%B+1)*S]
    
    # Need another all_reduce to sum the masked buffers
    return xm.all_reduce(xm.REDUCE_SUM, buf)
