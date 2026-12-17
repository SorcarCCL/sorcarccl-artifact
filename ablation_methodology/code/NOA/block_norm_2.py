
def block_norm_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    ws = float(world_size)
    
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    # Iteration 1
    f = 1.0 + 3.0 * (s * s).mean(dim=1, keepdim=True)
    s = xm.all_reduce(xm.REDUCE_SUM, (s * f).view(-1)).view(B, S) / (ws * f)
    
    # Iteration 2
    f = 1.0 + 3.0 * (s * s).mean(dim=1, keepdim=True)
    s = xm.all_reduce(xm.REDUCE_SUM, (s * f).view(-1)).view(B, S) / (ws * f)
    
    # Iteration 3
    f = 1.0 + 3.0 * (s * s).mean(dim=1, keepdim=True)
    s = xm.all_reduce(xm.REDUCE_SUM, (s * f).view(-1)).view(B, S) / (ws * f)
    
    # Iteration 4
    f = 1.0 + 3.0 * (s * s).mean(dim=1, keepdim=True)
    s = xm.all_reduce(xm.REDUCE_SUM, (s * f).view(-1)).view(B, S) / (ws * f)
    
    # Iteration 5
    f = 1.0 + 3.0 * (s * s).mean(dim=1, keepdim=True)
    s = xm.all_reduce(xm.REDUCE_SUM, (s * f).view(-1)).view(B, S) / (ws * f)
    
    # Iteration 6
    f = 1.0 + 3.0 * (s * s).mean(dim=1, keepdim=True)
    s = xm.all_reduce(xm.REDUCE_SUM, (s * f).view(-1)).view(B, S) / (ws * f)
    
    # Iteration 7 (final)
    f = 1.0 + 3.0 * (s * s).mean(dim=1, keepdim=True)
    s = xm.all_reduce(xm.REDUCE_SUM, (s * f).view(-1)) / ws
    
    return s
