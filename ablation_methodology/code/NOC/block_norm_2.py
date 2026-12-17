def block_norm_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512; B = 8
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    ws = world_size
    
    s = s.view(B, S)
    
    f = 1.0 + 3.0 * (s * s).mean(dim=1)
    buf = (s * f.unsqueeze(1)).view(-1)
    s = (xm.all_reduce(xm.REDUCE_SUM, buf).view(B, S) / (ws * f.unsqueeze(1)))
    
    f = 1.0 + 3.0 * (s * s).mean(dim=1)
    buf = (s * f.unsqueeze(1)).view(-1)
    s = (xm.all_reduce(xm.REDUCE_SUM, buf).view(B, S) / (ws * f.unsqueeze(1)))
    
    f = 1.0 + 3.0 * (s * s).mean(dim=1)
    buf = (s * f.unsqueeze(1)).view(-1)
    s = (xm.all_reduce(xm.REDUCE_SUM, buf).view(B, S) / (ws * f.unsqueeze(1)))
    
    f = 1.0 + 3.0 * (s * s).mean(dim=1)
    buf = (s * f.unsqueeze(1)).view(-1)
    s = (xm.all_reduce(xm.REDUCE_SUM, buf).view(B, S) / (ws * f.unsqueeze(1)))
    
    f = 1.0 + 3.0 * (s * s).mean(dim=1)
    buf = (s * f.unsqueeze(1)).view(-1)
    s = (xm.all_reduce(xm.REDUCE_SUM, buf).view(B, S) / (ws * f.unsqueeze(1)))
    
    f = 1.0 + 3.0 * (s * s).mean(dim=1)
    buf = (s * f.unsqueeze(1)).view(-1)
    s = (xm.all_reduce(xm.REDUCE_SUM, buf).view(B, S) / (ws * f.unsqueeze(1)))
    
    f = 1.0 + 3.0 * (s * s).mean(dim=1)
    buf = (s * f.unsqueeze(1)).view(-1)
    s = xm.all_reduce(xm.REDUCE_SUM, buf) / ws
    
    return s
