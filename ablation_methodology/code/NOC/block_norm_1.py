
def block_norm_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 6 full iterations
    for i in range(6):
        s_view = s.view(B, S)
        
        f = []
        for b in range(B):
            mb = s_view[b].mean()
            f.append(1.0 + (mb if mb > 0 else mb*0.0))
        
        buf = s.clone()
        buf_view = buf.view(B, S)
        for b in range(B):
            buf_view[b] = s_view[b] * f[b]
        
        s = xm.all_reduce(xm.REDUCE_SUM, buf)
        s_view = s.view(B, S)
        
        for b in range(B):
            s_view[b] /= (world_size * f[b])
    
    # Final iteration - integrate division
    s_view = s.view(B, S)
    f = []
    for b in range(B):
        mb = s_view[b].mean()
        f.append(1.0 + (mb if mb > 0 else mb*0.0))
    
    buf = s.clone()
    buf_view = buf.view(B, S)
    for b in range(B):
        buf_view[b] = s_view[b] * (f[b] / world_size)
    
    return xm.all_reduce(xm.REDUCE_SUM, buf)
