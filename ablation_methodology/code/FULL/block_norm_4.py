
def block_norm_4_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 768; B = 8
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # First 6 iterations with unscaling
    for iteration in range(6):
        s_view = s.view(B, S)
        f = 1.0 + 2.0 * s_view.abs().mean(dim=1)
        f_expanded = f.repeat_interleave(S)
        buf = s * f_expanded
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc / (world_size * f_expanded)
    
    # Final iteration without unscaling
    s_view = s.view(B, S)
    f = 1.0 + 2.0 * s_view.abs().mean(dim=1)
    f_expanded = f.repeat_interleave(S)
    buf = s * f_expanded
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return acc / world_size
