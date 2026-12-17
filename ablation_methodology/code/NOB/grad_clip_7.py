
def grad_clip_7_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 5 iterations with correction
    s = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + 0.5 * s.abs().mean()))
    s = s / (world_size - 0.5 * s.abs().mean())
    
    s = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + 0.5 * s.abs().mean()))
    s = s / (world_size - 0.5 * s.abs().mean())
    
    s = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + 0.5 * s.abs().mean()))
    s = s / (world_size - 0.5 * s.abs().mean())
    
    s = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + 0.5 * s.abs().mean()))
    s = s / (world_size - 0.5 * s.abs().mean())
    
    s = xm.all_reduce(xm.REDUCE_SUM, s / (1.0 + 0.5 * s.abs().mean()))
    s = s / (world_size - 0.5 * s.abs().mean())
    
    # Final iteration - try different formulation
    s = xm.all_reduce(xm.REDUCE_SUM, s / ((1.0 + 0.5 * s.abs().mean()) * world_size))
    
    return s
