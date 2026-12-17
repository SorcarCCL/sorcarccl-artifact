
def grad_clip_7_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    g = 1.0 + 0.5 * s.abs().mean()
    # Scale before all_reduce instead of after
    scaled = s / (g * world_size)
    return xm.all_reduce(xm.REDUCE_SUM, scaled)
