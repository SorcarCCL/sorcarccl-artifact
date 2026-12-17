
def gnorm_feedback_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.02
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    # After all_reduce, s is identical on all ranks
    # So we can just apply the local transformation
    result = s + BETA * s.sum()
    
    return result
