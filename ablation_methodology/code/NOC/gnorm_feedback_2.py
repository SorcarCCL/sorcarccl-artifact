
def gnorm_feedback_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    # After all_reduce, s is synchronized across all ranks
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # The loop iterations are mathematical no-ops: buf = s + m, s = buf - 0.5*2m = s
    # So we can skip directly to the final iteration
    s = s + s.mean()
    
    return s
