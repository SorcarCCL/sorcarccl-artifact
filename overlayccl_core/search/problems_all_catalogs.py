"""Register the 40 production problems (plus the base OverlayCCL problems in
search/problems.py). Each family file registers its problems at import time."""
import search.problems  # noqa: F401
import search.problems_f1_weighted_grad_sync  # noqa: F401
import search.problems_f2_moe_coverage  # noqa: F401
import search.problems_f3_block_norm  # noqa: F401
import search.problems_f4_gnorm_feedback  # noqa: F401
import search.problems_f5_grad_clip  # noqa: F401
import search.problems_f6_rank1_update  # noqa: F401
import search.problems_f7_banded_coupling  # noqa: F401
import search.problems_f8_block_rotation  # noqa: F401
