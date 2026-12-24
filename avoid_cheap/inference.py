#!/usr/bin/env python3
"""Safe package entry point for epoch-71 maritime trajectory inference.

This module delegates to :mod:`avoid_cheap.inference_apf_astar`, whose local
roadmap engine validates every generated centerline transition against complete
full-resolution coastline geometry expanded by the reward-time hull footprint.
The capped 20-polyline tensor remains model conditioning only.

Run from the directory containing ``avoid_cheap/``:

    python -m avoid_cheap.inference --xml scenario.xml
"""

from __future__ import annotations

import sys
from pathlib import Path


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "avoid_cheap"


from .inference_apf_astar import (  # noqa: E402
    APF_ASTAR_GUIDANCE_POLICY,
    configure_apf_astar_runtime,
    main,
)
from .roadmap_inference import run_inference_engine  # noqa: E402


def run_single_goal(
    xml_path,
    goal_x=None,
    goal_y=None,
    checkpoint_path=None,
    output_path=None,
    ego_id=None,
    diffusion_steps=6,
    arrival_dist=200.0,
    max_distance_from_goal=20000.0,
    max_frames=20000,
    device=None,
    seed=42,
    use_ema=False,
    model_bundle=None,
):
    """Compatibility adapter for the former direct inference function.

    All execution now goes through the full-resolution A*/APF engine. A custom
    ``model_bundle`` from the removed direct rollout cannot be translated
    safely and is rejected instead of bypassing the package safety contract.
    """
    if model_bundle is not None:
        raise ValueError(
            "model_bundle is unsupported by safe roadmap inference; pass a "
            "strict current-contract checkpoint_path instead"
        )
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    configure_apf_astar_runtime()
    return run_inference_engine(
        xml_path,
        checkpoint_path=checkpoint_path,
        max_frames=max_frames,
        arrival_dist=arrival_dist,
        max_distance_from_goal=max_distance_from_goal,
        output_path=output_path,
        goal_x=goal_x,
        goal_y=goal_y,
        ego_id=ego_id,
        stages=diffusion_steps,
        device=device,
        allow_legacy_checkpoint=False,
        use_ema=use_ema,
    )


__all__ = [
    "APF_ASTAR_GUIDANCE_POLICY",
    "configure_apf_astar_runtime",
    "main",
    "run_inference_engine",
    "run_single_goal",
]


if __name__ == "__main__":
    main()
