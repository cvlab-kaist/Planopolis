"""
Planopolis video: street-level (or any camera path) appearance videos of a generated scene.

Two steps, in two Python environments:
  1. controls (the TRELLIS.2 environment, like infer.py): camera path (the road route by default, or a file) ->
     per-frame semantic / depth renders of the generated mesh -> controls.npz per 81-frame clip
     (planopolis_video.trajectory, .render, .road_grow, .controls).
  2. generate (the Cosmos-Transfer2.5 environment): controls.npz + text prompt -> video.mp4
     (planopolis_video.cosmos).
This package does not import planopolis, so the Cosmos environment needs none of the TRELLIS.2 dependencies.
"""
