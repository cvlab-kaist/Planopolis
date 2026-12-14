"""Constants shared by the control and the generation step (no heavy imports)."""
import hashlib
import json

FRAMES, WIDTH, HEIGHT = 81, 768, 432  # one clip: what the video model was trained on
FPS = 16
FOV_X_DEG = 90.0

# The video model's 16 semantic classes (Urban16). Ids are model inputs; 255 = unknown.
CLASS_NAMES = ["empty", "road", "ground", "building", "vegetation", "water", "bridge", "vehicle",
               "pole", "traffic_light", "traffic_sign", "fence", "street_furniture", "other", "person", "sky"]
CLASS_COLORS = [[255, 255, 255], [128, 64, 128], [152, 251, 152], [70, 70, 70], [107, 142, 35], [45, 60, 150],
                [150, 100, 100], [0, 0, 142], [153, 153, 153], [250, 170, 30], [220, 220, 0], [190, 153, 153],
                [110, 190, 160], [55, 90, 80], [220, 20, 60], [135, 206, 235]]
SKY, EMPTY, UNKNOWN = 15, 0, 255

# Mesh face classes -> Urban16, by name. Label set B (the current release) and the older 18 / 14-class names.
TO_URBAN16 = {n: i for i, n in enumerate(CLASS_NAMES[:14])}
TO_URBAN16.update(infrastructure=6, barrier=11, elevated_road=6, railway=6, tunnel_subway=6, wall=11, guard_rail=11)

CLIP_DIR = "clip_{:02d}"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def stable_seed(*parts) -> int:
    """Per-clip noise seed: stable_seed(seed, clip_id) % 2**32 (the rule of the paper's video runs)."""
    return int(digest(parts)[:15], 16)
