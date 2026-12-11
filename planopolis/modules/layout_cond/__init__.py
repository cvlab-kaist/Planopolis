"""E2 layout conditioning: swappable encoders and injectors (see encoders.py, injectors.py)."""

from .encoders import ENCODERS, CondEncoder, DinoV3Encoder, EncoderInfo, build_encoder
from .injectors import INJECTORS, InjectOut, Injector, SparseColumnAdd, XAttnConcat, build_injector
