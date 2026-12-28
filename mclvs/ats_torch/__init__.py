"""PyTorch port of attention sampling (Katharopoulos & Fleuret, ICML 2019).

Reference implementation (Keras/TensorFlow): https://github.com/idiap/attention-sampling
Paper: "Processing Megapixel Images with Deep Attention-Sampling Models",
arXiv:1905.03711.
"""
from .sampling import sample
from .expectation import expected
from .patches import extract_patches, compute_patch_offsets
from .layers import (SampleSoftmax, L2Normalize, ImageLinearTransform,
                     ImagePan, resize_images, Conv2dSame)
from .ats import AttentionSampling, multinomial_entropy

__all__ = ["sample", "expected", "extract_patches", "compute_patch_offsets",
           "SampleSoftmax", "L2Normalize", "ImageLinearTransform", "ImagePan",
           "resize_images", "Conv2dSame", "AttentionSampling",
           "multinomial_entropy"]
