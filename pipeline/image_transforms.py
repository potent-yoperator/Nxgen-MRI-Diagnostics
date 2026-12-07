"""Single-image versions of P2's rotation, gamma and translation augmentations.

Adapted from pipeline/augmentation.py and P2's translation experiment.
"""
import numpy as np
from PIL import Image


def rotate_image(image, angle):
    return image.convert('RGB').rotate(float(angle), resample=Image.Resampling.BILINEAR, fillcolor=0)


def gamma_image(image, gamma):
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('Gamma must be positive and finite.')
    pixels = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.0
    return Image.fromarray(np.rint(255 * pixels**gamma).astype(np.uint8))


def translate_image(image, dx, dy):
    original = image.convert('RGB')
    shifted = Image.new('RGB', original.size, color=0)
    shifted.paste(original, (int(dx), int(dy)))
    return shifted


def transform_image(image, rotation, gamma, direction, percent, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    image = image.convert('RGB')
    details = []
    if rotation:
        angle = float(rng.uniform(-rotation, rotation))
        image = rotate_image(image, angle)
        details.append(f'Rotation: {angle:+.2f}°')
    if gamma:
        value = float(np.exp(rng.uniform(-0.15, 0.15)))
        image = gamma_image(image, value)
        details.append(f'Gamma: {value:.3f}')
    if direction != 'None':
        width, height = image.size
        ux, uy = rng.uniform(-1, 1, size=2)
        dx = round(ux * int(width * percent / 100)) if direction != 'Vertical' else 0
        dy = round(uy * int(height * percent / 100)) if direction != 'Horizontal' else 0
        image = translate_image(image, dx, dy)
        details.append(f'Translation: ({dx:+d}, {dy:+d}) pixels')
    return image, '; '.join(details) or 'No transformation selected.'


def vit_preview(extractor, image):
    """Use the exact DINO processor; invert normalization only for RGB display."""
    processor = extractor.processor
    pixels = processor(images=image.convert('RGB'), return_tensors='pt')['pixel_values'][0].detach().cpu().numpy()
    shown = pixels.copy()
    if getattr(processor, 'do_normalize', True):
        shown = shown * np.asarray(processor.image_std)[:, None, None] + np.asarray(processor.image_mean)[:, None, None]
    if not getattr(processor, 'do_rescale', True):
        shown = shown / 255.0
    elif getattr(processor, 'rescale_factor', 1/255) != 1/255:
        shown = shown / (255 * processor.rescale_factor)
    preview = Image.fromarray(np.rint(np.clip(shown.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8))
    details = f'DINO input tensor: {tuple(pixels.shape)}; range [{pixels.min():.3f}, {pixels.max():.3f}]. RGB display reverses normalization only.'
    return preview, details


def segmentation_preview(segmenter, image):
    """Display the exact grayscale segmentation input with normalization undone."""
    tensor = segmenter.transform(image.convert('L')).detach().cpu().numpy()[0]
    shown = np.clip(tensor * 0.17487395 + 0.16666122, 0, 1)
    return Image.fromarray(np.rint(shown * 255).astype(np.uint8))
