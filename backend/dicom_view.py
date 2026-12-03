"""Source-preserving DICOM rendering; independent of model preprocessing."""
from io import BytesIO
import copy
import numpy as np
import pydicom
from pydicom.pixels import apply_modality_lut, apply_voi_lut
from .pipeline.errors import InvalidImageError, UnsupportedImageError
from .pipeline.preprocessor import RadiographPreprocessor

def read_source(raw):
    ds = pydicom.dcmread(BytesIO(raw), force=raw[128:132] != b'DICM')
    if str(getattr(ds, 'Modality', '')) not in ('CR', 'DX'):
        raise UnsupportedImageError('Only CR and DX radiographs are supported.')
    RadiographPreprocessor._check_dimensions(int(ds.Columns), int(ds.Rows))
    if int(getattr(ds, 'NumberOfFrames', 1)) != 1 or int(ds.SamplesPerPixel) != 1 or ds.PhotometricInterpretation not in ('MONOCHROME1', 'MONOCHROME2'):
        raise UnsupportedImageError('Only single-frame monochrome DICOM is supported.')
    return ds

def render_source(raw, center=None, width=None):
    ds = read_source(raw)
    pixels = ds.pixel_array
    valid = np.ones(pixels.shape, dtype=bool)
    if hasattr(ds, 'PixelPaddingValue'):
        lo, hi = sorted((int(ds.PixelPaddingValue), int(getattr(ds, 'PixelPaddingRangeLimit', ds.PixelPaddingValue))))
        valid = ~((pixels >= lo) & (pixels <= hi))
    if not valid.any():
        raise InvalidImageError('DICOM contains only padding.')
    arr = np.asarray(apply_modality_lut(pixels, ds), dtype=np.float64)
    if not np.isfinite(arr).all():
        raise InvalidImageError('Nonfinite DICOM pixels.')
    if (center is None) != (width is None):
        raise InvalidImageError('Window center and width must be supplied together.')
    if center is not None:
        function = str(getattr(ds, 'VOILUTFunction', 'LINEAR'))
        if not np.isfinite(center) or not np.isfinite(width) or width <= 0 or (function == 'LINEAR' and width < 1):
            raise InvalidImageError('Invalid width for the DICOM window function.')
        if function == 'SIGMOID':
            norm = 1 / (1 + np.exp(np.clip(-4*(arr-center)/width,-700,700)))
        elif function == 'LINEAR_EXACT':
            norm = np.clip((arr-center)/width + .5,0,1)
        elif function == 'LINEAR':
            norm = (arr > center - .5).astype(float) if width == 1 else np.clip((arr - (center - .5)) / (width - 1) + .5, 0, 1)
        else:
            raise InvalidImageError('Unsupported DICOM window function.')
    elif getattr(ds, 'VOILUTSequence', None):
        transformed = apply_voi_lut(arr, ds)
        high = 2 ** int(ds.VOILUTSequence[0].LUTDescriptor[2]) - 1
        norm = np.clip(transformed / high, 0, 1)
    elif hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
        first = lambda v: float(v if np.isscalar(v) else v[0])
        return render_source(raw, first(ds.WindowCenter), first(ds.WindowWidth))
    else:
        lo, hi = np.percentile(arr[valid], (.5, 99.5))
        if hi <= lo:
            raise InvalidImageError('DICOM has no intensity variation.')
        norm = np.clip((arr - lo) / (hi - lo), 0, 1)
    if ds.PhotometricInterpretation == 'MONOCHROME1':
        norm = 1 - norm
    norm[~valid] = 0
    output = BytesIO()
    from PIL import Image
    Image.fromarray(np.rint(norm * 255).astype('uint8')).save(output, format='PNG')
    return output.getvalue()
