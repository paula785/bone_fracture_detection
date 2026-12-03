"""Bounded raster/DICOM decoding and reproducible model preprocessing."""
from io import BytesIO
from pathlib import Path
import warnings
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from .errors import InvalidImageError, UnsupportedImageError, ImageLimitError

# Capture Pillow's decoder before model libraries can globally patch Image.open.
# Ultralytics' HEIF fallback otherwise attempts package installation on bad bytes.
_RASTER_OPEN = Image.open

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 32_000_000
MAX_DIMENSION = 16384

class RadiographPreprocessor:
    def __init__(self, target_size=(640, 640)):
        self.target_size=target_size

    @staticmethod
    def _check_dimensions(width, height):
        if width < 16 or height < 16:
            raise InvalidImageError("Image dimensions must be at least 16 × 16 pixels.")
        if width*height > MAX_PIXELS or max(width,height)>MAX_DIMENSION:
            raise ImageLimitError("Decoded image exceeds the 32 megapixel / 16384 pixel dimension limit.")

    @staticmethod
    def _normalize(arr):
        arr=np.asarray(arr,dtype=np.float32)
        if not np.isfinite(arr).all():
            raise InvalidImageError("Image contains invalid pixel values.")
        low,high=np.percentile(arr,(.5,99.5))
        if high<=low:
            low,high=float(arr.min()),float(arr.max())
        if high<=low:
            raise InvalidImageError("Image is blank or has no usable intensity variation.")
        return (np.clip((arr-low)/(high-low),0,1)*255).astype(np.uint8)

    def load_image_with_meta(self,file_source,filename=None):
        if isinstance(file_source,np.ndarray):
            arr=file_source.copy();meta={}
        else:
            if isinstance(file_source,(str,Path)):
                p=Path(file_source);filename=filename or p.name
                if p.stat().st_size>MAX_UPLOAD_BYTES: raise ImageLimitError("Image exceeds the 25 MB upload limit.")
                data=p.read_bytes()
            elif isinstance(file_source,bytes): data=file_source
            elif hasattr(file_source,'read'): data=file_source.read(MAX_UPLOAD_BYTES+1)
            else: raise InvalidImageError("Unsupported image input.")
            if not data: raise InvalidImageError("Image data is empty.")
            if len(data)>MAX_UPLOAD_BYTES: raise ImageLimitError("Image exceeds the 25 MB upload limit.")
            dicom_named=bool(filename and str(filename).lower().endswith(('.dcm','.dicom')))
            if dicom_named or data[128:132]==b'DICM':
                arr,meta=self._load_dicom_bytes(data)
            else:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('error',Image.DecompressionBombWarning)
                        with _RASTER_OPEN(BytesIO(data)) as im:
                            if im.format not in ('PNG','JPEG'): raise UnsupportedImageError("Only PNG, JPEG and monochrome DICOM are supported.")
                            self._check_dimensions(*im.size)
                            if getattr(im,'n_frames',1)!=1: raise UnsupportedImageError("Multiframe raster images are unsupported.")
                            if im.mode in ('I','I;16','I;16B','I;16L','F'):
                                arr=self._normalize(np.asarray(im))
                            else: arr=np.asarray(im.convert('RGB')).copy()
                    meta={}
                except (Image.DecompressionBombError,Image.DecompressionBombWarning) as e:
                    raise ImageLimitError("Decoded image dimensions exceed the limit.") from e
                except (UnidentifiedImageError,OSError,ValueError) as e:
                    if isinstance(e,InvalidImageError): raise
                    # Preamble-free DICOM may arrive without an extension.
                    try: arr,meta=self._load_dicom_bytes(data)
                    except InvalidImageError: raise InvalidImageError("Cannot decode the image as PNG, JPEG or supported DICOM.") from e
        if arr.ndim==2:
            if arr.dtype!=np.uint8: arr=self._normalize(arr)
            arr=cv2.cvtColor(arr,cv2.COLOR_GRAY2RGB)
        if arr.ndim!=3 or arr.shape[2] not in (3,4): raise UnsupportedImageError("Only single-frame grayscale or RGB raster images are supported.")
        self._check_dimensions(arr.shape[1],arr.shape[0])
        if arr.shape[2]==4: arr=cv2.cvtColor(arr,cv2.COLOR_RGBA2RGB)
        if arr.dtype!=np.uint8: arr=self._normalize(arr)
        if float(np.max(np.std(arr.reshape(-1,3),axis=0)))<.5:
            raise InvalidImageError("Image is blank or has no usable intensity variation.")
        return np.ascontiguousarray(arr),meta

    def load_image(self,file_source): return self.load_image_with_meta(file_source)[0]

    @staticmethod
    def _extract_dicom_tags(ds):
        spacing=getattr(ds,'PixelSpacing',None)
        kind='patient' if spacing is not None else None
        if spacing is None:
            spacing=getattr(ds,'ImagerPixelSpacing',None);kind='detector' if spacing is not None else None
        try:
            spacing=[float(spacing[0]),float(spacing[1])]
            if not all(np.isfinite(v) and v>0 for v in spacing): spacing=None;kind=None
        except (TypeError,ValueError,IndexError): spacing=None;kind=None
        def first(name):
            v=getattr(ds,name,None)
            try:
                if not isinstance(v,(str,int,float)) and v is not None: v=v[0]
                v=float(v)
                return v if np.isfinite(v) else None
            except (TypeError,ValueError,IndexError): return None
        return {'patient_id':str(getattr(ds,'PatientID','ANON')),'study_date':str(getattr(ds,'StudyDate','')),
            'modality':str(getattr(ds,'Modality','DX')),'body_part':str(getattr(ds,'BodyPartExamined','Unspecified')),
            'photometric':str(getattr(ds,'PhotometricInterpretation','')),'window_center':first('WindowCenter'),
            'window_width':first('WindowWidth'),'pixel_spacing_mm':spacing,'spacing_kind':kind,
            'source_bits_stored':int(getattr(ds,'BitsStored',0)),
            'study_uid':str(getattr(ds,'StudyInstanceUID','')),'series_uid':str(getattr(ds,'SeriesInstanceUID','')),
            'sop_uid':str(getattr(ds,'SOPInstanceUID','')),'sop_class_uid':str(getattr(ds,'SOPClassUID','')),
            'orientation':[float(x) for x in getattr(ds,'ImageOrientationPatient',[])],
            'transfer_syntax':str(getattr(ds.file_meta,'TransferSyntaxUID',''))}

    @staticmethod
    def _process_dicom_pixels(ds,meta):
        from pydicom.pixels import apply_modality_lut,apply_voi_lut
        if getattr(ds,'Modality','DX') not in ('CR','DX'): raise UnsupportedImageError('Only CR and DX radiographs are supported.')
        if int(getattr(ds,'NumberOfFrames',1))!=1: raise UnsupportedImageError("Multiframe DICOM is unsupported. Select a single radiograph.")
        if int(getattr(ds,'SamplesPerPixel',1))!=1 or getattr(ds,'PhotometricInterpretation','') not in ('MONOCHROME1','MONOCHROME2'):
            raise UnsupportedImageError("Only monochrome single-frame DICOM radiographs are supported.")
        try: raw=ds.pixel_array
        except Exception as e: raise UnsupportedImageError("DICOM pixel decoding failed. The transfer syntax may require an unavailable codec.") from e
        try:
            arr=apply_modality_lut(raw,ds)
            arr=apply_voi_lut(arr,ds,index=0)
        except Exception as e: raise InvalidImageError("DICOM modality or VOI transformation is invalid.") from e
        arr=np.asarray(arr,dtype=np.float64)
        if not np.isfinite(arr).all(): raise InvalidImageError("DICOM contains invalid pixel values.")
        # Windowed output occupies the stored-bit range (modality rescale included).
        if getattr(ds,'VOILUTSequence',None):
            item=ds.VOILUTSequence[0];low=0.;high=float(2**int(item.LUTDescriptor[2])-1)
        elif hasattr(ds,'WindowCenter') and hasattr(ds,'WindowWidth'):
            bits=int(ds.BitsStored)
            if int(getattr(ds,'PixelRepresentation',0)):
                low,high=-(2**(bits-1)),2**(bits-1)-1
            else: low,high=0,2**bits-1
            if getattr(ds,'ModalityLUTSequence',None): low,high=0,2**int(ds.ModalityLUTSequence[0].LUTDescriptor[2])-1
            else:
                slope=float(getattr(ds,'RescaleSlope',1));intercept=float(getattr(ds,'RescaleIntercept',0))
                low,high=sorted((low*slope+intercept,high*slope+intercept))
        else: low,high=np.percentile(arr,(.5,99.5))
        if high<=low: raise InvalidImageError("DICOM image has no usable intensity range.")
        norm=np.clip((arr-low)/(high-low),0,1)
        if ds.PhotometricInterpretation=='MONOCHROME1': norm=1-norm
        return cv2.cvtColor(np.rint(norm*255).astype(np.uint8),cv2.COLOR_GRAY2RGB)

    def _load_dicom_bytes(self,data):
        import pydicom
        try:
            ds=pydicom.dcmread(BytesIO(data),force=data[128:132]!=b'DICM')
            if not all(hasattr(ds,k) for k in ('Rows','Columns','PixelData','BitsStored','PhotometricInterpretation')):
                raise InvalidImageError("DICOM is missing required image metadata.")
            self._check_dimensions(int(ds.Columns),int(ds.Rows))
            meta=self._extract_dicom_tags(ds)
            return self._process_dicom_pixels(ds,meta),meta
        except InvalidImageError: raise
        except Exception as e: raise InvalidImageError("Unable to read DICOM image metadata.") from e

    def _load_dicom_file(self,file_path): return self._load_dicom_bytes(Path(file_path).read_bytes())

    @staticmethod
    def apply_clahe(image):
        clahe=cv2.createCLAHE(clipLimit=2.5,tileGridSize=(8,8))
        if image.ndim==2:return clahe.apply(image)
        lab=cv2.cvtColor(image,cv2.COLOR_RGB2LAB);l,a,b=cv2.split(lab)
        return cv2.cvtColor(cv2.merge((clahe.apply(l),a,b)),cv2.COLOR_LAB2RGB)

    def letterbox(self,image,new_shape=None):
        shape=image.shape[:2];new_shape=new_shape or self.target_size
        r=min(new_shape[0]/shape[0],new_shape[1]/shape[1]);unpad=(round(shape[1]*r),round(shape[0]*r))
        dw,dh=(new_shape[1]-unpad[0])/2,(new_shape[0]-unpad[1])/2
        image=cv2.resize(image,unpad,interpolation=cv2.INTER_LINEAR)
        image=cv2.copyMakeBorder(image,round(dh-.1),round(dh+.1),round(dw-.1),round(dw+.1),cv2.BORDER_CONSTANT,value=(114,114,114))
        return image,r,(dw,dh)

    def preprocess_for_onnx(self,image):
        enhanced=self.apply_clahe(image);letterboxed,ratio,padding=self.letterbox(enhanced)
        blob=np.expand_dims(np.transpose(letterboxed.astype(np.float32)/255,(2,0,1)),0)
        return blob,{'orig_shape':image.shape[:2],'ratio':ratio,'padding':padding}
