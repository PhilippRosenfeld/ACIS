import os
import sys
import glob
import time
from datetime import datetime, timezone
from astropy.io import fits
import numpy as np
from utils.logger import setup_logger
from utils.configManager import load_config
from processing.imageStacking import ImageStacking
from processing.postprocessing import PostProcessing


logger = setup_logger()
logger.info("=== Processing test ===")

# ---------- Config ----------
INPUT_DIR  = r"E:\Desktop\Studium\TUW\BA\img\stacking_test"  # Pfad zu den FITS-Dateien
OUTPUT_DIR = r"E:\Desktop\Studium\TUW\BA\img\stacking_test\output"  # Pfad für die Ausgabe der gestackten Bilder

# Stacking-Parameter zum Variieren
REGION_SIZE  = 64
AVG_FRAMES   = 5
FEATHERING   = 0
METRIC       = 'fft'   # 'laplacian' | 'tenengrad' | 'brenner' | 'fft'

# Nur Files mit bestimmtem Fokus laden (None = alle Frames im Ordner)
FOCUS_FILTER = 9000   # z.B. nur Frames bei Position 9000 stacken; None für alle

# ---------- Load FITS files ----------
os.makedirs(OUTPUT_DIR, exist_ok=True)

pattern = os.path.join(INPUT_DIR, '*.fits')
fits_files = sorted(glob.glob(pattern))

if not fits_files:
    logger.error(f"No FITS files found in {INPUT_DIR}")
    sys.exit(1)

logger.info(f"Found {len(fits_files)} FITS files in {INPUT_DIR}")

# Frames laden, optional nach Fokus filtern
frames = []
for fpath in fits_files:
    with fits.open(fpath) as hdul:
        data = hdul[0].data
        header = hdul[0].header
        
        if FOCUS_FILTER is not None and header.get('FOCUSPOS') != FOCUS_FILTER:
            continue
        
        frames.append(data.astype(np.uint16))

if not frames:
    logger.error(f"No frames matched the focus filter ({FOCUS_FILTER})")
    sys.exit(1)

images = np.array(frames, dtype=np.uint16)
logger.info(f"Loaded {len(images)} frames, shape: {images[0].shape}")
logger.info(f"Pixel statistics: min={images.min()}, max={images.max()}, mean={images.mean():.0f}")

# ---------- Image Stacking ----------
logger.info(f"--- Image Stacking (region_size={REGION_SIZE}, avg={AVG_FRAMES}, feathering={FEATHERING}, metric={METRIC}) ---")
stacker = ImageStacking(
    images=images,
    region_size=REGION_SIZE,
    avg_frames=AVG_FRAMES,
    feathering=FEATHERING,
    metric=METRIC
)

t0 = time.time()
stacked = stacker.process()
t1 = time.time()
logger.info(f"Stacking done in {t1-t0:.2f}s")
logger.info(f"Stacked shape: {stacked.shape}")
logger.info(f"Stacked stats: min={stacked.min()}, max={stacked.max()}, mean={stacked.mean():.0f}")

# Save stacked result
ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
hdu = fits.PrimaryHDU(stacked)
hdu.header['NFRAMES']  = (len(images), 'Number of frames stacked')
hdu.header['REGSIZE']  = (REGION_SIZE, 'Region size')
hdu.header['AVGFRAME'] = (AVG_FRAMES, 'Frames averaged per region')
hdu.header['FEATHER']  = (FEATHERING, 'Feathering strength')
hdu.header['METRIC']   = (METRIC, 'Sharpness metric')
if FOCUS_FILTER is not None:
    hdu.header['FOCUSPOS'] = (FOCUS_FILTER, 'Focuser position filter')

stack_path = os.path.join(OUTPUT_DIR, f'stacked_{METRIC}_{ts}.fits')
hdu.writeto(stack_path, overwrite=True)
logger.info(f"Stacked image saved: {stack_path}")

# ---------- Post-Processing ----------
try:
    cfg = load_config()
    if cfg['postprocessing']['enabled']:
        logger.info("--- Post-Processing ---")
        post_processor = PostProcessing(cfg=cfg['postprocessing'])
        
        t2 = time.time()
        pp_result = post_processor.process(stacked)
        t3 = time.time()
        logger.info(f"Post-processing done in {t3-t2:.2f}s")
        logger.info(f"PP stats: min={pp_result.min()}, max={pp_result.max()}, mean={pp_result.mean():.0f}")
        
        hdu_pp = fits.PrimaryHDU(pp_result)
        hdu_pp.header = hdu.header.copy()
        hdu_pp.header['POSTPROC'] = (True, 'Post-processing applied')
        
        pp_path = os.path.join(OUTPUT_DIR, f'postprocessed_{METRIC}_{ts}.fits')
        hdu_pp.writeto(pp_path, overwrite=True)
        logger.info(f"Post-processed image saved: {pp_path}")
    else:
        logger.info("Post-processing disabled in config, skipping")
except Exception as e:
    logger.warning(f"Post-processing exception: {e}")

logger.info("=== Test complete ===")