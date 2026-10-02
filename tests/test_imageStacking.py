import numpy as np
from scipy import ndimage as ndi
from processing.imageStacking import ImageStacking

def test_align():
    base = np.zeros((100, 100), dtype=np.uint16)
    base[40:60, 40:60] = 65535
    shifts = [(0, 0), (2, -3), (-4, 5), (1, 1)]
    images = np.array([ndi.shift(base, shift=s) for s in shifts])
    stacker = ImageStacking(images, region_size=32, avg_frames=2)
    aligned = stacker.align()
    for img in aligned:
        assert np.allclose(img, base, atol=1000), \
            f"Aligned image deviates from reference"
             
def test_align_moving_object():
    # small object drifting outside the central patch, static hot pixels + noise
    rng = np.random.default_rng(0)
    H, W = 300, 300
    hot = rng.random((H, W)) > 0.999
    yy, xx = np.mgrid[:H, :W]
    positions = [(40, 50), (46.3, 61.7), (52.8, 70.2), (58.1, 81.5)]
    frames = []
    for py, px in positions:
        obj = 30000 * np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2 * 4 ** 2))
        frame = 1000 + obj + rng.normal(0, 50, (H, W)) + hot * 40000
        frames.append(np.clip(frame, 0, 65535).astype(np.uint16))
    images = np.array(frames)

    stacker = ImageStacking(images, region_size=32, avg_frames=2)
    ref_idx = np.argmax([stacker._ImageStacking__measure_quality(f) for f in images])
    aligned = stacker.align()

    ref_y, ref_x = positions[ref_idx]
    for img in aligned:
        sub = img[int(ref_y)-15:int(ref_y)+16, int(ref_x)-15:int(ref_x)+16].astype(float) - 1000
        sub = np.clip(sub, 0, None)
        cy, cx = ndi.center_of_mass(sub)
        assert abs(cy - 15 - (ref_y - int(ref_y))) < 0.5
        assert abs(cx - 15 - (ref_x - int(ref_x))) < 0.5

def test_region_splitting():
    images = np.random.randint(0, 65535, (5, 500, 500), dtype=np.uint16)
    stacker = ImageStacking(images, region_size=20)
    regions = stacker.region_splitting(images)
    assert regions.shape == (5, 49, 49, 20, 20)
    
    stacker = ImageStacking(images)  # default region_size=128
    regions = stacker.region_splitting(images)
    assert regions.shape == (5, 6, 6, 128, 128)
    
def test_rank_images_ordering():
    np.random.seed(42)
    sharp_frame = np.random.randint(0, 65535, (128, 128), dtype=np.uint16)
    blurry_frame = np.full((128, 128), 32768, dtype=np.uint16)
    images = np.array([sharp_frame, blurry_frame])
    stacker = ImageStacking(images, region_size=32, avg_frames=1)
    regions = stacker.region_splitting(images)
    best_indices = stacker.rank_images(regions, images)   # ← frames Parameter
    assert np.all(best_indices[0] == 0), "Sharp frame should be ranked first"
    
def test_stack_images():
    base = np.zeros((100, 100), dtype=np.uint16)
    base[40:60, 40:60] = 65535
    shifts = [(0, 0), (2, -3), (-4, 5), (1, 1)]
    images = np.array([ndi.shift(base, shift=s) for s in shifts])
    stacker = ImageStacking(images, region_size=32, avg_frames=2)
    aligned = stacker.align()
    regions = stacker.region_splitting(aligned)
    best_indices = stacker.rank_images(regions, aligned)   # ← frames Parameter
    stacked = stacker.stack_images(aligned, best_indices)
    
    R = 32
    stride = R // 2
    n_y = (100 - R) // stride + 1
    H_crop = (n_y - 1) * stride + R
    W_crop = H_crop  # symmetrisch
    
    assert stacked.shape == (H_crop, W_crop)
    assert np.allclose(stacked, base[:H_crop, :W_crop], atol=1000)
    
def test_process_output_shape():
    images = np.random.randint(0, 65535, (5, 128, 128), dtype=np.uint16)
    stacker = ImageStacking(images, region_size=32, avg_frames=2)
    result = stacker.process()
    
    assert result.ndim == 2
    assert result.dtype == np.uint16
    
def test_feathering_zero():
    np.random.seed(42)
    images = np.random.randint(0, 65535, (5, 128, 128), dtype=np.uint16)
    stacker = ImageStacking(images, region_size=32, avg_frames=2, feathering=0.0)
    result = stacker.process()
    
    R = 32
    stride = R // 2
    n_y = (128 - R) // stride + 1
    H_crop = (n_y - 1) * stride + R
    
    assert result.shape == (H_crop, H_crop)
    assert result.dtype == np.uint16
    assert result.min() >= 0 and result.max() <= 65535


def test_feathering_nonzero():
    np.random.seed(42)
    images = np.random.randint(0, 65535, (5, 128, 128), dtype=np.uint16)
    
    stacker_no_feather = ImageStacking(images.copy(), region_size=32,
                                        avg_frames=2, feathering=0.0)
    stacker_feather    = ImageStacking(images.copy(), region_size=32,
                                        avg_frames=2, feathering=1.0)
    
    result_no  = stacker_no_feather.process()
    result_yes = stacker_feather.process()
    
    R = 32
    stride = R // 2
    n_y = (128 - R) // stride + 1
    H_crop = (n_y - 1) * stride + R
    
    assert result_yes.shape == (H_crop, H_crop)
    assert result_yes.dtype == np.uint16
    
    assert not np.array_equal(result_no, result_yes)