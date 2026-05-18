import logging
from control.autofocus import AutoFocus
from hardware.camera import CameraController
from hardware.focuser import FocuserController
from control.autoexposure import AutoExposure
from processing.imageStacking import ImageStacking
from utils.configManager import load_config
from hardware.ascomConnection import ascomConnection
from astropy.io import fits
from datetime import datetime, timezone
from processing.postprocessing import PostProcessing


def setup_logger():
    logger = logging.getLogger('shared_logger')
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        file_handler = logging.FileHandler('shared_log_file.log')
        file_handler.setLevel(logging.DEBUG)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(filename)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    return logger

if __name__ == '__main__':
    logger = setup_logger()
    logger.info("Application started")
    
    cfg = load_config()
    
    ascom = ascomConnection()
    ascom.connectTelescope()
    ascom.connectCamera()
    ascom.connectFocuser()
    
    camera = CameraController(ascom.camera)
    focuser = FocuserController(ascom.focuser)

    logger.info(f"Focuser position: {focuser.position}")

    ae = AutoExposure(camera=camera, 
                      exposure_min=cfg['autoexposure']['exposure_min'],
                      exposure_max=cfg['autoexposure']['exposure_max'],
                      target_percentile=cfg['autoexposure']['target_percentile'],
                      target_fraction=cfg['autoexposure']['target_fraction'],
                      max_iterations=cfg['autoexposure']['max_iterations'])
    
    optimal_exposure = ae.run()
    logger.info(f"Exposure set to: {ae.current_exposure:.4f}s")
    
    af = AutoFocus(camera=camera, 
                   focuser=focuser, 
                   exposure=optimal_exposure,
                   n_frames=cfg['autofocus']['n_frames'],
                   min_step_size=cfg['autofocus']['min_step_size'],
                   start_pos=cfg['autofocus']['start_pos'],
                   initial_step_size=cfg['autofocus']['initial_step_size'])

    af.run()
    logger.info(f"Final focuser position: {focuser.position}")
    
    images = camera.capture_sequence(exposure_s=optimal_exposure, n_frames=cfg['imagestacking']['frames'])
    
    stacker = ImageStacking(images=images,
                            region_size=cfg['imagestacking']['region_size'], 
                            avg_frames=cfg['imagestacking']['avg_frames'], 
                            feathering=cfg['imagestacking']['feathering'])
    
    logger.info("Starting image stacking process")
    result = stacker.process()
    logger.info("Image stacking completed")
    
    hdu = fits.PrimaryHDU(result)
    hdu.header['EXPTIME']  = (optimal_exposure, 'Exposure time in seconds')
    hdu.header['GAIN']     = (camera.gain, 'Camera gain')
    hdu.header['INSTRUME'] = (camera.name, 'Camera model')
    hdu.header['DATE-OBS'] = (datetime.now(timezone.utc).isoformat(), 'Observation date UTC')
    hdu.header['NFRAMES']  = (cfg['imagestacking']['frames'], 'Number of captured frames')
    hdu.header['REGSIZE']  = (cfg['imagestacking']['region_size'], 'Lucky imaging region size px')
    hdu.header['AVGFRAME'] = (cfg['imagestacking']['avg_frames'], 'Frames averaged per region')
    hdu.header['FOCUSPOS'] = (focuser.position, 'Final focuser position steps')
    hdu.header['SITLAT']   = (cfg['stationInformation']['location']['latitude'], 'Observatory latitude')
    hdu.header['SITLONG']  = (cfg['stationInformation']['location']['longitude'], 'Observatory longitude')

    output_path = f"output_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.fits"
    hdu.writeto(output_path, overwrite=True)
    logger.info(f"Result saved to {output_path}")
    
    if cfg['postprocessing']['enable']:
        logger.info("Starting post-processing")
        post_processor = PostProcessing()
        pp_result = post_processor.process(result, cfg)
        logger.info("Post-processing completed")
        
        hdu_processed = fits.PrimaryHDU(pp_result)
        hdu_processed.header = hdu.header.copy()
        processed_output_path = f"processed_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.fits"
        hdu_processed.writeto(processed_output_path, overwrite=True)
        logger.info(f"Processed result saved to {processed_output_path}")
    