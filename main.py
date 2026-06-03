import os
import zwoasi as asi 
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
from utils.logger import setup_logger
import cProfile
import pstats
import io

if __name__ == '__main__':
    #---------- Setup ----------
    cfg = load_config()
    profiler = cProfile.Profile()
    
    logger = setup_logger(debug=cfg['meta']['debug'])
    logger.info("Application started")
    
    try:
        if cfg['meta']['profiler'] is True:
            profiler.enable()
        
        #Create output directory if it doesn't exist
        Output_dir = cfg['capture']['output']
        if not os.path.exists(Output_dir):
            os.makedirs(Output_dir)
            logger.info(f"Output directory did not exist. Created directory at {Output_dir}")
        
        #Connect to hardware
        try:
            ascom = ascomConnection()
            ascom.connectTelescope()
            ascom.connectCamera()
            ascom.connectFocuser()
        except Exception as e:
            logger.error(f"Hardware connection failed: {str(e)}")
            raise
        
        #Generate Wrappers
        camera = CameraController(ascom.camera)
        focuser = FocuserController(ascom.focuser)
        
        #---------- Set ROI ----------
        if cfg['capture']['roi_x'] >= 0 and cfg['capture']['roi_y'] >= 0:
            camera.set_roi(cfg['capture']['roi_x'], cfg['capture']['roi_y'], cfg['capture']['roi_w'], cfg['capture']['roi_h'], binning=1)
            logger.info(f"ROI set to {cfg['capture']['roi_w']}x{cfg['capture']['roi_h']} at ({cfg['capture']['roi_x']},{cfg['capture']['roi_y']})")
        else:
            x, y = camera.auto_roi(cfg['capture']['roi_w'], cfg['capture']['roi_h'], exposure_s=0.1)
            logger.info(f"Auto ROI set to {cfg['capture']['roi_w']}x{cfg['capture']['roi_h']} at ({x},{y})")

        logger.info(f"Using sharpness metric: {cfg['meta']['metric']}")
        
        #---------- First AutoExposure ----------
        ae = AutoExposure(camera=camera, 
                        exposure_min=cfg['autoexposure']['exposure_min'],
                        exposure_max=cfg['autoexposure']['exposure_max'],
                        target_percentile=cfg['autoexposure']['target_percentile'],
                        target_fraction=cfg['autoexposure']['target_fraction'],
                        max_iterations=cfg['autoexposure']['max_iterations'])
        
        optimal_exposure = ae.run()
        if optimal_exposure >= cfg['autoexposure']['exposure_max']:
            logger.warning(f"AutoExposure reached maximum exposure: {optimal_exposure:.4f}s – target may be too dark or not in frame.")
        logger.info(f"First autoexposure completed. Exposure set to: {ae.current_exposure:.4f}s")
        
        #--------- AutoFocus ----------
        start_pos = cfg['autofocus']['start_pos'] if cfg['autofocus']['start_pos'] is not None and cfg['autofocus']['start_pos'] >= 0 else focuser.position    
                
        af = AutoFocus(camera=camera, 
                    focuser=focuser, 
                    exposure=optimal_exposure,
                    n_frames=cfg['autofocus']['n_frames'],
                    min_step_size=cfg['autofocus']['min_step_size'],
                    start_pos=start_pos,
                    initial_step_size=cfg['autofocus']['initial_step_size'],
                    metric=cfg['meta']['metric'])

        af.run()
        logger.info(f"Final focuser position: {focuser.position}")
        
        #---------- Second AutoExposure ----------
        optimal_exposure = ae.run()
        logger.info(f"Second autoexposure completed. Exposure set to: {ae.current_exposure:.4f}s")
        
        #--------- Capture ----------
        for attempt in range(3):
            try:
                images = camera.capture_sequence(exposure_s=optimal_exposure, n_frames=cfg['imagestacking']['frames'])
                break
            except asi.ZWO_IOError as e:
                logger.warning(f"Camera capture attempt {attempt+1}/3 failed: {str(e)}. Retrying...")
                if attempt == 2:
                    logger.error(f"Image capture failed after 3 attempts: {str(e)}.")
                    raise
        
        #--------- Image Stacking ----------
        stacker = ImageStacking(images=images,
                                region_size=cfg['imagestacking']['region_size'], 
                                avg_frames=cfg['imagestacking']['avg_frames'], 
                                feathering=cfg['imagestacking']['feathering'],
                                metric=cfg['meta']['metric'])
        
        logger.info("Starting image stacking process")
        result = stacker.process()
        logger.info("Image stacking completed")
        
        #--------- Save result with metadata ----------
        hdu = fits.PrimaryHDU(result)
        hdu.header['EXPTIME']  = (optimal_exposure, 'Exposure time in seconds')
        hdu.header['GAIN']     = (camera.gain, 'Camera gain')
        hdu.header['INSTRUME'] = (camera.name, 'Camera model')
        hdu.header['DATE-OBS'] = (datetime.now(timezone.utc).isoformat(), 'Observation date UTC')
        ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        hdu.header['NFRAMES']  = (cfg['imagestacking']['frames'], 'Number of captured frames')
        hdu.header['REGSIZE']  = (cfg['imagestacking']['region_size'], 'Lucky imaging region size px')
        hdu.header['AVGFRAME'] = (cfg['imagestacking']['avg_frames'], 'Frames averaged per region')
        hdu.header['FOCUSPOS'] = (focuser.position, 'Final focuser position steps')
        hdu.header['SITLAT']   = (cfg['stationInformation']['location']['latitude'], 'Observatory latitude')
        hdu.header['SITLONG']  = (cfg['stationInformation']['location']['longitude'], 'Observatory longitude')

        output_path = os.path.join(Output_dir, f'captured_{ts}.fits')
        hdu.writeto(output_path, overwrite=True)
        logger.info(f"Result saved to {output_path}")
        
        #--------- Post-Processing ----------
        if cfg['postprocessing']['enable']:
            logger.info("Starting post-processing")
            post_processor = PostProcessing(cfg=cfg['postprocessing'])
            pp_result = post_processor.process(result)
            logger.info("Post-processing completed")
            
            hdu_processed = fits.PrimaryHDU(pp_result)
            hdu_processed.header = hdu.header.copy()
            processed_output_path = os.path.join(Output_dir, f'postprocessing_{ts}.fits')
            hdu_processed.writeto(processed_output_path, overwrite=True)
            logger.info(f"Processed result saved to {processed_output_path}")
    
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user")
        try:
            focuser.halt()
        except (NameError, Exception) as e:
            pass
    except Exception as e:
        logger.exception(f"Pipeline failed: {str(e)}")
        
    finally:
        try:
            ascom.disconnectAll()
        except NameError:
            pass  # ascom was never created
        except Exception as e:
            logger.error(f"Error during hardware disconnect: {str(e)}")
            
        if cfg['meta']['profiler'] is True:
            profiler.disable()
            profiler.dump_stats('pipeline_profile.prof')  # ← erst speichern
            stats = pstats.Stats('pipeline_profile.prof')
            stats.sort_stats('cumulative')
            stats.print_stats('autofocus|autoexposure|imageStacking|postprocessing')
            
        logger.info("Application finished")

    