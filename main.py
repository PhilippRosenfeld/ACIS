from control.autofocus_combined import create_autofocus, stacking_metric
from control.autoexposure import AutoExposure
from control.objectSearch import ObjectSearch
from hardware.camera import CameraController
from hardware.focuser import FocuserController
from hardware.telescope import TelescopeController
from hardware.ascomConnection import ascomConnection
from processing.imageStacking import ImageStacking
from processing.postprocessing import PostProcessing
from utils.configManager import load_config
from astropy.io import fits
from datetime import datetime, timezone
from utils.logger import setup_logger
from processing.debayer import debayer_sequence
from processing.colorCorrection import channel_weights, apply_color_correction
from utils.atmosphere import airmass
import cProfile
import pstats
import os
import zwoasi as asi 
import numpy as np
import time

def make_hdu(img: np.ndarray, is_color: bool) -> fits.PrimaryHDU:
    """
    Build a FITS HDU from a pipeline result.

    Color images (H, W, 3) are stored as (3, H, W) per FITS convention
    so viewers like DS9 interpret the channel axis correctly.
    """
    data = np.moveaxis(img, -1, 0) if is_color else img
    return fits.PrimaryHDU(data)

def set_gain_and_flush(camera, new_gain, flush_frames=2, flush_exposure=0.01, settle_s=0.1):
    """
    Set camera gain and discard a few frames afterward to avoid
    transitional/stale frames that were captured while the sensor
    was still settling to the new gain value.
    """
    camera.gain = new_gain
    logger.info(f"gain changed to : {new_gain}")
    time.sleep(settle_s)
    for _ in range(flush_frames):
        camera.capture(flush_exposure)  # discard result

if __name__ == '__main__':
    #---------- Setup ----------
    cfg = load_config()
    profiler = cProfile.Profile()
    
    logger = setup_logger(debug=cfg['meta']['debug'], 
                      log_dir=cfg['capture']['output'],
                      tag=f"roi{cfg['capture']['roi_w']}_g{cfg['autoexposure']['search_gain']}")
    logger.info("Application started")
    
    try:
        if cfg['meta']['profiler'] is True:
            profiler.enable()
        
        #Create output directory if it doesn't exist
        output_dir = cfg['capture']['output']
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            logger.info(f"Output directory did not exist. Created directory at {output_dir}")
        
        #Connect to hardware
        try:
            ascom = ascomConnection()
            ascom.connectTelescope()
            ascom.connectFocuser()
        except Exception as e:
            logger.error(f"Hardware connection failed: {str(e)}")
            raise
        
        #Generate Wrappers
        camera = CameraController()
        camera.connect(camera_name=cfg['hardware']['camera'].get('camera_name'))
        focuser = FocuserController(ascom.focuser)
        telescope = TelescopeController(ascom.telescope)
        
        #---------- Set ROI ----------
        roi_x = cfg['capture']['roi_x']
        roi_y = cfg['capture']['roi_y']
        roi_w = cfg['capture']['roi_w']
        roi_h = cfg['capture']['roi_h']

        if roi_x is not None and roi_y is not None and roi_x >= 0 and roi_y >= 0:
            camera.set_roi(roi_x, roi_y, roi_w, roi_h, binning=1)
            logger.info(f"ROI set to {roi_w}x{roi_h} at ({roi_x},{roi_y})")
        else:
            x, y = camera.auto_roi(roi_w, roi_h, exposure_s=0.1)
            logger.info(f"Auto ROI set to {roi_w}x{roi_h} at ({x},{y})")
        
        #---------- First AutoExposure ----------
        t_ae_start = time.perf_counter()
        set_gain_and_flush(camera, cfg['autoexposure']['search_gain'])
        ae = AutoExposure(camera=camera, 
                        exposure_min=cfg['autoexposure']['exposure_min'],
                        exposure_max=cfg['autoexposure']['exposure_max'],
                        target_percentile=cfg['autoexposure']['target_percentile'],
                        target_fraction=cfg['autoexposure']['target_fraction'])
        
        optimal_exposure = ae.run(max_iterations=cfg['autoexposure']['max_iterations'])
        logger.info(f"[TIMING] AE (first): {time.perf_counter()-t_ae_start:.2f}s")
      
        #--------- Object Search (optional) ----------
        if not ae.target_reached:
            logger.warning(f"AutoExposure could not reach the target brightness "
                           f"({ae.last_brightness:.0f} ADU at {optimal_exposure:.4f}s) "
                           f"– target may be too dark or not in frame.")

            if not cfg['autoexposure']['object_search']:
                raise RuntimeError("Target not in frame and object search is disabled")

            obj_search = ObjectSearch(telescope=telescope,
                                      camera=camera,
                                      step_size_arcsec=140,
                                      max_steps=100,
                                      exposure_s=min(optimal_exposure, 0.3),
                                      detection_threshold=cfg['autoexposure'].get('detection_threshold', 30000))
            if not obj_search.run():
                raise RuntimeError("Spiral search failed: target not found")

            logger.info("Target found via spiral search. Re-running auto-exposure.")
            optimal_exposure = ae.run(max_iterations=cfg['autoexposure']['max_iterations'])
            logger.info(f"AutoExposure after spiral search completed. Exposure set to: {optimal_exposure:.4f}s")
            if not ae.target_reached:
                raise RuntimeError(f"Target found but not bright enough "
                                   f"({ae.last_brightness:.0f} ADU at {optimal_exposure:.4f}s)")

        logger.info(f"First autoexposure completed. Exposure set to: {ae.current_exposure:.4f}s")
        
        #--------- AutoFocus ----------
        t_af_start = time.perf_counter()

        start_pos = cfg['autofocus']['start_pos'] if cfg['autofocus']['start_pos'] is not None and cfg['autofocus']['start_pos'] >= 0 else focuser.position    
        metric_cfg = cfg['meta']['metric']
        # 'combined' is an autofocus strategy only; stacking uses its plain Brenner metric
        stack_metric = stacking_metric(metric_cfg)
        logger.info(f"Using sharpness metric: {metric_cfg}")
        
        af_kwargs = dict(camera=camera,
                         focuser=focuser,
                         exposure=optimal_exposure,
                         n_frames=cfg['autofocus']['n_frames'],
                         min_step_size=cfg['autofocus']['min_step_size'],
                         start_pos=start_pos,
                         initial_step_size=cfg['autofocus']['initial_step_size'],
                         debug_save=cfg['autofocus']['debug_save'])

        af = create_autofocus(metric_cfg, **af_kwargs)

        af.run()
        logger.info(f"Final focuser position: {focuser.position}")
        logger.info(f"[TIMING] AutoFocus: {time.perf_counter()-t_af_start:.2f}s")
        
        #---------- Second AutoExposure ----------
        set_gain_and_flush(camera, cfg['autoexposure']['capture_gain'])

        optimal_exposure = ae.run(max_iterations=cfg['autoexposure']['max_iterations'])
        if not ae.target_reached:
            raise RuntimeError("Target lost after autofocus: AE cannot reach the target brightness")
        logger.info(f"Second autoexposure completed. Exposure set to: {ae.current_exposure:.4f}s")
        
        #--------- Capture ----------
        t_cap_start = time.perf_counter()

        if cfg['imagestacking']['enabled']:
            frame_count = cfg['imagestacking']['frames']
        else:
            frame_count = 1
            
        for attempt in range(3): # retry logic for camera capture to handle issues such as timeout 
            try:
                images = camera.capture_sequence(exposure_s=optimal_exposure, n_frames=frame_count)
                break
            except asi.ZWO_IOError as e:
                logger.warning(f"Camera capture attempt {attempt+1}/3 failed: {str(e)}. Retrying...")
                if attempt == 2:
                    logger.error(f"Image capture failed after 3 attempts: {str(e)}.")
                    raise
                
        logger.info(f"[TIMING] Capture: {time.perf_counter()-t_cap_start:.2f}s")
        
        if camera.is_color:
            images = debayer_sequence(images, camera.bayer_pattern)
            

        #--------- Image Stacking ----------
        t_stack_start = time.perf_counter()

        if cfg['imagestacking']['enabled']:
            stacker = ImageStacking(images=images,
                                    region_size=cfg['imagestacking']['region_size'], 
                                    avg_frames=cfg['imagestacking']['avg_frames'], 
                                    feathering=cfg['imagestacking']['feathering'],
                                    metric=stack_metric)
            
            logger.info("Starting image stacking process")
            result = stacker.process()
            logger.info("Image stacking completed")
            logger.info(f"[TIMING] Stacking: {time.perf_counter()-t_stack_start:.2f}s")
        else:
            result = images[0]
            
        #--------- Color correction ----------
        if camera.is_color and cfg['color_correction']['enabled']:
            obj_altitude = ascom.telescope.Altitude #maybe .Altitude
            altitude = cfg['stationInformation']['location']['altitude'] / 1000  #m to km
            X = airmass(obj_altitude)
            weights = channel_weights(X,
                                    station_height_km=altitude,
                                    A0=0.14, #TODO: check if A0 & alpha is correct
                                    alpha=1.3)
            result_postcc = apply_color_correction(result, weights)
            result_postcc = np.clip(result_postcc, 0, 65535).astype(np.uint16)

            logger.info(f"Color correction: alt={obj_altitude:.1f}°, X={X:.2f}, "
                        f"w_R={weights[0]:.3f}, w_B={weights[2]:.3f}")
            
        #--------- Save result with metadata ----------
        hdu = make_hdu(result, is_color=camera.is_color) 
        
        if camera.is_color:
            hdu.header['AIRMASS'] = (round(X, 3), 'Airmass at capture')
            hdu.header['WB_R']    = (round(weights[0], 4), 'Model white balance weight R')
            hdu.header['WB_B']    = (round(weights[2], 4), 'Model white balance weight B')
        
        hdu.header['METRIC']   = (cfg['meta']['metric'], 'Sharpness metric used for autofocus and stacking')
        hdu.header['EXPTIME']  = (optimal_exposure, 'Exposure time in seconds')
        hdu.header['GAIN']     = (camera.gain, 'Camera gain')
        hdu.header['INSTRUME'] = (camera.name, 'Camera model')
        hdu.header['DATE-OBS'] = (datetime.now(timezone.utc).isoformat(), 'Observation date UTC')
        ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        hdu.header['NFRAMES']  = (frame_count, 'Number of captured frames')
        hdu.header['FOCUSPOS'] = (focuser.position, 'Final focuser position steps')
        hdu.header['SITLAT']   = (cfg['stationInformation']['location']['latitude'], 'Observatory latitude')
        hdu.header['SITLONG']  = (cfg['stationInformation']['location']['longitude'], 'Observatory longitude')
        
        if cfg['imagestacking']['enabled']:
            hdu.header['STACKED']  = (True, 'Whether image stacking was applied')
            hdu.header['REGSIZE']  = (cfg['imagestacking']['region_size'], 'Lucky imaging region size px')
            hdu.header['AVGFRAME'] = (cfg['imagestacking']['avg_frames'], 'Frames averaged per region')

        output_path = os.path.join(output_dir, f'captured_{ts}.fits')
        hdu.writeto(output_path, overwrite=True)
        logger.info(f"Result saved to {output_path}")
        
        if camera.is_color and cfg['color_correction']['enabled']:
            hdu_postcc = make_hdu(result_postcc, is_color=camera.is_color)
            hdu_postcc.header = hdu.header.copy()
            hdu_postcc.header['CORRECTD'] = (True, 'Color correction applied')
            output_path_postcc = os.path.join(output_dir, f'captured_postcc{ts}.fits')
            hdu_postcc.writeto(output_path_postcc, overwrite=True)
            logger.info(f"Post color correction result saved to {output_path_postcc}")
        
        #--------- Post-Processing ----------
        if cfg['postprocessing']['enabled']:
            logger.info("Starting post-processing")
            post_processor = PostProcessing(cfg=cfg['postprocessing'])
            pp_result = post_processor.process(result)
            logger.info("Post-processing completed")
            
            hdu_processed = make_hdu(pp_result, is_color=camera.is_color)
            hdu_processed.header = hdu.header.copy()
            hdu_processed.header['POSTPROC'] = (True, 'Whether post-processing was applied')
            if cfg['postprocessing']['denoising']['enabled'] is True:
                hdu_processed.header['PP_DENOISE'] = (cfg['postprocessing']['denoising']['method'], 'Denoising method used')
            if cfg['postprocessing']['unsharp_masking']['enabled'] is True:
                hdu_processed.header['PP_USM'] = (True, 'Whether unsharp masking was applied')
            if cfg['postprocessing']['laplacian_pyramid']['enabled'] is True:
                hdu_processed.header['PP_LPS'] = (True, 'Whether laplacian pyramid sharpening was applied')
            if cfg['postprocessing']['histogram_stretching']['enabled'] is True:
                hdu_processed.header['PP_HIST'] = (True, 'Whether histogram stretching was applied')
            
            processed_output_path = os.path.join(output_dir, f'postprocessing_{ts}.fits')
            hdu_processed.writeto(processed_output_path, overwrite=True)
            logger.info(f"Processed result saved to {processed_output_path}")
    
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user")
        try:
            focuser.halt()
        except Exception as e:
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
            profiler.dump_stats('pipeline_profile.prof')
            stats = pstats.Stats('pipeline_profile.prof')
            stats.sort_stats('cumulative')
            stats.print_stats('autofocus|autoexposure|imageStacking|postprocessing')
            
        logger.info("Application finished")

    