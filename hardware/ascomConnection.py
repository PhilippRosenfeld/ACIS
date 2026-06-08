from alpaca.telescope import Telescope
from alpaca.focuser import Focuser
from alpaca.camera import Camera
from alpaca.observingconditions import ObservingConditions
import logging

from utils.configManager import load_config

logger = logging.getLogger('shared_logger')

class ascomConnection:

    def __init__(self):
        self.cfg = load_config()

        self.telescope = None
        self.camera = None
        self.focuser = None
        self.obsConditions = None

        self.latitude = self.cfg['stationInformation']['location']['latitude']
        self.longitude = self.cfg['stationInformation']['location']['longitude']
        self.elevation = self.cfg['stationInformation']['location']['altitude']

    def connectTelescope(self):
        try:
            self.telescope = Telescope(self.cfg['hardware']['telescope']['address'], self.cfg['hardware']['telescope']['device_number'])
            self.telescope.Connected = True
            logger.info('Connected to telescope')
        except Exception as e:
            logger.error(f'Telescope connect failed: {str(e)}')
            raise

    def connectCamera(self):
        """ DEPRECATED. Camera uses ZWO ASI SDK directly via CameraController.
        """
        try:
            self.camera = Camera(self.cfg['hardware']['camera']['address'], self.cfg['hardware']['camera']['device_number'])
            self.camera.Connected = True
            logger.info(f'Connected to camera: {self.camera.Name}')
        except Exception as e:
            logger.error(f'Camera connect failed: {str(e)}')
            raise

    def connectFocuser(self):
        try:
            self.focuser = Focuser(self.cfg['hardware']['focuser']['address'], self.cfg['hardware']['focuser']['device_number'])
            self.focuser.Connected = True
            logger.info('Connected to focuser')
        except Exception as e:
            logger.error(f'Focuser connect failed: {str(e)}')
            raise

    def connectObservingConditions(self):
        try:
            self.obsConditions = ObservingConditions(self.cfg['hardware']['observingconditions']['address'], self.cfg['hardware']['observingconditions']['device_number'])
            self.obsConditions.Connected = True
            logger.info('Connected to observing conditions')
        except Exception as e:
            logger.error(f'ObservingConditions connect failed: {str(e)}')
            raise

    def disconnectAll(self):
        for name, device in [
            ('telescope', self.telescope),
            ('camera', self.camera),
            ('focuser', self.focuser),
            ('obsConditions', self.obsConditions),
        ]:
            if device is not None:
                try:
                    device.Connected = False
                    logger.info(f'Disconnected {name}')
                except Exception as e:
                    logger.error(f'Disconnect {name} failed: {str(e)}')