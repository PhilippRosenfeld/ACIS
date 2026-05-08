from alpaca.focuser import Focuser
import logging
import time

logger = logging.getLogger('shared_logger')

class FocuserController:

    def __init__(self):
        self.focuser = None

    def connect(self, address: str = 'localhost:11112', device_number: int = 0):
        try:
            self.focuser = Focuser(address, device_number)
            self.focuser.Connected = True
            logger.info('Connected to focuser')
        except Exception as e:
            logger.error(f'Focuser connect failed: {str(e)}')
            raise

    def moveTo(self, position: int):
        logger.debug(f'Moving focuser to {position}')
        self.focuser.Move(position)
        while self.focuser.IsMoving:
            time.sleep(0.1)
        logger.debug(f'Focuser at {self.focuser.Position}')

    @property
    def position(self) -> int:
        return self.focuser.Position

    @property
    def max_step(self) -> int:
        return self.focuser.MaxStep