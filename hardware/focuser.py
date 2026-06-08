import logging
import time
import numpy as np

logger = logging.getLogger('shared_logger')

class FocuserController:
    """
    A wrapper around the ASCOM Focuser interface to provide higher-level control methods.
    """

    def __init__(self, focuser):
        """
        Args:
            focuser: Already connected alpyca Focuser instance
                     from ascomConnection.focuser
        """
        self._foc = focuser

    def move_to(self, position: int):
        unclipped_position = position
        position = int(np.clip(position, 0, self.max_step))
        if position != unclipped_position:
            logger.warning(f"Requested focuser position {unclipped_position} out of range, (0 - {self.max_step}) clipped to {position}")

        logger.debug(f'Moving focuser to {position}')
        self._foc.Move(position)
        while self._foc.IsMoving:
            time.sleep(0.1)
        logger.debug(f'Focuser at {self._foc.Position}')
    
    def halt(self):
        self._foc.Halt()
        logger.warning('Focuser halted')

    @property
    def position(self) -> int:
        return self._foc.Position

    @property
    def max_step(self) -> int:
        return self._foc.MaxStep

    @property
    def is_moving(self) -> bool:
        return self._foc.IsMoving