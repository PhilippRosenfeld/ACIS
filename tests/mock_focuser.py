
class MockFocuser:
    """Mock focus motor for testing purposes"""

    def __init__(self, max_step=10000):
        self.position = 0
        self.max_step = max_step

    def move_to(self, new_position):
        self.position = max(0, min(new_position, self.max_step))

    def get_position(self):
        return self.position