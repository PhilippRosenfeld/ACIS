import requests

class AlpacaBase:
    """Base class for Alpaca-compatible devices, providing common functionality for communication and error handling."""

    def __init__(self, host: str, device_type: str, device_number: int = 0):
        """Initializes the AlpacaBase with the specified host, device type, and device number."""
        self.base_url = f"http://{host}/api/v1/{device_type}/{device_number}"
        self._client_id = 1
        self._transaction_id = 0

    def _get(self, endpoint: str) -> any:
        """Reads a value from the device."""
        url = f"{self.base_url}/{endpoint}"
        response = requests.get(url)
        response.raise_for_status()
        return self._handle_response(response)
    
    def _put(self, endpoint: str, **params) -> any:
        """Writes a value to the device or performs an action."""
        url = f"{self.base_url}/{endpoint}"

        data = {
            "ClientID": self._client_id,
            "ClientTransactionID": self._transaction_id,
            **params
        }

        response = requests.put(url, data=data, timeout=5)
        response.raise_for_status()
        return self._handle_response(response)
    
    def _handle_response(self, response: requests.Response) -> any:
        """Checks the response for errors and returns the value if successful."""
        response.raise_for_status()
        
        body = response.json()
        
        if body["ErrorNumber"] != 0:
            raise RuntimeError(
                f"Alpaca Fehler {body['ErrorNumber']}: {body['ErrorMessage']}"
            )
        
        return body.get("Value")
    