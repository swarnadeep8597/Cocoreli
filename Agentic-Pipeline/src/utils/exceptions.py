from typing import Optional


class CRException(Exception):
    def __init__(self, message: Optional[str] = None):
        self.message = message
        super().__init__(message)
        

class InvalidResponse(CRException):
    def __init__(self, message: str):
        super().__init__(f"Invalid response: {message}")