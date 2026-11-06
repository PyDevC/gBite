from typing import Any

class IRFunction:
    """Function definition for the IR module"""
    def __init__(self, name: str, params: tuple[Any, ...], body: list[Any]):
        self.name = name
        self.params = params
        self.body = body
