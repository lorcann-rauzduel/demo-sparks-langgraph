"""Home automation tools exposed to the model.

Single source of truth for tool schemas: prepare_dataset.py writes them into every
dataset row, so the training notebook never redefines them.
"""

from transformers.utils import get_json_schema

ROOMS = ["living_room", "kitchen", "bedroom", "bathroom", "office"]


def set_light(room: str, power: str) -> str:
    """
    Turn the light of a room on or off.

    Args:
        room: the room (choices: ["living_room", "kitchen", "bedroom", "bathroom", "office"])
        power: the new state (choices: ["on", "off"])
    """
    return "ok"


def set_thermostat(room: str, temperature: float) -> str:
    """
    Set the target temperature of a room, in degrees Celsius.

    Args:
        room: the room (choices: ["living_room", "kitchen", "bedroom", "bathroom", "office"])
        temperature: target temperature in degrees Celsius
    """
    return "ok"


def set_shutters(room: str, position: str) -> str:
    """
    Open or close the shutters of a room.

    Args:
        room: the room (choices: ["living_room", "kitchen", "bedroom", "bathroom", "office"])
        position: the new position (choices: ["open", "closed"])
    """
    return "ok"


def read_sensor(room: str, sensor: str) -> str:
    """
    Read a sensor value in a room.

    Args:
        room: the room (choices: ["living_room", "kitchen", "bedroom", "bathroom", "office"])
        sensor: the sensor to read (choices: ["temperature", "humidity"])
    """
    return "21.5"


TOOLS = [get_json_schema(f) for f in (set_light, set_thermostat, set_shutters, read_sensor)]
