"""Strict JSON response contracts shared by the agent prompts and client."""

TEXT = {"type": "string"}
TEXT_LIST = {"type": "array", "items": TEXT}


def object_schema(**properties):
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


PROFILER = object_schema(
    target={"type": ["string", "null"]},
    transforms={"type": "array", "items": object_schema(
        transform=TEXT, arguments=TEXT_LIST, reason=TEXT,
    )},
    suspected_leakage={"type": "array", "items": object_schema(column=TEXT, reason=TEXT)},
)
