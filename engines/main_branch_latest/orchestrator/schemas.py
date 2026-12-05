"""Strict JSON response contracts shared by the agent prompts and client."""

from orchestrator.config import MODEL_FAMILIES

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
    suspected_leakage={"type": "array", "items": object_schema(
        column=TEXT, reason=TEXT, exclude={"type": "boolean"},
    )},
)

FAMILY = {"type": "string", "enum": list(MODEL_FAMILIES)}
MODELER = object_schema(
    family=FAMILY, imbalance={"type": "string", "enum": ["balanced", "none"]},
    tune={"type": "boolean", "enum": [False]}, reason=TEXT,
)

ACTIONS = ("switch_class_weights", "drop_columns", "treat_as_categorical",
           "increase_regularization", "fall_back_to", "accept")
EVALUATOR = object_schema(
    diagnosis=TEXT, action={"type": "string", "enum": list(ACTIONS)},
    columns=TEXT_LIST, family={"type": "string", "enum": [*MODEL_FAMILIES, "none"]},
    reasons=TEXT_LIST,
)

PACKAGER = object_schema(
    summary=TEXT, dropped=TEXT, validation=TEXT, weak_classes=TEXT, limitations=TEXT,
)
