OBJECTS = ("ball", "cup", "block", "toy")
COLORS = ("red", "blue", "green", "yellow")

# Each skill maps argument names to allowed values.
SKILLS = {
    "greet": {},
    "express": {"emotion": ("happy", "gentle", "curious")},
    "follow": {},
    "approach": {},
    "stop": {},
    "stay": {},
    "move": {
        "direction": ("forward", "backward"),
        "distance_cm": (10, 20, 30, 50, 100),
    },
    "turn": {
        "direction": ("left", "right"),
        "angle_deg": (15, 30, 45, 90, 180),
    },
    "look": {"object": OBJECTS, "color": COLORS},
    "find_object": {"object": OBJECTS, "color": COLORS},
    "pick_object": {"object": OBJECTS, "color": COLORS},
    "place_object": {"destination": ("tray", "box", "table")},
    "fetch_object": {"object": OBJECTS, "color": COLORS},
    "remember": {"object": OBJECTS, "color": COLORS},
    "status": {"topic": ("battery", "activity")},
    "no_action": {
        "reason": (
            "not_command", "ambiguous", "unsupported", "unsafe", "unavailable"
        )
    },
}

ARM_SKILLS = {"pick_object", "place_object", "fetch_object"}


def validate_sample(sample):
    if not isinstance(sample["text"], str) or not sample["text"].strip():
        raise ValueError("Empty input")

    arm = sample["state"]["arm_available"]
    if type(arm) is not bool:
        raise ValueError("Invalid arm state")

    target = sample["target"]
    skill = target["skill"]
    args = target["args"]
    if skill not in SKILLS:
        raise ValueError(f"Unknown skill: {skill}")

    schema = SKILLS[skill]
    if set(args) != set(schema):
        raise ValueError(f"Invalid argument names: {skill}")

    for name, allowed in schema.items():
        value = args[name]
        if type(value) is not type(allowed[0]) or value not in allowed:
            raise ValueError(f"Invalid value: {name}={value}")

    if skill in ARM_SKILLS and not arm:
        raise ValueError("Arm skill selected while arm is unavailable")
