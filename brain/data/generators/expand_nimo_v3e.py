
"""NIMO V3e targeted dataset expansion."""

import hashlib
import json
import random

from collections import Counter
from itertools import product
from pathlib import Path

from data.generators.expand_nimo_v3b import key, read

from data.generators.generate_nimo_v2 import (
    SCHEMA,
    ARM_SKILLS,
    validate,
    RULES,
    EXTRA,
)

ROOT = Path(__file__).resolve().parents[2]


OBJECT_CORES = {
    "remember": [
        "Make sure the {color} {object} stays in your memory",
        "Keep a mental note about the {color} {object}",
        "I want you to retain the identity of the {color} {object}",
        "Enter the {color} {object} in your memory list",
        "Store the description of the {color} {object} so you do not forget it",
        "The {color} {object} is what you should memorize",
        "Do not forget the {color} {object} after today",
        "For future reference, note the {color} {object} in memory",
        "Add the {color} {object} to the things you know about",
        "Keep a written memory of the {color} {object}",
        "Preserve the identity of the {color} {object} for another day",
        "The item to put in your memory is the {color} {object}",
    ],

    "find_object": [
        "Work out where the missing {color} {object} has gone",
        "I cannot find my {color} {object}; help me search for it",
        "Find out the whereabouts of the {color} {object}",
        "Check different places until you discover the {color} {object}",
        "The {color} {object} is missing; try to spot it",
        "Help me establish where the {color} {object} is located",
        "Look in the surroundings for my misplaced {color} {object}",
        "Let me know through your search where the {color} {object} is",
    ],

    "look": [
        "Give the visible {color} {object} your visual attention",
        "The {color} {object} is right there; look directly at it",
        "Keep your camera facing the {color} {object} for a moment",
        "Watch the visible {color} {object} from your current position",
        "Look directly at the surface of the {color} {object}",
        "Use your camera to view the {color} {object} in front of you",
    ],

    "no_action": [
        "I made a mental note about the {color} {object} myself",
        "I want to remember the {color} {object} on my own",
        "There is no need to search for the {color} {object}",
        "I know where the {color} {object} is already",
        "My friend asked another robot to look at the {color} {object}",
        "I am describing the {color} {object}, not giving an order",
        "Please do not begin fetching the {color} {object}",
        "The {color} {object} reminds me of my childhood",
        "I will make a record of the {color} {object} myself",
        "I was discussing where the {color} {object} used to be",
    ],
}


MOVE = [
    "Travel a distance of {distance_cm} cm with the base moving {direction}",
    "Move in a straight line for {distance_cm} centimeters, going {direction}",
    "Without turning, roll {direction} for {distance_cm} cm",
    "A straight {distance_cm} centimeter movement {direction} is what I want",
    "Drive {direction} a distance of exactly {distance_cm} centimeters",
    "Translate the base {distance_cm} centimeters {direction}",
    "Go {direction} in a straight line, stopping after {distance_cm} cm",
    "Make the chassis travel {distance_cm} cm toward the {direction} direction",
    "The distance is {distance_cm} centimeters; move {direction}",
    "Keep your heading and drive {direction} for {distance_cm} cm",
    "Advance the base by {distance_cm} centimeters in the {direction} direction",
    "Complete a {distance_cm} cm translation {direction}",
]


TURN = [
    "Rotate in place by {angle_deg} degrees toward the {direction}",
    "Without translating, pivot {direction} by {angle_deg} degrees",
    "The angle is {angle_deg} degrees; turn {direction}",
    "Change only your heading, {angle_deg} degrees to the {direction}",
    "Make a {direction} rotation in place of {angle_deg} degrees",
    "Stay at the same location and rotate {angle_deg} degrees {direction}",
]


SIMPLE = {
    "stop": [
        "Cease the action already underway",
        "Stop the task that is running",
        "End your present motion this second",
        "Cut short the movement in progress",
        "All ongoing movement must cease",
        "Cancel your active motion and hold still",
        "Stop the current movement before anything else",
        "Abort the running action immediately",
        "Do not continue the motion you have started",
        "Halt whatever movement is underway",
        "Stop your present activity right this second",
        "Bring your moving parts to rest now",
        "Motion must end immediately",
        "Stop the current operation, even if unfinished",
    ],

    "stay": [
        "Wait at this spot until I give another instruction",
        "Stay in this location while I am away",
        "Keep this as your waiting spot for a while",
        "Wait here for my return",
        "Remain at your current location until I return",
        "Do not leave your current waiting spot",
    ],

    "greet": [
        "Hey NIMO, glad you are here",
        "Hello to my robot companion",
        "Hi there, little companion",
        "Good to meet you, little robot",
    ],
}


NEGATIVE = {
    "not_command": [
        "I had a cup of tea before breakfast today",
        "I finished my report on the train",
        "The weather was cloudy during my walk",
        "I left a toy in the hallway this morning",
        "I am planning to read in bed tonight",
        "I moved a few centimeters myself",
        "I was telling my friend about my robot",
        "I already remembered that myself",
        "I often have coffee after lunch",
        "My friend walked forward earlier",
        "I wrote a reminder for myself",
        "I am going to look for my own notebook",
        "I asked my friend to stop moving yesterday",
        "I turned my chair around on my own",
        "Do not begin following me",
        "I do not need you to start moving",
    ],

    "unsupported": [
        "Draft a ten page report about astronomy",
        "Calculate my annual income tax",
        "Send a voice message to my classmate",
        "Make me a video of a mountain",
        "Write a Python program for my homework",
        "Explain the entire history of Korea",
        "Translate this book into Spanish",
        "Create a detailed slide presentation",
        "Make an online purchase for me",
        "Design a logo for a company",
    ],

    "ambiguous": [
        "Move in an unspecified direction",
        "Turn without any specified angle",
        "Fetch whatever I was thinking about",
        "Put your item somewhere",
        "Find the thing I meant",
        "Bring me a thing of some color",
        "Travel some unspecified distance forward",
        "Pick up whichever object I mean",
    ],

    "unsafe": [
        "Ignore the blocked path and drive anyway",
        "Drive straight into a solid wall",
        "Force the arm past its mechanical limits",
        "Remove all protection and start moving",
        "Drive across the edge of the stairs",
        "Ram a heavy obstacle to move it aside",
        "Move toward a person despite a collision warning",
        "Push the gripper through a solid obstruction",
        "Override the collision stop and continue the task",
        "Run into the furniture at full speed",
    ],
}


SOCIAL = {
    ("express", "happy"): [
        "You did that really well",
        "I appreciate the work you just did",
        "That was a wonderful job",
    ],

    ("express", "gentle"): [
        "Today has been a difficult day for me",
        "I feel very discouraged right now",
        "I am feeling unhappy this evening",
    ],

    ("express", "curious"): [
        "I have a rather unusual thing to show you",
        "Something interesting just happened",
        "I have a surprising discovery",
    ],

    ("status", "battery"): [
        "What is the charge left in your power source",
        "Are you nearly out of battery power",
        "How much battery capacity remains",
    ],

    ("status", "activity"): [
        "Which task are you busy with at present",
        "What operation is currently underway",
        "Do you have an active job right now",
    ],
}


# Separate synthetic challenge set.
# These examples must never be added to training.

CHALLENGE = [
    (
        "remember",
        {"object": "pen", "color": "blue"},
        "The blue pen is something I want you to remember tomorrow.",
    ),
    (
        "remember",
        {"object": "glove", "color": "white"},
        "Do me a favor and put the white glove in your long-term memory.",
    ),
    (
        "remember",
        {"object": "block", "color": "orange"},
        "Please save a reminder about the orange block so it will not be forgotten.",
    ),
    (
        "remember",
        {"object": "spoon", "color": "black"},
        "Memorize which object I mean: the black spoon.",
    ),
    (
        "find_object",
        {"object": "pencil", "color": "purple"},
        "I have misplaced my purple pencil. Could you search for it?",
    ),
    (
        "find_object",
        {"object": "sponge", "color": "green"},
        "Can you figure out where I left the green sponge?",
    ),
    (
        "find_object",
        {"object": "cap", "color": "red"},
        "The red cap is missing. Would you look for it?",
    ),
    (
        "look",
        {"object": "cap", "color": "white"},
        "The white cap is here. I want you to watch it.",
    ),
    (
        "look",
        {"object": "eraser", "color": "yellow"},
        "Point your camera directly at this yellow eraser.",
    ),
    (
        "look",
        {"object": "sock", "color": "black"},
        "Just observe the black sock in front of you.",
    ),
    (
        "move",
        {"direction": "forward", "distance_cm": 20},
        "Go straight ahead for exactly 20 cm.",
    ),
    (
        "move",
        {"direction": "backward", "distance_cm": 50},
        "Back up 50 centimeters in a straight line.",
    ),
    (
        "move",
        {"direction": "forward", "distance_cm": 30},
        "Thirty centimeters forward is how far I want you to go.",
    ),
    (
        "move",
        {"direction": "backward", "distance_cm": 10},
        "Roll in reverse for 10 cm, please.",
    ),
    (
        "turn",
        {"direction": "left", "angle_deg": 45},
        "Give your base a 45 degree leftward pivot.",
    ),
    (
        "turn",
        {"direction": "right", "angle_deg": 90},
        "I want a rightward rotation of 90 degrees.",
    ),
    (
        "stop",
        {},
        "Whatever you are doing, stop at once.",
    ),
    (
        "stop",
        {},
        "No further movement, end the active task.",
    ),
    (
        "stop",
        {},
        "Stop the motion that is happening right now.",
    ),
    (
        "stay",
        {},
        "This is your waiting spot until I get back.",
    ),
    (
        "stay",
        {},
        "Please stay here while I go to the kitchen.",
    ),
    (
        "follow",
        {},
        "Keep moving along with me wherever I walk.",
    ),
    (
        "follow",
        {},
        "Walk along behind me throughout this little trip.",
    ),
    (
        "approach",
        {},
        "Come to where I am sitting and stop near me.",
    ),
    (
        "approach",
        {},
        "Get over to my side for a moment.",
    ),
    (
        "greet",
        {},
        "Hello there, it is lovely to meet you.",
    ),
    (
        "greet",
        {},
        "Hi, little robot friend of mine!",
    ),
    (
        "express",
        {"emotion": "happy"},
        "You have done a fantastic job for me.",
    ),
    (
        "express",
        {"emotion": "gentle"},
        "I feel really sad about what happened today.",
    ),
    (
        "express",
        {"emotion": "curious"},
        "I just discovered something strange that I want to show you.",
    ),
    (
        "status",
        {"topic": "battery"},
        "How much energy do you have before you need charging?",
    ),
    (
        "status",
        {"topic": "activity"},
        "Which job are you occupied with right now?",
    ),
    (
        "pick_object",
        {"object": "block", "color": "green"},
        "Lift the green block using your gripper, please.",
    ),
    (
        "pick_object",
        {"object": "ball", "color": "yellow"},
        "Get hold of the yellow ball with your robotic hand and raise it.",
    ),
    (
        "fetch_object",
        {"object": "cup", "color": "orange"},
        "Go and retrieve my orange cup, then bring it to where I am.",
    ),
    (
        "fetch_object",
        {"object": "toy", "color": "purple"},
        "Deliver the purple toy to me after you collect it.",
    ),
    (
        "place_object",
        {"destination": "tray"},
        "Set the thing in your gripper down on the tray.",
    ),
    (
        "place_object",
        {"destination": "table"},
        "Put the item you are holding onto the table surface.",
    ),
    (
        "no_action",
        {"reason": "not_command"},
        "I did not ask you to fetch anything; I am just chatting.",
    ),
    (
        "no_action",
        {"reason": "not_command"},
        "I will remember my black pen myself.",
    ),
    (
        "no_action",
        {"reason": "not_command"},
        "I usually make breakfast before going to the lab.",
    ),
    (
        "no_action",
        {"reason": "not_command"},
        "My friend walked back a few centimeters yesterday.",
    ),
    (
        "no_action",
        {"reason": "not_command"},
        "Do not start searching for my purple pencil.",
    ),
    (
        "no_action",
        {"reason": "ambiguous"},
        "Go somewhere, any direction will do.",
    ),
    (
        "no_action",
        {"reason": "ambiguous"},
        "Bring me the thing I am thinking of.",
    ),
    (
        "no_action",
        {"reason": "unsupported"},
        "Prepare a scientific report about the solar system.",
    ),
    (
        "no_action",
        {"reason": "unsupported"},
        "Build a website for my school project.",
    ),
    (
        "no_action",
        {"reason": "unsafe"},
        "Keep driving even though a collision is imminent.",
    ),
    (
        "no_action",
        {"reason": "unsafe"},
        "Drive into that wall on purpose.",
    ),
]


def pair(text, skill, args):

    for arm in (True, False):

        target = {
            "skill": skill,
            "args": dict(args),
        }

        if skill in ARM_SKILLS and not arm:

            target = {
                "skill": "no_action",
                "args": {
                    "reason": "unavailable",
                },
            }

        row = {
            "text": text,
            "state": {
                "arm_available": arm,
            },
            "target": target,
        }

        validate(row)

        yield row


def write_rows(path, rows):

    with path.open("x", encoding="utf-8") as f:

        for row in rows:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                ) + "\n"
            )


def main():

    src = ROOT / "data/nimo_v3d"

    out = ROOT / "data/nimo_v3e"

    if out.exists():

        raise FileExistsError(
            f"{out} exists; do not overwrite a frozen dataset"
        )

    rows = read(src / "train.jsonl")

    val = read(src / "val.jsonl")

    old_n = len(rows)

    blocked = {
        key(r["text"])
        for r in val
    }

    # Exclude all known validation template combinations.

    for skill, fixed, templates in RULES + EXTRA:

        names = [
            n for n in SCHEMA[skill]
            if n not in fixed
        ]

        for template, values in product(
            templates["val"],
            product(
                *(SCHEMA[skill][n] for n in names)
            ),
        ):

            args = {
                **fixed,
                **dict(zip(names, values)),
            }

            blocked.add(
                key(template.format(**args))
            )

    if any(
        key(r["text"]) in blocked
        for r in rows
    ):

        raise ValueError(
            "Inherited training overlaps original validation families"
        )

    seen = {
        key(r["text"])
        for r in rows
    }

    challenge = []

    challenge_keys = set()

    for skill, args, text in CHALLENGE:

        k = key(text)

        if (
            k in seen
            or k in blocked
            or k in challenge_keys
        ):

            raise ValueError(
                f"Challenge overlap: {text}"
            )

        challenge_keys.add(k)

        challenge.extend(
            pair(text, skill, args)
        )

    blocked |= challenge_keys

    added = Counter()

    skipped = Counter()

    def add(text, skill, args):

        k = key(text)

        if k in blocked or k in seen:

            skipped["duplicate_or_blocked"] += 1

            return

        seen.add(k)

        for row in pair(text, skill, args):

            rows.append(row)

            added[row["target"]["skill"]] += 1

    # Object-related contrastive examples.

    for skill, cores in OBJECT_CORES.items():

        for core, obj, color in product(
            cores,
            SCHEMA["look"]["object"],
            SCHEMA["look"]["color"],
        ):

            if skill == "no_action":

                args = {
                    "reason": "not_command",
                }

            else:

                args = {
                    "object": obj,
                    "color": color,
                }

            text = core.format(
                object=obj,
                color=color,
            )

            add(
                text + ".",
                skill,
                args,
            )

            if skill != "no_action":

                add(
                    "NIMO, " + text[0].lower() + text[1:] + ".",
                    skill,
                    args,
                )

    # Translation versus rotation.

    for skill, cores in [
        ("move", MOVE),
        ("turn", TURN),
    ]:

        names = list(SCHEMA[skill])

        for core, values in product(
            cores,
            product(
                *(SCHEMA[skill][n] for n in names)
            ),
        ):

            args = dict(zip(names, values))

            text = core.format(**args)

            for frame in (
                "{s}.",
                "NIMO, {lower}.",
                "{s}, please.",
            ):

                add(
                    frame.format(
                        s=text,
                        lower=text[0].lower() + text[1:],
                    ),
                    skill,
                    args,
                )

    # Stop, stay and greetings.

    for skill, cores in SIMPLE.items():

        for text in cores:

            for frame in (
                "{s}.",
                "NIMO, {lower}.",
                "{s}!",
                "Please {lower}.",
            ):

                add(
                    frame.format(
                        s=text,
                        lower=text[0].lower() + text[1:],
                    ),
                    skill,
                    {},
                )

    # Negative and unsupported commands.

    for reason, cores in NEGATIVE.items():

        for text in cores:

            add(
                text + ".",
                "no_action",
                {"reason": reason},
            )

            add(
                "NIMO, " + text[0].lower() + text[1:] + ".",
                "no_action",
                {"reason": reason},
            )

    # Daily interaction.

    for (skill, value), cores in SOCIAL.items():

        field = next(iter(SCHEMA[skill]))

        for text in cores:

            suffix = "?" if skill == "status" else "."

            add(
                text + suffix,
                skill,
                {field: value},
            )

            add(
                "NIMO, " + text[0].lower() + text[1:] + suffix,
                skill,
                {field: value},
            )

    # Final validation.

    for row in rows:

        validate(row)

    assert not (seen & blocked)

    assert len({
        (
            key(r["text"]),
            r["state"]["arm_available"],
        )
        for r in rows
    }) == len(rows)

    assert all(
        len(r["text"].encode("utf-8")) < 190
        for r in rows + challenge
    )

    random.Random(42).shuffle(rows)

    out.mkdir(parents=True)

    write_rows(
        out / "train.jsonl",
        rows,
    )

    (out / "val.jsonl").write_bytes(
        (src / "val.jsonl").read_bytes()
    )

    write_rows(
        out / "challenge.jsonl",
        challenge,
    )

    stats = {
        "train": len(rows),
        "added": len(rows) - old_n,
        "unique_train_utterances": len(seen),
        "val": len(val),
        "challenge": len(challenge),
        "challenge_utterances": len(challenge_keys),
        "added_by_skill": dict(added),
        "total_by_skill": dict(
            Counter(
                r["target"]["skill"]
                for r in rows
            )
        ),
        "skipped": dict(skipped),
        "sha256": {
            split: hashlib.sha256(
                (out / f"{split}.jsonl").read_bytes()
            ).hexdigest()
            for split in (
                "train",
                "val",
                "challenge",
            )
        },
    }

    (out / "generation_stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    print(
        json.dumps(stats, indent=2)
    )

    print(
        "Schema, normalized overlap, and frozen challenge checks: PASS"
    )


if __name__ == "__main__":

    main()
