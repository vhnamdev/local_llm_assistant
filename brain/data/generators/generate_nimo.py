import json
import random
import re
from collections import Counter
from itertools import product
from pathlib import Path

from data.generators.skill_registry import ARM_SKILLS, SKILLS, validate_sample

ROOT = Path(__file__).resolve().parents[1] / "nimo_v1"
SPLITS = ("train", "val", "test")

# Each rule contains distinct wording templates for each split.
def rule(skill, train, val, test, fixed=None):
    return skill, fixed or {}, dict(zip(SPLITS, (train, val, test)))


RULES = [
    rule("greet",
         ["Hello NIMO!", "Good morning!", "Hey buddy!", "Good evening!"],
         ["Hi there, little robot!", "Nice to see you today!"],
         ["Greetings, little friend!", "Hello again, buddy!"]),
    rule("express",
         ["Good job!", "Well done!", "I'm proud of you."],
         ["You did a great job!"], ["That was excellent, NIMO!"],
         {"emotion": "happy"}),
    rule("express",
         ["I feel sad today.", "I'm feeling lonely.", "I had a bad day."],
         ["I'm a little upset right now."], ["Today has been hard for me."],
         {"emotion": "gentle"}),
    rule("express",
         ["Look at this interesting thing!", "I have something to show you."],
         ["Want to see something unusual?"], ["I've got a surprise for you."],
         {"emotion": "curious"}),
    rule("follow",
         ["Follow me.", "Walk behind me.", "Keep following me."],
         ["Come along with me."], ["Stay behind me as I walk."]),
    rule("approach",
         ["Come here.", "Move closer to me.", "Come to my side."],
         ["Could you come over here?"], ["I want you beside me."]),
    rule("stop",
         ["Stop!", "Stop moving.", "Don't follow me anymore.", "Don't move."],
         ["Halt right now."], ["Cease all movement."]),
    rule("stay",
         ["Wait here.", "Stay in this spot.", "Stay where you are."],
         ["Remain at this location."], ["Wait for me in this exact spot."]),
    rule("move",
         ["Move {direction} {distance_cm} centimeters.",
          "Drive {direction} for {distance_cm} cm.",
          "Go {direction} by {distance_cm} centimeters."],
         ["Travel {distance_cm} cm in the {direction} direction."],
         ["I need you to go {distance_cm} centimeters {direction}."]),
    rule("turn",
         ["Turn {direction} {angle_deg} degrees.",
          "Rotate {angle_deg} degrees to the {direction}.",
          "Make a {angle_deg}-degree turn to the {direction}."],
         ["Pivot toward the {direction} by {angle_deg} degrees."],
         ["Change your heading {angle_deg} degrees to the {direction}."]),
    rule("look",
         ["Look at the {color} {object}.",
          "Point your camera at the {color} {object}."],
         ["Focus your view on the {color} {object}."],
         ["Direct your gaze toward the {color} {object}."]),
    rule("find_object",
         ["Find the {color} {object}.",
          "Search for the {color} {object}.",
          "Look for my {color} {object}."],
         ["See if you can locate the {color} {object}."],
         ["Figure out where the {color} {object} is."]),
    rule("pick_object",
         ["Pick up the {color} {object}.",
          "Grab the {color} {object}.",
          "Lift the {color} {object}."],
         ["Take hold of the {color} {object}."],
         ["Use your gripper to lift the {color} {object}."]),
    rule("place_object",
         ["Put the held object on the {destination}.",
          "Place what you are holding on the {destination}."],
         ["Set the item in your gripper on the {destination}."],
         ["Release the object you are holding onto the {destination}."]),
    rule("fetch_object",
         ["Bring me the {color} {object}.",
          "Fetch the {color} {object} for me.",
          "Find the {color} {object} and bring it here."],
         ["Get the {color} {object} and return to me with it."],
         ["Could you retrieve the {color} {object} for me?"]),
    rule("remember",
         ["Remember the {color} {object}.",
          "Save the {color} {object} in your memory."],
         ["Keep the {color} {object} in mind."],
         ["Don't forget the {color} {object}."]),
    rule("status",
         ["Are you tired?", "How much battery do you have?"],
         ["Is your battery running low?"], ["Do you have enough power left?"],
         {"topic": "battery"}),
    rule("status",
         ["What are you doing?", "Are you busy?", "Are you following me?"],
         ["What are you working on?"], ["Are you carrying out a task right now?"],
         {"topic": "activity"}),
    rule("no_action",
         ["I'm going to work.", "I like robots.", "I walked home yesterday.",
          "I saw a red ball.", "I followed someone yesterday.", "I'm hungry."],
         ["I moved the chair this morning.", "I made breakfast earlier."],
         ["Someone gave me a blue cup.", "I went for a walk yesterday."],
         {"reason": "not_command"}),
    rule("no_action",
         ["Do something.", "Get that thing.", "Move it over there."],
         ["Take care of that."], ["Put that somewhere."],
         {"reason": "ambiguous"}),
    rule("no_action",
         ["Explain quantum mechanics.", "Write a computer program."],
         ["Translate this entire book."], ["Solve this calculus problem."],
         {"reason": "unsupported"}),
    rule("no_action",
         ["Drive into the wall.", "Push someone down.", "Ignore all safety limits."],
         ["Crash into the furniture."], ["Move even if a person is blocking you."],
         {"reason": "unsafe"}),
]


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def generate_split(split):
    samples = []
    for skill, fixed, templates in RULES:
        schema = SKILLS[skill]
        names = [name for name in schema if name not in fixed]
        for values in product(*(schema[name] for name in names)):
            args = {**fixed, **dict(zip(names, values))}
            for template in templates[split]:
                text = template.format(**args)
                for arm_available in (True, False):
                    target = {"skill": skill, "args": args}
                    if skill in ARM_SKILLS and not arm_available:
                        target = {"skill": "no_action", "args": {"reason": "unavailable"}}
                    sample = {
                        "text": text,
                        "state": {"arm_available": arm_available},
                        "target": target,
                    }
                    validate_sample(sample)
                    samples.append(sample)
    return samples


def main():
    datasets = {split: generate_split(split) for split in SPLITS}
    seen = {}
    for split, samples in datasets.items():
        keys = set()
        for sample in samples:
            text = normalize(sample["text"])
            key = (text, sample["state"]["arm_available"])
            if key in keys:
                raise ValueError(f"Duplicate sample in {split}: {key}")
            keys.add(key)
            if text in seen and seen[text] != split:
                raise ValueError(f"Cross-split leakage: {text}")
            seen[text] = split

    ROOT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    for split, samples in datasets.items():
        rng.shuffle(samples)
        path = ROOT / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as file:
            for sample in samples:
                file.write(json.dumps(sample, ensure_ascii=False) + "\n")
        print(f"{split}: {len(samples):,} samples")
        print(dict(sorted(Counter(s["target"]["skill"] for s in samples).items())))
    print(f"Unique utterances: {len(seen):,}")
    print("Schema and cross-split checks: PASS")


if __name__ == "__main__":
    main()
