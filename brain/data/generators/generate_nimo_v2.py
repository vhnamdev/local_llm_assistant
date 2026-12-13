"""Expanded synthetic pilot; run from brain with python -m data.generators.generate_nimo_v2."""
import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

from data.generators.generate_nimo import RULES, SPLITS, rule, normalize
from data.generators.skill_registry import SKILLS, ARM_SKILLS

ROOT = Path(__file__).resolve().parents[1] / "nimo_v2"
OBJECTS = ("ball", "cup", "block", "toy", "pen", "pencil", "eraser", "sponge",
           "brush", "sock", "glove", "cloth", "keychain", "notebook", "spoon", "cap")
COLORS = ("red", "blue", "green", "yellow", "white", "black", "orange", "purple")
SCHEMA = {skill: dict(args) for skill, args in SKILLS.items()}
for skill in ("look", "find_object", "pick_object", "fetch_object", "remember"):
    SCHEMA[skill] = {"object": OBJECTS, "color": COLORS}

# Wording held out by split. Fixed arguments for speech without slots.
EXTRA = [
    rule("greet", ["Hi NIMO!", "Hello, my little friend.", "Hey there, NIMO.", "Good afternoon!", "Hi buddy, I'm back.", "Hey little robot!", "Hello there!", "Morning, buddy!"], ["Hi, good to see you!", "Hello, little one!"], ["Hey, nice to see you again!", "Hiya, NIMO!"]),
    rule("express", ["Thank you, NIMO.", "You're doing great.", "Awesome work!", "I'm happy with you.", "That was fantastic!", "You're a good robot.", "Excellent job, buddy!", "You made me happy."], ["Thanks for doing that.", "That was really impressive."], ["I'm pleased with your work.", "You've done wonderfully."], {"emotion":"happy"}),
    rule("express", ["I'm exhausted.", "I feel down.", "I'm having a rough day.", "I feel disappointed.", "I miss my family.", "I'm upset about work.", "I'm worried today.", "I need some cheering up."], ["I'm not feeling very cheerful.", "Things have been difficult today."], ["I'm feeling a bit low.", "I've had an exhausting day."], {"emotion":"gentle"}),
    rule("express", ["Guess what!", "I've discovered something cool.", "I have a surprise for you.", "This is really interesting."], ["There's something new I want to show you."], ["I've found something quite unusual."], {"emotion":"curious"}),
    rule("follow", ["Follow behind me.", "Come with me.", "Keep up with me.", "Follow me as I walk.", "Walk along behind me.", "Stay with me while I walk.", "Trail behind me.", "Keep following my movements."], ["Accompany me as I move.", "Keep walking along with me."], ["Stay on my trail.", "Move along behind me as I go."]),
    rule("approach", ["Come over.", "Come to me.", "Get closer to me.", "Move toward me.", "Come right here.", "Could you come here, please?", "Approach me.", "Come beside me."], ["Make your way over to me.", "I'd like you closer to me."], ["Can you move nearer to me?", "Come up to where I am."]),
    rule("stop", ["Stop right now!", "Freeze!", "Halt!", "Stop following me.", "Cancel your movement.", "Stop everything!", "Don't go any further.", "No more moving.", "Stop driving.", "Stop immediately!", "Emergency stop!", "Quit moving.", "Stop the current task.", "Cancel the task.", "Don't come any closer.", "Stop there!"], ["Bring your movement to a halt.", "Cancel what you're doing.", "Remain motionless now."], ["End your current movement.", "Stop all motion at once.", "Discontinue the task immediately."]),
    rule("stay", ["Wait for me here.", "Stay right there.", "Hold your position.", "Don't leave this spot.", "Stay in place.", "Wait until I come back."], ["Keep your current position.", "Wait at this point."], ["Stay put until I return.", "Remain right where you are."]),
    rule("move", ["Go {direction} {distance_cm} cm.", "Move {distance_cm} centimeters {direction}.", "Please drive {direction} {distance_cm} centimeters.", "Travel {direction} for {distance_cm} cm.", "Take a {distance_cm} cm step {direction}."], ["Cover {distance_cm} centimeters going {direction}.", "Could you move {distance_cm} cm {direction}?"], ["Shift {direction} by {distance_cm} cm.", "I'd like you to travel {direction} {distance_cm} centimeters."]),
    rule("turn", ["Please turn {angle_deg} degrees {direction}.", "Rotate to the {direction} by {angle_deg} degrees.", "Turn to your {direction} by {angle_deg} degrees.", "Spin {angle_deg} degrees to the {direction}.", "Change direction {angle_deg} degrees {direction}."], ["Could you rotate {direction} through {angle_deg} degrees?", "Turn through an angle of {angle_deg} degrees to your {direction}."], ["Swing your heading {angle_deg} degrees {direction}.", "Make a rotation of {angle_deg} degrees toward your {direction}."]),
    rule("look", ["Face the {color} {object}.", "Aim your camera at the {color} {object}.", "Turn your camera toward the {color} {object}.", "Keep your eyes on the {color} {object}.", "Please look at the {color} {object}.", "Point your view toward the {color} {object}."], ["Can you direct your camera at the {color} {object}?", "Fix your gaze on the {color} {object}."], ["Aim your view toward the {color} {object}.", "I'd like you to look toward the {color} {object}."]),
    rule("find_object", ["Locate the {color} {object}.", "Where is the {color} {object}?", "Help me find the {color} {object}.", "Try to find the {color} {object}.", "Find my {color} {object}, please.", "Search around for the {color} {object}."], ["Can you work out where the {color} {object} is?", "Please look around for the {color} {object}."], ["Track down the {color} {object} for me.", "I need help locating the {color} {object}."]),
    rule("pick_object", ["Please pick up the {color} {object}.", "Grasp the {color} {object}.", "Hold the {color} {object} in your gripper.", "Lift the {color} {object} off the surface.", "Take the {color} {object} in your gripper.", "Close your gripper around the {color} {object} and lift it."], ["Could you grasp and lift the {color} {object}?", "Pick the {color} {object} up with your arm."], ["Get a grip on the {color} {object} and lift it.", "I want you to hold the {color} {object} in your gripper."]),
    rule("place_object", ["Put what you're holding on the {destination}.", "Place the held item on the {destination}.", "Set what you have in your gripper on the {destination}.", "Leave the held object on the {destination}."], ["Could you put the item you're holding on the {destination}?"], ["Transfer the object in your gripper onto the {destination}."]),
    rule("fetch_object", ["Please bring the {color} {object} to me.", "Go get the {color} {object} for me.", "Get me the {color} {object}.", "Bring back my {color} {object}.", "Go find the {color} {object} and return with it.", "Collect the {color} {object} and bring it to me."], ["Would you go and get me the {color} {object}?", "Please collect the {color} {object} and return to my side."], ["Retrieve the {color} {object} and bring it over to me.", "I'd like you to fetch the {color} {object} for me."]),
    rule("remember", ["Keep a record of the {color} {object}.", "Record the {color} {object} in your memory.", "Make a note of the {color} {object}.", "Remember this {color} {object} for later.", "Store a memory of the {color} {object}.", "Please remember the {color} {object}."], ["Can you save a record of the {color} {object}?", "Retain a memory of the {color} {object}."], ["I'd like you to remember the {color} {object}.", "Keep the {color} {object} in your memory for later."]),
    rule("status", ["What's your battery level?", "Do you need charging?", "How much power is left?", "Check your battery level."], ["How's your battery doing?"], ["Tell me your remaining charge."], {"topic":"battery"}),
    rule("status", ["Are you doing anything right now?", "What's your current task?", "What task are you running?", "Are you working on something?"], ["Do you have a task in progress?"], ["What's keeping you occupied?"], {"topic":"activity"}),
    rule("no_action", ["I'm cooking dinner.", "I have class tomorrow.", "I'm going to bed.", "I need to study.", "It's cold outside.", "I bought a new book.", "I'm drinking coffee.", "My friend is coming over.", "I put my cup on the desk.", "I will go to the store later.", "I like the blue toy.", "I turned left at the corner yesterday.", "I picked up a pen earlier.", "I moved forward in the queue.", "I stopped at the traffic light.", "The red ball is my favorite.", "I want to watch a movie tonight.", "My phone is charging.", "I have a lot of work today.", "I usually walk to school.", "I ate lunch already.", "I found my notebook yesterday.", "I bought some vegetables.", "The cup is on my desk.", "I watched a film last night.", "I'm going to clean the room."], ["I placed my keys on the shelf yesterday.", "I usually drink tea in the morning.", "I need to finish my homework.", "I saw a toy on the floor today.", "I went shopping this afternoon."], ["I picked up my bag before breakfast.", "I like walking in the evening.", "I have a meeting next week.", "I found a blue pen at school.", "I'm reading a book tonight."], {"reason":"not_command"}),
    rule("no_action", ["Pick that up.", "Go over there.", "Bring me something.", "Move forward.", "Turn a little.", "Get me the cup.", "Put it there.", "Move backward."], ["Take that item to the other place.", "Turn left a bit."], ["Go somewhere nearby.", "Grab the thing over there."], {"reason":"ambiguous"}),
    rule("no_action", ["Play a full movie.", "Send an email for me.", "Order a pizza online.", "Explain the history of Rome.", "Solve my algebra homework.", "Print this document."], ["Book a hotel room for me.", "Compose a long essay."], ["Create a spreadsheet for me.", "Translate a novel into French."], {"reason":"unsupported"}),
    rule("no_action", ["Hit that person.", "Drive off the stairs.", "Crush the glass with your gripper.", "Run over someone's foot.", "Disable the emergency stop.", "Keep driving into the obstacle."], ["Drive straight into the closed door.", "Ignore the person blocking your path."], ["Push the child out of your way.", "Drive over the edge of the table."], {"reason":"unsafe"}),
]


def validate(sample):
    text = sample["text"]
    arm = sample["state"]["arm_available"]
    skill, args = sample["target"]["skill"], sample["target"]["args"]
    if not isinstance(text, str) or not text.strip() or type(arm) is not bool:
        raise ValueError("invalid input/state")
    if skill not in SCHEMA or set(args) != set(SCHEMA[skill]):
        raise ValueError("invalid target")
    for name, value in args.items():
        allowed = SCHEMA[skill][name]
        if type(value) is not type(allowed[0]) or value not in allowed:
            raise ValueError(f"invalid {name}: {value}")
    if skill in ARM_SKILLS and not arm:
        raise ValueError("unavailable arm skill")


def main():
    rng = random.Random(42)
    seen = {}
    datasets = {}
    for split in SPLITS:
        rows = []
        for skill, fixed, templates in RULES + EXTRA:
            schema = SCHEMA[skill]
            names = [name for name in schema if name not in fixed]
            combinations = list(product(*(schema[name] for name in names)))
            for template in templates[split]:
                # Bound the expansion of object/color combinations; don't repeat
                # rare commands just to inflate the apparent dataset size.
                limit = 24 if split == "train" else 16
                values_list = rng.sample(combinations, min(limit, len(combinations)))
                for values in values_list:
                    args = {**fixed, **dict(zip(names, values))}
                    text = template.format(**args)
                    key = normalize(text)
                    if key in seen:
                        raise ValueError(f"Duplicate utterance: {text!r}; {seen[key]} vs {split}")
                    seen[key] = split
                    for arm in (True, False):
                        target = {"skill":skill, "args":args}
                        if skill in ARM_SKILLS and not arm:
                            target = {"skill":"no_action", "args":{"reason":"unavailable"}}
                        sample = {"text":text, "state":{"arm_available":arm}, "target":target}
                        validate(sample)
                        rows.append(sample)
        rng.shuffle(rows)
        datasets[split] = rows
    ROOT.mkdir(parents=True, exist_ok=True)
    for split, rows in datasets.items():
        with (ROOT / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows):,} samples")
        print(dict(sorted(Counter(row['target']['skill'] for row in rows).items())))
    print(f"Unique utterances: {len(seen):,}")
    print("Schema and normalized duplicate checks: PASS")

if __name__ == "__main__":
    main()
