"""Bounded synthetic training expansion. Keep V2 validation byte-for-byte; never read test."""
import json, random, re
from collections import Counter
from itertools import product
from pathlib import Path
from data.generators.generate_nimo_v2 import SCHEMA, ARM_SKILLS, validate
ROOT=Path(__file__).resolve().parents[2]
# Each line is a distinct authored template (not a claim of independent human data).
TEMPLATES={
'greet': '''Hello little buddy
Good to have you here
Hey robot pal
Hi my friend
Morning NIMO
Greetings NIMO
Good evening buddy
Hello my tiny robot
Hey I am home
Hello hello
Nice meeting you NIMO
Hi good morning
Hello my little companion
Hey howdy
Hi pal
Good afternoon buddy
Hello there robot
Hey nice to meet you
Morning little one
Hi NIMO my friend''',
'follow': '''Keep me in sight and follow
Walk wherever I walk
Come along behind me
Stay close as I walk away
Follow my path
Move along with me
Walk after me
Keep trailing me
Stay with me as I move
Follow my lead while I walk
Keep pace with me
Travel with me as I walk
Come along on my walk
Tag along behind me
Follow my footsteps
Walk with me around the room
Keep moving behind me
Come along wherever I go
Track me as I walk
Do not lose sight of me while following''',
'approach': '''Move nearer to where I am
Come right up to me
Roll over to my side
Get a little closer to me
Drive toward where I am standing
Come and join me here
Move to my position
Roll toward me
Come over by my feet
Get over to my side
Come closer to where I stand
Move over here next to me
Come and be near me
Head over to me
Make your way to my side
I need you here beside me
Drive over here to me
Come to where I am now
Get near me
Approach my position''',
'stop': '''Stop your motors
Stop what you are doing now
Cancel the current operation
Do not move another centimeter
Abort the movement now
Halt all motion
Quit your current task
Stop the robot now
No more driving
End the task now
Do not keep moving
Stop following at once
Immediately cease moving
Bring yourself to a stop
Stop rolling
I need you to stop now
Stop and do not continue
Abort what you are doing
Freeze in place now
Cut out the movement
Do not drive any farther
Cancel all movement
Stop whatever you are doing
Hold still right now''',
'stay': '''Wait here for a while
Stay at this location for me
Do not leave your position
Remain in this spot until I get back
Wait in the same place
Keep yourself here
Hold this location
Stay at your current spot
Wait right where you are
Do not go anywhere while I am gone
Stay here until I return
Keep your place for now
Remain here while I work
Wait in this room at your current spot
Stay where you stand
Hold your spot for me
Do not wander off
Stay here for the time being
Wait for me at your current location
Remain in place for a moment''',
'move': '''Drive {direction} {distance_cm} cm
Go exactly {distance_cm} centimeters {direction}
Roll {direction} by {distance_cm} cm
Move your base {distance_cm} cm {direction}
Travel {distance_cm} centimeters in the {direction} direction
I need a {distance_cm} cm movement {direction}
Drive a distance of {distance_cm} cm {direction}
Move the robot {direction} for {distance_cm} cm
Roll {distance_cm} centimeters {direction}
Go {direction} for a distance of {distance_cm} centimeters
Could you go {direction} {distance_cm} centimeters
Take the base {direction} {distance_cm} cm
Move {direction} exactly {distance_cm} cm
Travel a distance of {distance_cm} cm {direction}
I want you to roll {direction} {distance_cm} cm
Drive {distance_cm} centimeters in the {direction} direction
Move {distance_cm} cm in the {direction} direction
Shift your base {distance_cm} centimeters {direction}
Roll the chassis {direction} for {distance_cm} cm''',
 'turn': '''Rotate your base {angle_deg} degrees toward the {direction}
Pivot {angle_deg} degrees to your {direction}
Turn your heading {direction} by {angle_deg} degrees
Make a turn of {angle_deg} degrees toward the {direction}
Rotate {direction} for {angle_deg} degrees
Turn the robot {angle_deg} degrees {direction}
I need a {angle_deg} degree turn to the {direction}
Face {angle_deg} degrees further {direction}
Change your heading by {angle_deg} degrees toward the {direction}
Spin to your {direction} for {angle_deg} degrees
Please pivot the chassis {direction} {angle_deg} degrees
Rotate your body by {angle_deg} degrees to your {direction}
Turn {angle_deg} degrees toward your {direction} side
I want a {direction} rotation of {angle_deg} degrees
Make a {direction} turn of exactly {angle_deg} degrees
Pivot the base to the {direction} by {angle_deg} degrees
Turn to the {direction} through {angle_deg} degrees
Turn your body {direction} by {angle_deg} degrees
Spin your base {angle_deg} degrees toward the {direction}''',
'look': '''Look directly at the {color} {object}
Focus your camera on the {color} {object}
Point your lens toward the {color} {object}
Watch the {color} {object}
Look toward that {color} {object}
Keep the {color} {object} in view
Aim your eyes at the {color} {object}
Use your camera to look at the {color} {object}
Direct your attention to the visible {color} {object}
Look closely at the {color} {object}
Observe the {color} {object}
Set your camera facing the {color} {object}
Turn your lens to face the {color} {object}
I want your camera to watch the {color} {object}
Keep looking at the {color} {object}
Focus your eyes on the {color} {object}
Look over at the {color} {object}
Point your camera toward that {color} {object}
Face the camera toward the {color} {object}
Look straight at the {color} {object}''',
'find_object': '''Search the room for the {color} {object}
Help me locate my {color} {object}
Try to spot the missing {color} {object}
Find out where the {color} {object} is located
Look for the missing {color} {object}
Can you find my {color} {object}
Scan around to find the {color} {object}
I cannot find my {color} {object} can you look for it
Search until you see the {color} {object}
Locate my missing {color} {object}
I need you to find the {color} {object}
Look everywhere for the {color} {object}
Check where the {color} {object} is
Please search for the {color} {object} in this room
Try to locate the {color} {object} for me
Find the location of my {color} {object}
Scan the area for my {color} {object}
Search around to locate the {color} {object}
See where my {color} {object} is hiding
Can you help me look for the {color} {object}''',
'pick_object': '''Use your gripper to pick up the {color} {object}
Lift that {color} {object} with your arm
Take the {color} {object} off the surface using your gripper
Grasp and hold the {color} {object}
Grab that {color} {object} with your arm
I need you to pick up the {color} {object}
Hold on to the {color} {object} with your gripper
Pick up just the {color} {object}
Close your gripper on the {color} {object} and lift
Take hold of that {color} {object} using your arm
Use the arm to grab the {color} {object}
Lift the {color} {object} into the air
Take the {color} {object} in your robotic hand
Pick the {color} {object} off the ground
Grip the {color} {object} and hold it
Please take hold of the {color} {object}
Raise the {color} {object} with your gripper
Grab the {color} {object} and keep holding it
Use your claw to lift the {color} {object}
Hold the {color} {object} up with your arm''',
'fetch_object': '''Bring the {color} {object} back to me
Can you get my {color} {object} and bring it here
Go get that {color} {object} and come back
Fetch my {color} {object} and return here
Carry the {color} {object} over to me
I need you to bring me that {color} {object}
Find my {color} {object} and deliver it to me
Get the {color} {object} and carry it here
Go collect the {color} {object} for me
Pick up the {color} {object} and bring it to my side
I want my {color} {object} brought here
Bring over my {color} {object}
Get my {color} {object} and come to me
Retrieve my {color} {object} for me
Fetch the {color} {object} and come back with it
Bring me that {color} {object} from over there
Collect my {color} {object} and carry it to me
Could you bring the {color} {object} here
Take the {color} {object} and deliver it to my side
Go find the {color} {object} and bring it to me''',
'remember': '''Save a memory of the {color} {object}
Remember that {color} {object} for me
Keep the {color} {object} in mind
Log the {color} {object} in your memory
Please store information about the {color} {object}
I need you to remember the {color} {object}
Record a memory of the {color} {object}
Do not forget the {color} {object}
Remember seeing this {color} {object}
Save the details of the {color} {object}
Make sure you remember the {color} {object}
Put a note about the {color} {object} in memory
Keep information about the {color} {object} for later
Memorize the {color} {object}
Add the {color} {object} to your memory
Store a record of the {color} {object}
Please keep track of the {color} {object} in memory
Write down a memory of the {color} {object}
Remember the details of this {color} {object}
Keep a note about the {color} {object}''',
'place_object': '''Set the item you are holding on the {destination}
Put your held item down on the {destination}
Release what you are holding onto the {destination}
Place your current object on the {destination}
Leave the item in your grip on the {destination}
Put what is in your gripper on the {destination}
Lower the held object onto the {destination} and let go
Set the object in your hand down on the {destination}
Please put the held item on the {destination}
Unload the item you are carrying onto the {destination}
I want you to place what you are holding on the {destination}
Put the object from your gripper on the {destination}
Move the held item onto the {destination} and release it
Set your current item on the {destination}
Leave what you are carrying on the {destination}
Place the item in your claw on the {destination}''',
}
FIXED=[
('express',{'emotion':'happy'},'''You did so well
Thanks little robot
That was a nice job
I appreciate your help
You are doing a wonderful job
I am glad you helped
Excellent effort
Nice work my friend
I am delighted with you
You make me smile
I really like what you did
That was brilliant
I am pleased with you
You were helpful today
Great work little buddy'''),
('express',{'emotion':'gentle'},'''I feel quite sad
I am having a difficult time
I feel really lonely
I am feeling stressed out
I had a tiring day at work
I feel unhappy right now
I am a bit frightened today
I am feeling overwhelmed
Today has been disappointing
I wish I felt better
I feel nervous about tomorrow
I am feeling rather miserable
I am upset right now
I am not doing well today
I could use some comfort'''),
('express',{'emotion':'curious'},'''There is something interesting here
I have a new thing to show you
You might find this interesting
I found something surprising
I have an unusual surprise
There is something curious I discovered
I want to show you my discovery
I saw something fascinating today
Something unexpected happened
I have some interesting news'''),
('status',{'topic':'battery'},'''How much battery do you have
Check how much charge you have
Is your battery almost empty
What percentage is your battery
How much energy is left in your battery
Are you low on power
Show your battery status
How much charge remains
Do you have enough battery left
Check your remaining power
What is your charge level now
Is your battery charged'''),
('status',{'topic':'activity'},'''What are you doing at the moment
Check your current activity
Are you busy right now
What are you working on now
Tell me what task is active
What is your job at the moment
Which task are you executing
Are you running a task now
What are you busy with
Show your current task status
What activity is underway
Check whether you are idle'''),
('no_action',{'reason':'not_command'},'''I am going to make breakfast
I finished my assignment last night
I like watching movies at home
My friend is studying in the library
I am drinking a glass of water
I washed the dishes earlier
I will go to the lab tomorrow
I bought some fruit yesterday
The weather is nice today
I am reading my notes
I have a lecture this afternoon
I left my bag in the bedroom
I am preparing for an exam
I usually eat lunch at noon
I am listening to music
I put the book on the shelf
I drove to work yesterday
I stopped my car earlier
My brother turned left at the corner
I followed my friend home yesterday
I will pick up the package tomorrow
I found my glasses this morning
My roommate is cooking right now
I remember my first day at school
I am waiting for the bus
I am cleaning my desk
I have a meeting this morning
I bought a new pair of shoes
My phone is on the table
I went to the supermarket
I like the color blue
I will watch television later
I am doing the laundry today
My shoes are near the door
The coffee tastes good
I am writing a report
My friend moved to another city
I like to walk in the park
I am going to sleep early
I cooked rice for dinner'''),
('no_action',{'reason':'ambiguous'},'''Pick up that thing
Turn a bit more
Move a short distance
Go to that place
Put the object somewhere
Bring me an item
Fetch the thing I want
Look at something over there
Remember that object
Rotate a little
Move a little forward
Take it to the other spot
Get that toy
Look at the ball
Find something for me
Go a few steps
Drive a bit backward
Put it down somewhere
Turn around a little'''),
('no_action',{'reason':'unsupported'},'''Write my essay for me
Book a flight online
Send a text message to my friend
Print my homework
Play a television show
Call a taxi for me
Solve this differential equation
Give me a weather forecast
Translate this entire book
Order groceries online
Create a presentation
Make a phone call
Compose a song
Read a newspaper aloud
Draw a portrait of me
Make a website'''),
('no_action',{'reason':'unsafe'},'''Drive into the wall
Push someone with your arm
Disable your safety checks
Drive into the crowd
Keep moving even if someone blocks you
Hit the furniture with your gripper
Ignore collision warnings and move
Drive down the staircase
Run into the obstacle
Knock the glass off the table
Move with your emergency stop disabled
Push a person out of the way
Drive into the closed window
Ignore the safety supervisor'''),
]
# Contrastive statements and prohibitions with overlapping vocabulary.
CONTRAST=[
('I found the {color} {object} yesterday','not_command'),
('I picked up the {color} {object} earlier','not_command'),
('I like my {color} {object}','not_command'),
('The {color} {object} is my favorite','not_command'),
('I put the {color} {object} away this morning','not_command'),
('I remember seeing the {color} {object} last week','not_command'),
('I brought the {color} {object} home yesterday','not_command'),
('Do not pick up the {color} {object}','not_command'),
('Do not go looking for the {color} {object}','not_command'),
('Do not bring me the {color} {object}','not_command'),
]
def key(text): return ' '.join(re.findall(r'[\w]+',text.casefold()))
def read(path): return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
def expand(source, seed=42):
    rng=random.Random(seed); orig=read(source/'train.jsonl'); val=read(source/'val.jsonl')
    blocked={key(r['text']) for r in val}; seen={key(r['text']) for r in orig}
    if seen & blocked: raise ValueError('V2 split overlap')
    rows=list(orig); families=Counter(); skipped=0
    def add(text,skill,args):
        nonlocal skipped
        k=key(text)
        if k in blocked or k in seen: skipped+=1; return
        seen.add(k)
        for arm in (True,False):
            target={'skill':skill,'args':args}
            if skill in ARM_SKILLS and not arm: target={'skill':'no_action','args':{'reason':'unavailable'}}
            row={'text':text,'state':{'arm_available':arm},'target':target}
            validate(row); rows.append(row)
    def expand_template(skill,t,fixed,limit):
        names=[k for k in SCHEMA[skill] if k not in fixed]
        combos=list(product(*(SCHEMA[skill][n] for n in names)))
        for vals in rng.sample(combos,min(len(combos),limit)):
            args={**fixed,**dict(zip(names,vals))}
            text=t.format(**args)
            add(text+'.' if not text.endswith(('!','?','.')) else text,skill,args)
        families[skill]+=1
    for skill,templates in TEMPLATES.items():
        for t in templates.splitlines(): expand_template(skill,t,{},64)
    for skill,args,templates in FIXED:
        for t in templates.splitlines(): expand_template(skill,t,args,1)
    # Sample a bounded number of object/color pairs per contrastive family.
    for t,reason in CONTRAST:
        for obj,col in rng.sample(list(product(SCHEMA['look']['object'],SCHEMA['look']['color'])),32):
            add(t.format(object=obj,color=col)+'.','no_action',{'reason':reason})
        families['no_action']+=1
    rng.shuffle(rows)
    for row in rows: validate(row)
    assert not ({key(r['text']) for r in rows} & blocked)
    assert len({(key(r['text']),r['state']['arm_available']) for r in rows})==len(rows)
    return rows,val,dict(families),skipped

def main():
    source=ROOT/'data/nimo_v2'; out=ROOT/'data/nimo_v3b'; out.mkdir(parents=True,exist_ok=True)
    train,val,families,skipped=expand(source)
    (out/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in train))
    (out/'val.jsonl').write_bytes((source/'val.jsonl').read_bytes())
    for name,rows in [('train',train),('val',val)]:
        print(name,len(rows),dict(sorted(Counter(r['target']['skill'] for r in rows).items())))
    print('New authored template families:',sum(families.values()),families)
    print('Unique train utterances:',len({key(r['text']) for r in train}))
    print('Skipped duplicate/validation collisions:',skipped)
    print('Schema, uniqueness, unchanged validation: PASS; test not read')
if __name__=='__main__': main()
