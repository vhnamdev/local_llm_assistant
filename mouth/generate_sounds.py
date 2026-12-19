"""Original nonverbal NIMO chirps. No speech synthesis, samples or third-party recordings."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import wave

RATE=24000
PATTERNS={
    'greeting':[(440,650,.12),(600,950,.17)],
    'happy':[(520,650,.09),(660,830,.09),(780,1040,.14)],
    'gentle':[(270,320,.22),(330,290,.25)],
    'curious':[(340,450,.13),(440,730,.26)],
    'sad':[(470,360,.21),(330,210,.28)],
    'angry':[(160,220,.09),(180,140,.09),(160,210,.09)],
    'sleepy':[(310,260,.24),(250,150,.35)],
    'surprised':[(430,1250,.11),(900,650,.14)],
    'success':[(523,540,.10),(659,680,.10),(784,880,.19)],
    'failure':[(370,270,.16),(240,160,.22)],
    'warning':[(850,900,.11),(620,650,.11),(850,900,.11)],
    'thinking':[(310,360,.10),(340,320,.13)],
    'unsure':[(300,265,.30),(270,385,.20)],  # "hmm… hm?": low wavering hum, then a short rising question
}


def render(pattern):
    samples=[]
    for index,(f0,f1,duration) in enumerate(pattern):
        if index:samples.extend([0]*int(RATE*.055))
        for n in range(round(RATE*duration)):
            t=n/RATE
            phase=2*math.pi*(f0*t+(f1-f0)*t*t/(2*duration))+.22*math.sin(2*math.pi*17*t)
            envelope=math.sin(math.pi*t/duration)**2
            signal=(math.sin(phase)+.18*math.sin(2*phase))/1.18
            samples.append(round(32767*.24*envelope*signal))
    return samples


def write_wav(path,samples):
    pcm=array('h',samples)
    import sys
    if sys.byteorder!='little':pcm.byteswap()
    with wave.open(str(path),'wb') as output:
        output.setnchannels(1);output.setsampwidth(2);output.setframerate(RATE);output.writeframes(pcm.tobytes())


def main():
    root=Path(__file__).parent/'sounds'
    root.mkdir(exist_ok=True)
    manifest={'origin':'Original procedural nonverbal NIMO chirps; no copied Microduck samples and no TTS.',
              'format':'PCM16 mono 24000Hz','nominal_peak_limit':.24,'sounds':{},'preview_sequence':[]}
    preview=[]
    for name,pattern in PATTERNS.items():
        samples=render(pattern);path=root/f'{name}.wav'
        write_wav(path,samples)
        manifest['sounds'][name]={'file':path.name,'duration_s':len(samples)/RATE,
                                 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        manifest['preview_sequence'].append({'sound':name,'start_s':len(preview)/RATE,'end_s':(len(preview)+len(samples))/RATE})
        preview+=samples+[0]*round(RATE*.3)
    write_wav(root/'preview.wav',preview)
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Generated {len(PATTERNS)} original nonverbal sounds and preview in {root}')


if __name__=='__main__':main()
