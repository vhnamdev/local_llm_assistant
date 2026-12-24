"""Experimental paraphrase adapter for the ordered-mission simulator."""
import re
from pathlib import Path

import torch

from data.intent_vnext import COLORS, OBJECTS
from decision.nimo_v5_model import bytes_ids, digest, load_decision, pad

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'brain/checkpoints/nimo_v5_step3_smooth_seed42/epoch_010.pt'
LABELS = ('reject', 'turn', 'approach_object')
CONTEXT = re.compile(r"\b(?:not|never|don't|didn't|if|unless|when|later|tomorrow|yesterday|said|says|told|before|after|pretend|imagine|instead|except|but)\b")
SEPARATOR = re.compile(r'(?<!hundred)\s*,?\s+\b(?:and then|then|and)\s+')
ITEMS = set(OBJECTS) - {'any'}
HUES = set(COLORS) - {'any'}


FILLERS = {'uh', 'um', 'uhm', 'er', 'ah', 'hmm', 'okay', 'ok', 'so', 'like', 'nimo', 'robot', 'hey', 'hi', 'hello', 'please', 'thanks'}


def heard_like(word, heard):
    """A planned target word counts as heard if said, or if a heard word with the same first letter is close (ASR
    'blew' -> 'blue', 'cop' -> 'cup'); the first letter keeps 'bed' from passing as 'red'. Cutoff as in corrections()."""
    import difflib
    return word in heard or any(w[:1] == word[:1] and difflib.SequenceMatcher(None, word, w).ratio() >= .6 for w in heard)


def grammar_words():
    """Every word the command grammar can accept, read from the grammar itself."""
    from inference import command_input
    from navigation import voice_mission
    words = set(COLORS) | set(OBJECTS) | {'and', 'then', 'first', 'object', 'thing'}
    for source in (command_input, voice_mission):
        for value in vars(source).values():
            if isinstance(value, re.Pattern):
                words |= set(re.findall(r'[a-z]{2,}', value.pattern))
    words |= set(command_input.UNITS) | set(command_input.TENS) | {'hundred', 'half'}
    return words


# Words that carry the meaning of a command: never rewritten even though ASR may have misheard them
# (forward<->backward are close in spelling; a wrong guess would drive the robot the other way).
NEGATION = {'not', "don't", 'dont', 'never', 'no', "doesn't", "shouldn't", "can't", 'cannot', 'without'}
MEANING = {'left', 'right', 'forward', 'forwards', 'backward', 'backwards', 'back', 'stop', 'halt'} | NEGATION | HUES


def corrections(text, vocabulary, valid, limit=200):
    """Return (sentence, changes) for the least-edited correction of ASR words that `valid` accepts.
    A word may be replaced by a similar command word, merged with neighbours ("for work" -> "forward"),
    split in two ("angle" -> "and go") or dropped. Unknown words are tried first; valid connective words
    ("angle", "for", "a") are edited only at a higher cost, and MEANING words and numbers never.
    None when no correction yields a valid command."""
    import difflib, functools, time
    words = [w for w in re.findall(r"[a-z0-9']+", text.casefold()) if w not in FILLERS]
    if NEGATION & set(words):
        return None  # a negated sentence is never rewritten into a command
    deadline = time.monotonic() + 1.5
    pool = sorted(vocabulary)
    from inference.command_input import TENS, UNITS
    numeric = lambda w: w in TENS or w in UNITS or w in ('hundred', 'half') or w.replace('.', '').isdigit()
    words_only = [w for w in pool if not numeric(w)]
    pairs = {a + b: (a, b) for a in words_only for b in words_only}
    @functools.lru_cache(maxsize=None)
    def close(token, pool_name, n):
        return [(m, difflib.SequenceMatcher(None, token, m).ratio())
                for m in difflib.get_close_matches(token, pairs if pool_name == 'pairs' else words_only, n=n, cutoff=.6)]
    def options(i, current):
        token = current[i]
        # Never guess amounts: no word becomes a number, and an unknown word in a slot that English number
        # grammar could extend ("slip three" = fifty-three?, "fifty slip", "hundred slip") is never dropped or merged.
        before = current[i - 1] if i else ''
        after = current[i + 1] if i + 1 < len(current) else ''
        part_of_number = after in UNITS[1:10] or before in TENS or 'hundred' in (before, after)
        if token in MEANING:
            return []
        if part_of_number:
            return [(2 - r, current[:i] + [m] + current[i+1:]) for m, r in close(token, 'words', 3) if m != token]
        found = [(1, current[:i] + current[i+1:])]  # drop
        for match, ratio in close(token, 'words', 3):
            if match != token:
                found.append((2 - ratio, current[:i] + [match] + current[i+1:]))
        # ASR also fuses two quick words into one ("and go" -> "angle"); when the second half is
        # already the next word ("angle go to"), only the first half was misheard.
        for match, ratio in close(token, 'pairs', 3):
            first, second = pairs[match]
            fixed = [first] if after == second else [first, second]
            found.append((2.2 - ratio, current[:i] + fixed + current[i+1:]))
        # ASR often splits one word into several ("for a walk" -> "forward"): merge 2-3 adjacent
        # non-number words around the unknown one, even if the others are valid words on their own.
        for a in range(max(0, i - 2), i + 1):
            for b in range(max(i, a + 1), min(len(current), a + 3)):
                span = current[a:b+1]
                if any(numeric(w) for w in span):
                    continue
                for match, ratio in close(''.join(span), 'words', 2):
                    # a meaning word may only grow into its own longer form ("back word" -> "backward")
                    if all(match.startswith(w) for w in span if w in MEANING):
                        found.append((len(span) - ratio, current[:a] + [match] + current[b+1:]))
        return found
    known = lambda w: w in vocabulary or w.replace('.', '').isdigit()
    frontier, seen, tried = [(0., words)], set(), 0
    while frontier and tried < limit and time.monotonic() < deadline:
        frontier.sort(key=lambda item: item[0])
        cost, current = frontier.pop(0)
        key = tuple(current)
        if key in seen:
            continue
        seen.add(key);tried += 1
        sentence = ' '.join(current)
        unknown = [i for i, w in enumerate(current) if not known(w)]
        if not unknown and sentence and valid(sentence):
            return sentence, round(cost, 2)
        # Fix the first unknown word; once none remain, any connective word may be the misheard one.
        editable = unknown[:1] or [i for i, w in enumerate(current) if w not in MEANING and not numeric(w)]
        for i in editable:
            extra_cost = 0 if unknown else 1
            frontier += [(cost + extra + extra_cost, option) for extra, option in options(i, current)]
    return None


class MissionAdapter:
    def __init__(self, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['version'] != 1 or digest(PARENT) != checkpoint['parent_sha256']:
            raise ValueError('Mission adapter version or encoder identity mismatch')
        self.encoder, _ = load_decision(PARENT, 'cpu')
        self.weights = checkpoint['weights']
        self.bias = checkpoint['bias']
        self.vocabulary = set(checkpoint['vocabulary'])
        self.threshold = checkpoint['threshold']
        self.command_openers = set(checkpoint.get('command_openers', []))

    @torch.inference_mode()
    def infer_clause(self, text):
        words = text.split()
        if not words or len(text.encode()) > 250 or set(words) - self.vocabulary:
            return None
        ids, lengths = pad([bytes_ids(text)])
        features = self.encoder.encode(ids, lengths)
        probabilities = (features @ self.weights.T + self.bias).softmax(-1)[0]
        score, index = probabilities.max(0)
        if float(score) < self.threshold:
            return None
        label = LABELS[int(index)]
        if self.command_openers:
            predicate = words[1:] if words[0] == 'please' else words
            if not predicate or predicate[0] not in self.command_openers:
                return None
        directions = [w for w in words if w in ('left', 'right')]
        colors = [w for w in words if w in HUES]
        nouns = [w for w in words if w in ITEMS or w in ('object', 'thing')]
        if label == 'turn' and len(directions) == 1 and not colors and not nouns:
            return {'skill':'turn','args':{'direction':directions[0],'angle_deg':90},
                    'angle_source':'simulation_default'}
        if label == 'approach_object' and len(colors) == len(nouns) == 1 and not directions:
            noun = 'any' if nouns[0] in ('object', 'thing') else nouns[0]
            return {'skill':label, 'args':{'color':colors[0],'object':noun}}
        return None

    def plan_corrected(self, text):
        """Plan the heard text; if it is not a command, try the least-edited vocabulary correction."""
        plan = self.plan(text)
        if plan:
            return plan, None
        if not hasattr(self, '_words'):
            self._words = grammar_words() | self.vocabulary
        found = corrections(text, self._words, lambda sentence: bool(self.plan(sentence)))
        return (self.plan(found[0]), found[0]) if found else ([], None)

    def plan(self, text):
        from navigation.voice_mission import mission_plan
        sentence = ' '.join(text.casefold().replace('’', "'").split()).rstrip('.!?')
        if not sentence or len(sentence) > 500:
            return []
        # Preserve complete established commands, including “don't move”.
        original = mission_plan(sentence)
        if original:
            return original
        if CONTEXT.search(sentence) or '?' in text:
            return []
        steps = []
        for clause in SEPARATOR.split(sentence):
            clause = clause.removeprefix('first ').strip()
            known = mission_plan(clause)
            action = known[0] if len(known) == 1 else self.infer_clause(clause)
            if action is None:
                return []
            steps.append(action)
        return steps
