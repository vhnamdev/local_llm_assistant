"""Decision-first input compression; retain unknown clauses instead of extracting verbs."""
import re
from data.intent_vnext import SCHEMA,TAGGED_CONTRACT
from inference.command_input import compact_command


def prepare(text,decision_tag):
    if not isinstance(decision_tag,str) or decision_tag not in SCHEMA:raise ValueError('Unknown Decision tag')
    parsed=compact_command(text)
    # A blocked/compound parse must retain the complete text for semantic interpretation.
    compact=parsed['text'] if parsed['text'] is not None else ' '.join(text.casefold().replace('’',"'").split()).rstrip('.!?')
    return {'original_text':text,'text':compact,'decision_tag':decision_tag,'input_contract':TAGGED_CONTRACT,
            'parser_status':parsed['status'],'parser_rejection':parsed['rejection']}


def format_prompt(row):
    if row.get('input_contract')!=TAGGED_CONTRACT:raise ValueError('Tagged input contract mismatch')
    if row.get('decision_tag') not in SCHEMA or not isinstance(row.get('text'),str) or not row['text'].strip():
        raise ValueError('Invalid tagged text')
    if set(row['state'])!={'arm_available'} or type(row['state']['arm_available']) is not bool:raise ValueError('Invalid arm state')
    return f"D={row['decision_tag']}\nA={int(row['state']['arm_available'])}\nU={row['text']}\nAction:\n"
