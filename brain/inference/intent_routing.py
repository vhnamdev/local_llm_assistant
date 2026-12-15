"""Semantic composition for previews. Authorization remains a separate, closed gate."""
from data.generators.generate_nimo_v2 import ARM_SKILLS

SCENE_SKILLS=('approach_object','query_visible')


def reject(reason='ambiguous'):return {'skill':'no_action','args':{'reason':reason}}


def choose(prepared,legacy,scene,requested,new_probability,threshold,arm_available):
    expected=prepared['expected_action']
    if expected is not None and expected['skill'] in ('stop','stay'):return expected,'direct_interrupt'
    if expected is not None and expected['skill'] in ('move','turn'):
        return (legacy,'legacy_metric') if legacy==expected else (reject(),'metric_mismatch')
    if requested=='stop':return {'skill':'stop','args':{}},'requested_interrupt'
    if requested in SCENE_SKILLS and new_probability>threshold:
        if scene['skill'] in ('no_action',requested):return scene,'scene'
        return reject(),'decoder_disagreement'
    if requested in ARM_SKILLS and not arm_available:return reject('unavailable'),'capability_guard'
    if requested=='no_action' and legacy['skill']!='no_action':return reject(),'router_rejection'
    return legacy,'legacy'


def execution_check(prepared,action):
    metric=action['skill'] in ('move','turn')
    return {'allowed':False,'reason':'research_preview_only',
            'metric_consistent':action==prepared['expected_action'] if metric else None}


def compose_full(rows,actions):
    """Decision supplies a soft token prior; never overwrite the full decoder's intent."""
    from inference.command_input import compact_command
    return [choose(compact_command(row['text']),action,action,action['skill'],1.,0.,row['state']['arm_available'])
            for row,action in zip(rows,actions)]
