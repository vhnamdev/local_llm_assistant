"""LoRA fine-tune of a small pretrained LLM (default Qwen2.5-0.5B-Instruct) on the SLM's own training corpus:
the fair 'just fine-tune an LLM' baseline. Text -> compact JSON plan; loss on the plan tokens only.

PYTHONPATH=brain:. python -m training.finetune_llm_planner OUT_DIR [--rows 100000] [--batch 8] [--accum 4]
"""
import argparse, json, math, random, time
from pathlib import Path
from zipfile import ZipFile

import torch
import transformers.utils as _tu, transformers.utils.import_utils as _iu
# shortcut: local_llm has a stray 2017 'torch-vision' package that breaks transformers' vision imports; text only here.
_iu.is_torchvision_available = _tu.is_torchvision_available = lambda: False
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / 'brain/data/nimo_voice_missions_en_1m_v3/nimo_voice_missions_1m_v3.zip'
BASE = 'Qwen/Qwen2.5-0.5B-Instruct'


def prompt(text):
    return f'Command: {text}\nPlan:'


def target(plan):
    return ' ' + json.dumps(plan or [], separators=(',', ':'))


class FinetunedPlanner:
    """text -> plan (list) or None when the output is not valid JSON."""
    def __init__(self, path, device='cuda', dtype=torch.bfloat16):
        from peft import PeftModel
        path = Path(path)
        base = json.loads((path / 'run.json').read_text())['base']
        self.tok = AutoTokenizer.from_pretrained(base, padding_side='left')
        model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(device)
        self.model = PeftModel.from_pretrained(model, path / 'adapter').merge_and_unload().eval()
        self.device = device

    @torch.inference_mode()
    def plans(self, texts, max_new_tokens=160):
        enc = self.tok([prompt(t) for t in texts], return_tensors='pt', padding=True).to(self.device)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        result = []
        for row in self.tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True):
            try:
                result.append(json.loads(row.strip()))
            except json.JSONDecodeError:
                result.append(None)
        return result

    def plan(self, text):
        return self.plans([text])[0]


def encode(tok, rows, max_len=192):
    data = []
    for r in rows:
        p = tok(prompt(r['text']))['input_ids']
        t = tok(target(r['plan']))['input_ids'] + [tok.eos_token_id]
        ids = (p + t)[:max_len]
        data.append((ids, len(p)))
    return data


def batch(data, pad):
    n = max(len(ids) for ids, _ in data)
    ids = torch.full((len(data), n), pad)
    labels = torch.full((len(data), n), -100)
    mask = torch.zeros((len(data), n), dtype=torch.long)
    for i, (x, p) in enumerate(data):
        ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
        labels[i, p:len(x)] = torch.tensor(x[p:])
    return ids, mask, labels


def loss_on_targets(model, ids, mask, labels):
    """Project only the plan positions through the 151k-word head: the full logits would not fit beside the
    resident Ollama model on the 8 GB GPU."""
    hidden = model.base_model.model.model(input_ids=ids, attention_mask=mask).last_hidden_state
    shift = labels[:, 1:]
    keep = shift != -100
    logits = model.base_model.model.lm_head(hidden[:, :-1][keep]).float()
    return torch.nn.functional.cross_entropy(logits, shift[keep])


def main():
    from peft import LoraConfig, get_peft_model
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('--base', default=BASE)
    ap.add_argument('--rows', type=int, default=100_000, help='training sentences sampled from the 900k train split')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--rank', type=int, default=16)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0); random.seed(0)
    with ZipFile(CORPUS) as z:
        rows = [json.loads(l) for l in z.open('train.jsonl')]
    rows = random.sample(rows, min(a.rows, len(rows)))
    tok = AutoTokenizer.from_pretrained(a.base)
    data = encode(tok, rows)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=.05, task_type='CAUSAL_LM',
                                             target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.)
    steps = math.ceil(len(data) / (a.batch * a.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 100) * .5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    (a.out / 'run.json').write_text(json.dumps({**{k: str(v) for k, v in vars(a).items()}, 'base': a.base,
                                                'trainable_params': trainable, 'optimizer_steps': steps}, indent=1))
    random.shuffle(data)
    model.train(); started = time.time(); running = 0.
    for step in range(steps):
        for micro in range(a.accum):
            chunk = data[(step * a.accum + micro) * a.batch:(step * a.accum + micro + 1) * a.batch]
            if not chunk:
                break
            ids, mask, labels = (x.cuda() for x in batch(chunk, tok.pad_token_id))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = loss_on_targets(model, ids, mask, labels) / a.accum
            loss.backward(); running += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 50 == 0 or step + 1 == steps:
            rate = (step + 1) * a.batch * a.accum / (time.time() - started)
            print(json.dumps({'step': step + 1, 'of': steps, 'loss': round(running / 50, 4), 'rows_per_s': round(rate, 1),
                              'eta_min': round((steps - step - 1) * a.batch * a.accum / rate / 60, 1),
                              'gpu_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2)}), flush=True)
            running = 0.
        if (step + 1) % 500 == 0:
            model.save_pretrained(a.out / 'adapter')
    model.save_pretrained(a.out / 'adapter')
    print('saved', a.out / 'adapter', flush=True)


if __name__ == '__main__':
    main()
