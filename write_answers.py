"""Let a model write answers and note, while it writes, how likely it was to write them.

    python write_answers.py OLD_MODEL questions.jsonl stored.jsonl --answers 4 --temperature 0.7                   the old version, once
    python write_answers.py NEW_MODEL questions.jsonl fresh.jsonl --new --tasks chosen.txt --temperature 0.7       the new version, only if reading isn't enough

One line per question:  {"task": 17, "prompt_tokens": [...]}   or   {"task": 17, "prompt": "..."}
Every answer becomes a line with the tokens, the text and the field "old" (with --new: "new"): the log-probability of the whole answer as noted while writing.
Then add "grade" (1 right, 0 wrong) with your own grader. Drawn with dice at --temperature, without top-p, top-k and repetition penalty.
Needs torch and transformers. A slow, simple program; any server that notes the log-probabilities of what it writes does the same.
"""
import argparse, json


def write(model, prompt, count, temperature, longest, stop):
    """count answers to one question: [(tokens, log-probability of the whole answer)]"""
    import torch
    ids, out, done = torch.tensor([prompt] * count, device=model.device), [[] for _ in range(count)], [False] * count; total, past = [0.] * count, None
    with torch.no_grad():
        for _ in range(longest):
            o = model(ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True); past = o.past_key_values
            logp = torch.log_softmax(o.logits[:, -1].float() / temperature, -1); word = torch.multinomial(logp.exp(), 1)
            for i in range(count):
                if not done[i]: out[i].append(int(word[i])); total[i] += float(logp[i, word[i]]); done[i] = int(word[i]) in stop
            if all(done): break
            ids = torch.cat((ids, word), 1)
    return list(zip(out, total))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Let a model write answers and note their log-probabilities."); p.add_argument("model"); p.add_argument("questions"); p.add_argument("answers_file")
    p.add_argument("--temperature", type=float, required=True); p.add_argument("--answers", type=int, default=1); p.add_argument("--longest", type=int, default=256); p.add_argument("--new", action="store_true", help="the new version writes")
    p.add_argument("--tasks", help="only these tasks: the list that read_dont_rerun.py --choose prints")
    p.add_argument("--dtype", default="auto"); p.add_argument("--device", default="cpu"); p.add_argument("--seed", type=int, default=0); a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed); model = AutoModelForCausalLM.from_pretrained(a.model, dtype=a.dtype).to(a.device).eval(); words = AutoTokenizer.from_pretrained(a.model); e = model.generation_config.eos_token_id; stop = set(e if isinstance(e, list) else [e]); n = 0
    only = {json.loads(x) for x in open(a.tasks, encoding="utf-8") if x.strip()} if a.tasks else None
    with open(a.answers_file, "w", encoding="utf-8") as f:
        for q in (json.loads(x) for x in open(a.questions, encoding="utf-8") if x.strip()):
            if only is not None and q["task"] not in only: continue
            prompt = q.get("prompt_tokens") or words(q["prompt"], add_special_tokens=False)["input_ids"]
            for tokens, logp in write(model, prompt, a.answers, a.temperature, a.longest, stop):
                f.write(json.dumps({"task": q["task"], "prompt_tokens": prompt, "answer_tokens": tokens, "text": words.decode(tokens, skip_special_tokens=True), "new" if a.new else "old": round(logp, 6)}) + "\n"); n += 1
    print(f"{n} answers written, field '{'new' if a.new else 'old'}' noted while writing. Now add the grades.")
