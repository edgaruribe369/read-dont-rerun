"""Let a model read answers that somebody else wrote: adds the log-probability of every answer to the file.

    python read_answers.py NEW_MODEL stored.jsonl --temperature 0.7            the new version reads answers of the old one: field "new"
    python read_answers.py OLD_MODEL fresh.jsonl --temperature 0.7 --fresh     the old version reads answers of the new one: field "old"

One line per answer:  {"task": 17, "grade": 1, "prompt_tokens": [...], "answer_tokens": [...], "old": -12.31}
The number of the version that WROTE the answer must be noted while it writes (write_answers.py does it, and so can any server). Don't let it read its own answers
again to get that number: small differences between writing and reading would then make every ratio too large on average, and the new version would look better than it is.
The tokens are exactly those that went in and came out, with the stop token at the end (if the answer wasn't cut off).
--temperature must be the temperature of the writing, without top-p, top-k and repetition penalty. Needs torch and transformers.

A changed prompt is a changed version, too. Give the reader its own prompts (one line per question, as for write_answers.py):
    python read_answers.py MODEL stored.jsonl --temperature 0.7 --questions new_questions.jsonl
    python read_answers.py MODEL fresh.jsonl --temperature 0.7 --fresh --questions old_questions.jsonl
"""
import argparse, json, os


def read(model, prompt, answer, temperature):
    """log-probability of every token of the answer"""
    import torch
    with torch.no_grad():
        logits = model(torch.tensor([prompt + answer], device=model.device)).logits[0, len(prompt) - 1:-1].float() / temperature
        return torch.log_softmax(logits, -1).gather(-1, torch.tensor(answer, device=model.device)[:, None])[:, 0].cpu().double()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Let a model read answers that another version wrote."); p.add_argument("model"); p.add_argument("answers"); p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--fresh", action="store_true", help="the file holds answers of the NEW version, and the old version reads them"); p.add_argument("--questions", help="the prompts of the version that reads, if they differ from those of the writer"); p.add_argument("--dtype", default="auto"); p.add_argument("--device", default="cpu"); a = p.parse_args()
    field, noted = ("old", "new") if a.fresh else ("new", "old"); lines = [json.loads(x) for x in open(a.answers, encoding="utf-8") if x.strip()]
    if any(noted not in x for x in lines): raise SystemExit(f"Every answer needs the field '{noted}', noted by the version that wrote it, while it wrote. See the text at the top of this program.")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    own = None
    if a.questions:
        words = AutoTokenizer.from_pretrained(a.model); own = {q["task"]: q.get("prompt_tokens") or words(q["prompt"], add_special_tokens=False)["input_ids"] for q in (json.loads(x) for x in open(a.questions, encoding="utf-8") if x.strip())}
        if missing := {x["task"] for x in lines} - set(own): raise SystemExit(f"{a.questions} has no prompt for {len(missing)} of the tasks, for example {next(iter(missing))!r}")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=a.dtype).to(a.device).eval()
    for x in lines: x[field] = round(float(read(model, own[x["task"]] if own else x["prompt_tokens"], x["answer_tokens"], a.temperature).sum()), 6)
    with open(a.answers + ".tmp", "w", encoding="utf-8") as f: f.writelines(json.dumps(x) + "\n" for x in lines)
    os.replace(a.answers + ".tmp", a.answers); print(f"{len(lines)} answers read, field '{field}' written")
