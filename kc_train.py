#!/usr/bin/env python3
"""
kc_train.py - QLoRA fine-tune, evaluate, chat and merge for the KuhuChat voice-command model.
One file, built for a 12 GB RTX 2060 (Turing: fp16, no bf16, no flash-attn).

  python kc_train.py check                 no GPU: render prompts, verify special tokens, lengths
  python kc_train.py train --max-steps 6   speed + VRAM test (a few steps, nothing saved)
  python kc_train.py train                 full training (default 2 epochs), saves out/adapter_best
  python kc_train.py eval                  strict score on data/test.jsonl + real_tests.tsv
  python kc_train.py chat                  type a sentence, see the parsed tool call
  python kc_train.py merge                 merge adapter into full weights (needs ~12 GB free RAM)

Default base model is google/gemma-4-E2B-it. dheeyantra/dhee-pravega is RESEARCH-ONLY
(non-commercial): use it for experiments only, never for anything you ship.
"""
import argparse, json, math, os, random, sys, time
from collections import defaultdict
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from generate_dataset import parse_call, SYSTEM  # noqa: E402

import torch  # noqa: E402

DEFAULT_MODEL = "google/gemma-4-E2B-it"
END = "<turn|>"
LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
SKIP = ("vision", "audio", "embed", "lm_head", "multi_modal", "per_layer")

REAL_DEFAULT = """\
રમેશને ફોન કરો\tunknown
મીનાને મેસેજ મોકલો કે હું મોડો આવીશ\tsend_message|name=મીના
બિઝનેસ હબ ખોલો\topen_screen|screen=business_hub
સાંજે 6 વાગ્યે દવા લેવાનું યાદ અપાવો\tset_reminder
મારી નજીક ઇલેક્ટ્રિશિયન શોધો\tfind_business|category=electrician|near_me=true
સરકારી યોજનાઓ બતાવો\tunknown
રમેશ ને કૉલ કર\tunknown
ડાયરી ખોલ\topen_screen|screen=diary
કાલે સવારે 7 વાગ્યે મીટિંગ રિમાઇન્ડર મૂક\tset_reminder
ડૉક્ટર શોધી આપો\tfind_business|category=doctor
"""


# ------------------------------------------------------------------ helpers
def log(*a):
    print(*a, flush=True)


def pick_dtype(arg):
    if arg == "fp16":
        return torch.float16
    if arg == "bf16":
        return torch.bfloat16
    try:
        ok = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        ok = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if ok else torch.float16


def load_rows(path, langs=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if langs and r["lang"] not in langs:
                continue
            rows.append(r)
    return rows


def render_prompt(tok, system, user):
    """The ONE place prompts are built. Training, eval, chat and your server must all match this."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        msgs = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in msgs]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode_row(tok, r, max_len):
    p = render_prompt(tok, r["messages"][0]["content"], r["messages"][1]["content"])
    c = r["messages"][2]["content"] + END
    pi = tok(p, add_special_tokens=False)["input_ids"]
    ci = tok(c, add_special_tokens=False)["input_ids"]
    if len(pi) + len(ci) > max_len:
        return None
    return pi + ci, [-100] * len(pi) + ci


def make_batches(items, bs, rng):
    idx = list(range(len(items)))
    rng.shuffle(idx)
    chunk, batches = bs * 64, []
    for i in range(0, len(idx), chunk):
        grp = sorted(idx[i:i + chunk], key=lambda j: len(items[j][0]))
        batches += [grp[k:k + bs] for k in range(0, len(grp), bs)]
    rng.shuffle(batches)
    return batches


def collate(items, ids, pad_id, device):
    L = max(len(items[i][0]) for i in ids)
    x = torch.full((len(ids), L), pad_id, dtype=torch.long)
    y = torch.full((len(ids), L), -100, dtype=torch.long)
    m = torch.zeros((len(ids), L), dtype=torch.long)
    for k, i in enumerate(ids):
        a, b = items[i]
        x[k, :len(a)] = torch.tensor(a)
        y[k, :len(b)] = torch.tensor(b)
        m[k, :len(a)] = 1
    return x.to(device), y.to(device), m.to(device)


def forward_logits(model, x, m, st):
    kw = {}
    if st.get("tti"):
        kw["token_type_ids"] = torch.zeros_like(x)
    if st.get("mmtti"):
        kw["mm_token_type_ids"] = torch.zeros_like(x)
    try:
        return model(input_ids=x, attention_mask=m, use_cache=False, **kw).logits
    except (ValueError, TypeError, RuntimeError) as e:
        s = str(e)
        if "mm_token_type_ids" in s and not st.get("mmtti"):
            st["mmtti"] = True
            return forward_logits(model, x, m, st)
        if "token_type_ids" in s and not st.get("tti"):
            st["tti"] = True
            return forward_logits(model, x, m, st)
        raise


def lm_loss(logits, labels):
    lg, lb = logits[:, :-1, :], labels[:, 1:]
    sel = lb != -100
    return torch.nn.functional.cross_entropy(lg[sel].float(), lb[sel])


def load_base(model_id, dtype):
    import transformers
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    last = None
    for name in ("AutoModelForCausalLM", "AutoModelForMultimodalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        for key in ("dtype", "torch_dtype"):
            try:
                m = cls.from_pretrained(model_id, quantization_config=bnb,
                                        device_map={"": 0}, **{key: dtype})
                log(f"loaded {model_id} with {name}")
                return m
            except TypeError as e:
                last = e
            except Exception as e:
                last = e
                log(f"  {name} failed: {str(e)[:300]}")
                break
    raise last


def lora_targets(model):
    names = []
    for n, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and n.split(".")[-1] in LEAVES \
                and not any(s in n for s in SKIP):
            names.append(n)
    lm = [n for n in names if "language_model" in n]
    return sorted(lm or names)


def attach_lora(model, a, adapter=None, trainable=True):
    from peft import LoraConfig, get_peft_model, PeftModel
    if adapter:
        return PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    names = lora_targets(model)
    if not names:
        sys.exit("No LoRA target layers found (unexpected layer names). Paste this error to Claude.")
    log(f"LoRA on {len(names)} layers, r={a.r}")
    cfg = LoraConfig(r=a.r, lora_alpha=a.r * 2, lora_dropout=0.05, target_modules=names,
                     bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def eos_ids(tok):
    ids = []
    for t in (END, tok.eos_token):
        if t:
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i not in ids:
                ids.append(i)
    return ids


# ------------------------------------------------------------------ scoring
def score_one(pred_text, gold_text):
    p, g = parse_call(pred_text or ""), parse_call(gold_text)
    return {"parsed": p is not None, "tool": p is not None and p[0] == g[0],
            "exact": p is not None and p == g}


def summarize(results, title):
    n = len(results)
    if not n:
        return {}
    f = lambda k: sum(r[k] for r in results) / n  # noqa: E731
    summ = {"n": n, "parsed": f("parsed"), "tool": f("tool"), "exact": f("exact")}
    log(f"\n=== {title}: {n} examples ===")
    log(f"valid format : {f('parsed'):.1%}")
    log(f"right tool   : {f('tool'):.1%}")
    log(f"exact match  : {f('exact'):.1%}   (tool AND every value)")
    for key in ("lang", "gold_tool"):
        by = defaultdict(list)
        for r in results:
            by[r[key]].append(r["exact"])
        log(f"-- exact by {key}: " + "  ".join(f"{k}={sum(v)/len(v):.0%}({len(v)})" for k, v in sorted(by.items())))
    bad = [r for r in results if not r["exact"]][:12]
    if bad:
        log("-- first mistakes:")
        for r in bad:
            log(f"  [{r['lang']}] {r['text']}\n     want: {r['gold']}\n     got : {r['pred']}")
    return summ


def _manual_decode(model, tok, rows_ids, max_new=64):
    """Greedy decoding with plain forward passes (the same code path training used, no cache,
    no generate()). All rows have the same length, so no padding is needed. Slower but safe."""
    ids_eos = set(eos_ids(tok))
    x = torch.tensor(rows_ids, device=model.device)
    n = x.shape[0]
    done = [False] * n
    gen = [[] for _ in range(n)]
    for _ in range(max_new):
        m = torch.ones_like(x)
        kw = {"token_type_ids": torch.zeros_like(x)}
        try:
            o = model(input_ids=x, attention_mask=m, use_cache=False, **kw)
        except (ValueError, TypeError):
            o = model(input_ids=x, attention_mask=m, use_cache=False)
        nxt = o.logits[:, -1, :].float().argmax(-1)
        for j in range(n):
            if not done[j]:
                t = int(nxt[j])
                if t in ids_eos:
                    done[j] = True
                else:
                    gen[j].append(t)
        if all(done):
            break
        x = torch.cat([x, nxt.view(-1, 1)], dim=1)
    return [tok.decode(g, skip_special_tokens=False).replace("<pad>", "").split(END)[0].strip() for g in gen]


@torch.no_grad()
def generate_texts(model, tok, prompts, bs=8, max_new=96):
    """Batches only prompts with IDENTICAL token length, so no padding is ever used.
    If normal generate() returns empty text (seen with fp16 + Gemma), it falls back to
    _manual_decode, which uses the same forward pass as training."""
    model.eval()
    ids_eos = eos_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    buckets = defaultdict(list)
    for i, e in enumerate(enc):
        buckets[len(e)].append(i)
    out, st = [""] * len(prompts), {"tti": False, "manual": False, "seen": 0, "empty": 0}
    for L, idxs in buckets.items():
        for k in range(0, len(idxs), bs):
            chunk = idxs[k:k + bs]
            if not st["manual"]:
                x = torch.tensor([enc[i] for i in chunk], device=model.device)
                m = torch.ones_like(x)

                def run():
                    kw = {"token_type_ids": torch.zeros_like(x)} if st["tti"] else {}
                    return model.generate(input_ids=x, attention_mask=m, **kw, max_new_tokens=max_new,
                                          do_sample=False, eos_token_id=ids_eos, pad_token_id=pad)
                try:
                    gen = run()
                except (ValueError, TypeError) as e:
                    if "token_type_ids" in str(e) and not st["tti"]:
                        st["tti"] = True
                        gen = run()
                    else:
                        raise
                for row, i in zip(gen, chunk):
                    t = tok.decode(row[L:], skip_special_tokens=False)
                    out[i] = t.split(END)[0].replace("<pad>", "").strip()
                    st["seen"] += 1
                    st["empty"] += (out[i] == "")
                if st["seen"] >= 8 and st["empty"] >= 0.8 * st["seen"]:
                    log("generate() returns empty text on this GPU/precision -> switching to safe decoding (slower)")
                    st["manual"] = True
            todo = [i for i in chunk if out[i] == ""]
            if todo:
                sub = _manual_decode(model, tok, [enc[i] for i in todo][:], max_new=64) if len(todo) <= 4 else None
                if sub is None:
                    sub = []
                    for q in range(0, len(todo), 4):
                        sub += _manual_decode(model, tok, [enc[i] for i in todo[q:q + 4]], max_new=64)
                for i, t in zip(todo, sub):
                    out[i] = t
    return out


def score_rows(model, tok, rows, title):
    prompts = [render_prompt(tok, r["messages"][0]["content"], r["messages"][1]["content"]) for r in rows]
    t0 = time.time()
    preds = generate_texts(model, tok, prompts)
    dt = time.time() - t0
    empty = sum(1 for p in preds if not p)
    if empty:
        log(f"WARNING: {empty}/{len(preds)} outputs are EMPTY - that is a generation problem, not model quality")
    res = []
    for r, p in zip(rows, preds):
        s = score_one(p, r["messages"][2]["content"])
        s.update(lang=r["lang"], gold_tool=r["tool"], text=r["messages"][1]["content"],
                 gold=r["messages"][2]["content"], pred=p)
        res.append(s)
    summ = summarize(res, title)
    summ["ms"] = dt / max(1, len(rows)) * 1000
    log(f"speed: {summ['ms']:.0f} ms per example (batched, 4-bit, this GPU)")
    return summ


def run_eval(model, tok, a):
    model.eval()
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    now = "2026-12-19 10:00"
    langs = set(a.langs.split(",")) if a.langs else None
    report = {"model": a.model}
    rows = load_rows(os.path.join(a.data, "test.jsonl"), langs)
    rows = random.Random(1).sample(rows, min(a.n, len(rows)))
    report["heldout"] = score_rows(model, tok, rows, "held-out test (new names/times, same phrasings as training)")
    up = os.path.join(a.data, "test_unseen.jsonl")
    if os.path.exists(up):
        rows = load_rows(up, langs)
        if rows:
            rows = random.Random(2).sample(rows, min(a.n, len(rows)))
            report["unseen"] = score_rows(model, tok, rows, "UNSEEN PHRASINGS (templates never trained on)")

    real = os.path.join(HERE, "real_tests.tsv")
    if not os.path.exists(real):
        with open(real, "w", encoding="utf-8") as f:
            f.write(REAL_DEFAULT)
        log("wrote real_tests.tsv (add your own real phrases: text<TAB>tool|key=value)")
    items = []
    with open(real, encoding="utf-8-sig") as f:
        for line in f:
            if "\t" in line.strip("\n") and line.strip():
                t, e = line.rstrip("\n").split("\t", 1)
                items.append((t.strip(), e.strip()))
    if items:
        sysm = SYSTEM.format(now=now)
        preds = generate_texts(model, tok, [render_prompt(tok, sysm, t) for t, _ in items])
        log("\n=== real_tests.tsv (your own phrases; the honest test) ===")
        ok = 0
        for (t, e), p in zip(items, preds):
            parts = e.split("|")
            c = parse_call(p)
            good = c is not None and c[0] == parts[0]
            for kv in parts[1:]:
                k, v = kv.split("=", 1)
                good = good and c is not None and str(c[1].get(k)).lower() == v.lower()
            ok += good
            log(f"{'OK ' if good else 'BAD'} {t}\n      want {e}\n      got  {p}")
        log(f"real-phrase score: {ok}/{len(items)}")
        report["real"] = {"ok": ok, "n": len(items)}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "eval.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    log(f"\nsaved {os.path.join(a.out, 'eval.json')}")


# ------------------------------------------------------------------ commands
def cmd_check(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = load_rows(os.path.join(a.data, "train.jsonl"))
    r = rows[0]
    p = render_prompt(tok, r["messages"][0]["content"], r["messages"][1]["content"])
    log("---- rendered prompt (this exact text is what the model sees) ----")
    log(p)
    log("---- target ----")
    log(r["messages"][2]["content"] + END)
    ids = tok(p, add_special_tokens=False)["input_ids"]
    log(f"\nfirst token ids: {ids[:6]}   bos id: {tok.bos_token_id}   (bos must appear ONCE)")
    tgt = r["messages"][2]["content"] + END
    tid = tok(tgt, add_special_tokens=False)["input_ids"]
    back = tok.decode(tid, skip_special_tokens=False)
    log(f"special-token round trip OK: {back == tgt}")
    if back != tgt:
        log("  want:", tgt, "\n  got :", back)
    for s in ("<|tool_call>", "<tool_call|>", '<|"|>', END):
        log(f"  '{s}' -> {tok(s, add_special_tokens=False)['input_ids']}")
    lens = [len(tok(render_prompt(tok, x['messages'][0]['content'], x['messages'][1]['content']),
                    add_special_tokens=False)['input_ids']) +
            len(tok(x['messages'][2]['content'] + END, add_special_tokens=False)['input_ids'])
            for x in random.Random(0).sample(rows, min(400, len(rows)))]
    log(f"token length over {len(lens)} samples: mean {sum(lens)/len(lens):.0f}, max {max(lens)}; "
        f"over --max-len {a.max_len}: {sum(l > a.max_len for l in lens)}")
    if "dhee-pravega" in a.model.lower():
        log("\nWARNING: dhee-pravega is research-only / non-commercial. Experiments only.")


def cmd_train(a):
    from transformers import AutoTokenizer
    if "dhee-pravega" in a.model.lower():
        log("WARNING: dhee-pravega is research-only / non-commercial. Do not ship a model made from it.")
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found in this Python environment.")
    dtype = pick_dtype(a.dtype)
    log(f"GPU: {torch.cuda.get_device_name(0)}  compute dtype: {dtype}")
    tok = AutoTokenizer.from_pretrained(a.model)
    langs = set(a.langs.split(",")) if a.langs else None
    train_rows = load_rows(os.path.join(a.data, "train.jsonl"), langs)
    val_rows = load_rows(os.path.join(a.data, "test.jsonl"), langs)
    if a.limit and a.limit < len(train_rows):
        train_rows = random.Random(5).sample(train_rows, a.limit)
        log(f"using a random subset of {a.limit} training examples")
    rng = random.Random(42)
    rng.shuffle(val_rows)
    enc = [e for e in (encode_row(tok, r, a.max_len) for r in train_rows) if e]
    val = [e for e in (encode_row(tok, r, a.max_len) for r in val_rows[:a.val_n]) if e]
    log(f"train examples {len(enc)} (skipped {len(train_rows) - len(enc)} too long), val {len(val)}")

    model = load_base(a.model, dtype)
    model.config.use_cache = False
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        model.gradient_checkpointing_enable()
    try:
        model.enable_input_require_grads()
    except Exception:
        pass
    model = attach_lora(model, a, a.init_adapter)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        if p.dtype != torch.float32:
            p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    steps_per_epoch = math.ceil(math.ceil(len(enc) / a.bs) / a.ga)
    total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(0.03 * total))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        pr = (s - warm) / max(1, total - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * pr)))

    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    st = {}
    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)

    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            for ids in make_batches(val, a.bs, random.Random(0)):
                x, y, m = collate(val, ids, pad, dev)
                tot += lm_loss(forward_logits(model, x, m, st), y).item()
                n += 1
        model.train()
        return tot / max(1, n)

    model.train()
    # sanity: a random-looking initial loss means the weights did not load properly
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        ids = make_batches(enc, a.bs, random.Random(1))[0]
        x, y, m = collate(enc, ids, pad, dev)
        l0 = lm_loss(forward_logits(model, x, m, st), y).item()
    log(f"initial loss {l0:.2f}  (base model on this task is usually 1-5; >9 means weights failed to load)")
    if l0 > 9:
        log("WARNING: loss looks random. Stop and send me the load log above.")

    step, micro, run_loss, run_n, bad = 0, 0, 0.0, 0, 0
    best, t0 = 1e9, time.time()
    torch.cuda.reset_peak_memory_stats()
    done = False
    for ep in range(a.epochs):
        for ids in make_batches(enc, a.bs, random.Random(ep + 100)):
            x, y, m = collate(enc, ids, pad, dev)
            with torch.autocast("cuda", dtype=dtype):
                loss = lm_loss(forward_logits(model, x, m, st), y)
            if not torch.isfinite(loss):
                bad += 1
                opt.zero_grad(set_to_none=True)
                micro = 0
                if bad >= 5:
                    sys.exit("Loss is NaN/inf repeatedly (fp16 overflow). Try: --lr 1e-4 --bs 2, "
                             "or tell me and I will switch the norm layers to fp32.")
                continue
            scaler.scale(loss / a.ga).backward()
            run_loss += loss.item()
            run_n += 1
            micro += 1
            if micro % a.ga:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == 1:
                el = time.time() - t0
                eta = el / step * (total - step)
                log(f"step {step}/{total} ep {ep + 1} loss {run_loss / max(1, run_n):.3f} lr {lr_at(step):.1e} "
                    f"{el / step:.1f}s/step ETA {eta / 60:.0f} min VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
                run_loss, run_n = 0.0, 0
            if not a.max_steps and (step % a.eval_every == 0 or step == total):
                vl = val_loss()
                log(f"   >> val loss {vl:.4f}")
                model.save_pretrained(os.path.join(out_dir, "adapter"))
                if vl < best:
                    best = vl
                    model.save_pretrained(os.path.join(out_dir, "adapter_best"))
                    log("   >> saved adapter_best")
            if step >= total:
                done = True
                break
        if done:
            break
    if a.max_steps:
        log(f"\nSpeed test done. Full run would take about {(time.time() - t0) / step * steps_per_epoch * a.epochs / 60:.0f} min "
            f"({a.epochs} epochs). Peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB.")
        return
    log(f"\ntraining finished (best adapter on disk: {a.out}/adapter_best). Evaluating final weights ...")
    if not a.no_eval:
        run_eval(model, tok, a)


def load_for_inference(a):
    from transformers import AutoTokenizer
    dtype = pick_dtype(a.dtype)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = load_base(a.model, dtype)
    ad = a.adapter or os.path.join(a.out, "adapter_best")
    if not os.path.isdir(ad):
        ad = os.path.join(a.out, "adapter")
    log("adapter:", ad)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ad)
    model.config.use_cache = True
    return model, tok


def cmd_eval(a):
    model, tok = load_for_inference(a)
    run_eval(model, tok, a)


def cmd_chat(a):
    model, tok = load_for_inference(a)
    model.eval()
    log("Type a command in any language (empty line to quit).")
    while True:
        try:
            t = input("\nYOU: ").strip()
        except EOFError:
            break
        if not t:
            break
        sysm = SYSTEM.format(now=datetime.now().strftime("%Y-%m-%d %H:%M"))
        t0 = time.time()
        p = generate_texts(model, tok, [render_prompt(tok, sysm, t)], bs=1)[0]
        log(f"MODEL: {p}\nPARSED: {parse_call(p)}   ({(time.time() - t0) * 1000:.0f} ms)")


def cmd_merge(a):
    from transformers import AutoTokenizer
    from peft import PeftModel
    import transformers
    tok = AutoTokenizer.from_pretrained(a.model)
    cls = getattr(transformers, "AutoModelForCausalLM")
    base = cls.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={"": "cpu"})
    ad = a.adapter or os.path.join(a.out, "adapter_best")
    model = PeftModel.from_pretrained(base, ad).merge_and_unload()
    dest = os.path.join(a.out, "merged")
    model.save_pretrained(dest, safe_serialization=True)
    tok.save_pretrained(dest)
    log("merged model saved to", dest, "(serve this folder with vLLM / SGLang)")


def cmd_compare(a):
    runs = []
    for d in a.dirs:
        pth = os.path.join(d, "eval.json")
        if os.path.exists(pth):
            with open(pth, encoding="utf-8") as f:
                runs.append((os.path.basename(os.path.normpath(d)), json.load(f)))
        else:
            log("missing", pth)
    if not runs:
        return
    def g(r, sec, key, pct=True):
        v = r.get(sec, {}).get(key)
        if v is None:
            return "-"
        return f"{v:.1%}" if pct else f"{v:.0f}"
    rows = [("exact, same phrasings", "heldout", "exact", True),
            ("exact, UNSEEN phrasings", "unseen", "exact", True),
            ("right tool, UNSEEN", "unseen", "tool", True),
            ("valid format, UNSEEN", "unseen", "parsed", True),
            ("ms / example", "heldout", "ms", False)]
    w = max(len(n) for n, _ in runs) + 2
    log("\n" + "".ljust(26) + "".join(n.ljust(w) for n, _ in runs))
    for label, sec, key, pct in rows:
        log(label.ljust(26) + "".join(g(r, sec, key, pct).ljust(w) for _, r in runs))
    log("your real phrases".ljust(26) + "".join(
        (f"{r['real']['ok']}/{r['real']['n']}" if "real" in r else "-").ljust(w) for _, r in runs))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("check", cmd_check), ("train", cmd_train), ("eval", cmd_eval),
                     ("chat", cmd_chat), ("merge", cmd_merge)):
        s = sub.add_parser(name)
        s.add_argument("--model", default=DEFAULT_MODEL)
        s.add_argument("--data", default=os.path.join(HERE, "data"))
        s.add_argument("--out", default=os.path.join(HERE, "out"))
        s.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16"])
        s.add_argument("--langs", default="", help="e.g. gu,hi (default: all)")
        s.add_argument("--max-len", type=int, default=192)
        s.add_argument("--adapter", default="")
        s.add_argument("--n", type=int, default=300, help="eval examples")
        s.add_argument("--r", type=int, default=16)
        s.add_argument("--bs", type=int, default=4)
        s.add_argument("--ga", type=int, default=8)
        s.add_argument("--lr", type=float, default=2e-4)
        s.add_argument("--epochs", type=int, default=2)
        s.add_argument("--max-steps", type=int, default=0)
        s.add_argument("--eval-every", type=int, default=100)
        s.add_argument("--val-n", type=int, default=128)
        s.add_argument("--init-adapter", default="")
        s.add_argument("--no-eval", action="store_true")
        s.add_argument("--limit", type=int, default=0, help="train on a random subset of N examples")
        s.set_defaults(fn=fn)
    c = sub.add_parser("compare")
    c.add_argument("dirs", nargs="+")
    c.set_defaults(fn=cmd_compare)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
