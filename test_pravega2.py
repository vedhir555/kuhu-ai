import time, datetime, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "dheeyantra/dhee-pravega"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
)

print("Loading model...")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, device_map="auto"
)
print("Loaded.\n")

def fn(name, desc, props, req):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": req}}}

S = {"type": "string"}
tools = [
    fn("call", "Call a contact by name", {"name": S}, ["name"]),
    fn("send_message", "Send a chat message to a contact",
       {"name": S, "text": S}, ["name", "text"]),
    fn("open_screen", "Open an app screen: business_hub, diary, schemes, home",
       {"screen": S}, ["screen"]),
    fn("set_reminder", "Set a reminder. time format: YYYY-MM-DD HH:MM",
       {"text": S, "time": S}, ["text", "time"]),
    fn("find_business", "Find nearby business by category",
       {"category": S}, ["category"]),
]

now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
system = (
    f"Current date and time: {now}. "
    "Make exactly ONE tool call that matches the user's request. "
    "Never call extra tools. Never invent names."
)

commands = [
    "રમેશને ફોન કરો",
    "મીનાને મેસેજ મોકલો કે હું મોડો આવીશ",
    "બિઝનેસ હબ ખોલો",
    "સાંજે 6 વાગ્યે દવા લેવાનું યાદ અપાવો",
    "મારી નજીક ઇલેક્ટ્રિશિયન શોધો",
    "સરકારી યોજનાઓ બતાવો",
    "રમેશ ને કૉલ કર",
    "ડાયરી ખોલ",
    "કાલે સવારે 7 વાગ્યે મીટિંગ રિમાઇન્ડર મૂક",
    "ડૉક્ટર શોધી આપો",
]

# warm-up so the first timing is fair
def run(c):
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": c}]
    text = tok.apply_chat_template(
        msgs, tools=tools, add_generation_prompt=True, tokenize=False
    )
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    t = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=60, do_sample=False,
            stop_strings=["<tool_call|>"], tokenizer=tok,
        )
    ms = int((time.time() - t) * 1000)
    reply = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    return reply.strip(), ms

run("ડાયરી ખોલ")

for c in commands:
    reply, ms = run(c)
    print("YOU:", c)
    print("MODEL:", reply)
    print(f"time: {ms} ms\n")
