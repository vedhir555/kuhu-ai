#!/usr/bin/env python3
"""
KuhuChat voice-command dataset generator (for fine-tuning Dhee-Pravega).

Commands:
  python generate_dataset.py init              write built-in lexicons (en, hi, gu) to lexicons/
  python generate_dataset.py expand mr bn ta   ask Claude API to draft lexicons for other languages
  python generate_dataset.py prompt mr bn ...  write prompts/<lang>.txt (no API key needed)
  python generate_dataset.py import mr reply.txt   check a Claude reply and save lexicons/mr.json
  python generate_dataset.py arb               add the app's own screen names from lib/l10n/*.arb
  python generate_dataset.py gen [--per-lang 1500]   build data/train.jsonl, data/test.jsonl, data/tools.json
  python generate_dataset.py check             strict-parse every target in data/*.jsonl

Lexicons are plain JSON in lexicons/<lang>.json. Native speakers should review
every file marked "_needs_native_review": true before training.
"""
import argparse, copy, json, os, random, re, sys, hashlib, urllib.request
from datetime import datetime, timedelta

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
LEX_DIR = os.path.join(HERE, "lexicons")
OUT_DIR = os.path.join(HERE, "data")

LANGS = {
    "en": "English", "hi": "Hindi", "gu": "Gujarati", "mr": "Marathi",
    "bn": "Bengali", "pa": "Punjabi (Gurmukhi script)", "kn": "Kannada",
    "ml": "Malayalam", "ta": "Tamil", "te": "Telugu",
    "ur": "Urdu (Arabic/Nastaliq script)", "as": "Assamese", "or": "Odia",
}

SCREENS = ["diary", "wall", "gallery", "status", "business_hub", "trip",
           "banyan_map", "matrimony", "groups", "contacts", "settings",
           "reminders", "broadcast"]
CATEGORIES = ["electrician", "plumber", "doctor", "dentist", "mechanic",
              "tailor", "grocery", "restaurant", "pharmacy", "carpenter",
              "lawyer", "salon"]
DAYPARTS = ["morning", "afternoon", "evening", "night"]

TOOL_WEIGHTS = {"send_message": 0.18, "open_screen": 0.20, "set_reminder": 0.18,
                "find_business": 0.16, "start_trip": 0.04, "scan": 0.08,
                "unknown": 0.16}

# placeholders each template list must contain
REQUIRED = {
    "send_message": {"name", "text"},
    "open_screen": {"screen"},
    "set_reminder": {"day", "dp", "time"},   # plus {task} and/or {title}
    "find_business": {"category"},
    "find_business_near": {"category"},
    "start_trip": set(), "scan_qr": set(), "scan_barcode": set(),
    "scan_document": set(), "unknown": set(),
}
ALLOWED_EXTRA = {"unknown": {"name"}, "set_reminder": {"task", "title"}}

SYSTEM = ("You control the KuhuChat app by voice. Current time: {now} (IST). "
          "Call exactly one tool. If the request is not supported, call unknown.")

TOOLS = [
    {"type": "function", "function": {
        "name": "send_message",
        "description": "Send a chat message to a contact. name and text are kept exactly as the user spoke them.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"}, "text": {"type": "string"}},
            "required": ["name", "text"]}}},
    {"type": "function", "function": {
        "name": "open_screen",
        "description": "Open a screen of the app.",
        "parameters": {"type": "object", "properties": {
            "screen": {"type": "string", "enum": SCREENS}},
            "required": ["screen"]}}},
    {"type": "function", "function": {
        "name": "set_reminder",
        "description": "Set a reminder. time is 'YYYY-MM-DD HH:MM' in IST, computed from the current time.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}, "time": {"type": "string"}},
            "required": ["text", "time"]}}},
    {"type": "function", "function": {
        "name": "find_business",
        "description": "Search the business directory by category.",
        "parameters": {"type": "object", "properties": {
            "category": {"type": "string", "enum": CATEGORIES},
            "near_me": {"type": "boolean"}},
            "required": ["category", "near_me"]}}},
    {"type": "function", "function": {
        "name": "start_trip",
        "description": "Start recording a new trip.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "scan",
        "description": "Open the scanner.",
        "parameters": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["qr", "barcode", "document"]}},
            "required": ["kind"]}}},
    {"type": "function", "function": {
        "name": "unknown",
        "description": "The request is unclear or not supported by the app (for example calling, hotels, government schemes, weather, chit-chat).",
        "parameters": {"type": "object", "properties": {}}}},
]

# --------------------------------------------------------------------------
# Built-in lexicons (hand-written; review before relying on them)
# --------------------------------------------------------------------------
BUILTIN = {}

BUILTIN["en"] = {
    "lang": "en",
    "names": ["Ramesh", "Mina", "Suresh", "Kiran", "Priya", "Jitu", "Harsh", "Neeta",
              "Mahesh", "Deepak", "Kajal", "Amit", "Pooja", "Raju", "Sangeeta", "Bhavesh"],
    "fillers": ["Please ", "Hey, ", "Okay, "],
    "message_texts": ["I will be late", "I have reached", "I can't come today",
                      "dinner is ready", "let's meet tomorrow", "everything is fine",
                      "thank you", "I am on my way"],
    "screens": {
        "diary": ["diary"], "wall": ["wall"], "gallery": ["gallery"], "status": ["status"],
        "business_hub": ["business hub"], "trip": ["trip"],
        "banyan_map": ["banyan map", "family tree map"], "matrimony": ["matrimony"],
        "groups": ["groups"], "contacts": ["contacts"], "settings": ["settings"],
        "reminders": ["reminders"], "broadcast": ["broadcast", "broadcast lists"]},
    "categories": {
        "electrician": ["electrician"], "plumber": ["plumber"], "doctor": ["doctor"],
        "dentist": ["dentist"], "mechanic": ["mechanic"], "tailor": ["tailor"],
        "grocery": ["grocery store"], "restaurant": ["restaurant"],
        "pharmacy": ["medical store", "pharmacy"], "carpenter": ["carpenter"],
        "lawyer": ["lawyer"], "salon": ["salon"]},
    "daypart": {"morning": ["morning"], "afternoon": ["afternoon"],
                "evening": ["evening"], "night": ["night"]},
    "days": {"today": ["today"], "tomorrow": ["tomorrow"]},
    "time_fmt": "{h}",
    "tasks": ["take medicine", "go to the meeting", "pay the bill",
              "recharge my phone", "buy milk"],
    "templates": {
        "send_message": ["Message {name} that {text}", "Tell {name} that {text}",
                         "Send a message to {name}: {text}", "Text {name} saying {text}",
                         "Write to {name} that {text}"],
        "open_screen": ["Open {screen}", "Show me {screen}", "Go to {screen}",
                        "Take me to {screen}"],
        "set_reminder": ["Remind me {day} {dp} at {time} to {task}",
                         "Set a reminder for {day} {dp} at {time}: {task}",
                         "{day} {dp} at {time} remind me to {task}"],
        "find_business": ["Find {category}", "Search for {category}", "Look for {category}"],
        "find_business_near": ["Find {category} near me", "Show the nearest {category}",
                               "Is there any {category} nearby"],
        "start_trip": ["Start a trip", "Start trip", "Begin my trip"],
        "scan_qr": ["Scan a QR code", "Scan QR"],
        "scan_barcode": ["Scan the barcode", "Scan a barcode"],
        "scan_document": ["Scan a document", "Scan this document"],
        "unknown": ["Call {name}", "Phone {name}", "Call the police", "Phone my mother",
                    "Show government schemes", "How do I get a ration card",
                    "Book a hotel", "Find hotels in Delhi", "What is the weather today",
                    "Tell me a joke", "What is the cricket score", "How are you",
                    "I am hungry", "Play a song", "What is the time"]},
}

BUILTIN["hi"] = {
    "lang": "hi",
    "names": ["रमेश", "मीना", "सुरेश", "किरण", "प्रिया", "जीतू", "हर्ष", "नीता",
              "महेश", "दीपक", "काजल", "अमित", "पूजा", "राजू", "संगीता", "भावेश"],
    "fillers": ["कृपया ", "सुनो, ", "चलो, "],
    "message_texts": ["मैं देर से आऊँगा", "मैं पहुँच गया", "आज नहीं आ पाऊँगा",
                      "खाना तैयार है", "कल मिलते हैं", "सब ठीक है", "धन्यवाद",
                      "मैं रास्ते में हूँ"],
    "screens": {
        "diary": ["डायरी"], "wall": ["वॉल"], "gallery": ["गैलरी"], "status": ["स्टेटस"],
        "business_hub": ["बिज़नेस हब"], "trip": ["ट्रिप"], "banyan_map": ["बन्यन मैप"],
        "matrimony": ["मैट्रिमोनी", "शादी वाला सेक्शन"], "groups": ["ग्रुप्स"],
        "contacts": ["कॉन्टैक्ट्स"], "settings": ["सेटिंग्स"], "reminders": ["रिमाइंडर"],
        "broadcast": ["ब्रॉडकास्ट"]},
    "categories": {
        "electrician": ["इलेक्ट्रीशियन"], "plumber": ["प्लंबर"], "doctor": ["डॉक्टर"],
        "dentist": ["दाँतों का डॉक्टर", "डेंटिस्ट"], "mechanic": ["मैकेनिक"],
        "tailor": ["दर्जी"], "grocery": ["किराना दुकान"], "restaurant": ["रेस्टोरेंट"],
        "pharmacy": ["मेडिकल स्टोर"], "carpenter": ["बढ़ई"], "lawyer": ["वकील"],
        "salon": ["सैलून"]},
    "daypart": {"morning": ["सुबह"], "afternoon": ["दोपहर"], "evening": ["शाम"],
                "night": ["रात"]},
    "days": {"today": ["आज"], "tomorrow": ["कल"]},
    "time_fmt": "{h} बजे",
    "tasks": ["दवा लेना", "मीटिंग में जाना", "बिल भरना", "फोन रिचार्ज करना", "दूध लाना"],
    "templates": {
        "send_message": ["{name} को मैसेज भेजो कि {text}", "{name} को लिखो कि {text}",
                         "{name} को संदेश भेजो: {text}", "{name} को बता दो कि {text}"],
        "open_screen": ["{screen} खोलो", "{screen} खोल दो", "{screen} दिखाओ",
                        "मुझे {screen} पर ले चलो"],
        "set_reminder": ["मुझे {day} {dp} {time} {task} याद दिलाओ",
                         "{day} {dp} {time} के लिए रिमाइंडर लगाओ: {task}",
                         "रिमाइंडर सेट करो: {task}, {day} {dp} {time}"],
        "find_business": ["{category} ढूँढो", "{category} खोजो", "{category} ढूँढ दो"],
        "find_business_near": ["मेरे पास का {category} ढूँढो", "नज़दीकी {category} दिखाओ",
                               "आस-पास {category} कहाँ है"],
        "start_trip": ["ट्रिप शुरू करो", "यात्रा शुरू करो", "ट्रिप चालू करो"],
        "scan_qr": ["QR स्कैन करो", "क्यूआर कोड स्कैन करो"],
        "scan_barcode": ["बारकोड स्कैन करो", "बारकोड स्कैन कर दो"],
        "scan_document": ["डॉक्यूमेंट स्कैन करो", "दस्तावेज़ स्कैन करो"],
        "unknown": ["{name} को फोन करो", "{name} को कॉल लगाओ", "पुलिस को फोन करो",
                    "माँ को फोन लगाओ", "सरकारी योजनाएँ दिखाओ", "राशन कार्ड कैसे बनवाएँ",
                    "होटल बुक करो", "दिल्ली में होटल ढूँढो", "आज मौसम कैसा है",
                    "एक जोक सुनाओ", "क्रिकेट स्कोर क्या है", "आप कैसे हैं",
                    "मुझे भूख लगी है", "गाना चलाओ", "समय क्या हुआ है"]},
}

BUILTIN["gu"] = {
    "lang": "gu",
    "names": ["રમેશ", "મીના", "સુરેશ", "કિરણ", "પ્રિયા", "જીતુ", "હર્ષ", "નીતા",
              "મહેશ", "દિપક", "કાજલ", "અમિત", "પૂજા", "રાજુ", "સંગીતા", "ભાવેશ"],
    "fillers": ["કૃપા કરીને ", "સાંભળો, ", "ચાલો, "],
    "message_texts": ["હું મોડો આવીશ", "હું પહોંચી ગયો", "આજે નહીં આવી શકું",
                      "જમવાનું તૈયાર છે", "કાલે મળીએ", "બધું બરાબર છે", "આભાર",
                      "હું રસ્તામાં છું"],
    "screens": {
        "diary": ["ડાયરી"], "wall": ["વોલ"], "gallery": ["ગેલેરી"], "status": ["સ્ટેટસ"],
        "business_hub": ["બિઝનેસ હબ"], "trip": ["ટ્રિપ"], "banyan_map": ["બન્યન મેપ"],
        "matrimony": ["મેટ્રિમોની", "લગ્ન વિભાગ"], "groups": ["ગ્રુપ્સ"],
        "contacts": ["સંપર્કો"], "settings": ["સેટિંગ્સ"], "reminders": ["રિમાઇન્ડર"],
        "broadcast": ["બ્રોડકાસ્ટ"]},
    "categories": {
        "electrician": ["ઇલેક્ટ્રિશિયન"], "plumber": ["પ્લમ્બર"], "doctor": ["ડૉક્ટર"],
        "dentist": ["દાંતના ડૉક્ટર", "ડેન્ટિસ્ટ"], "mechanic": ["મિકેનિક"],
        "tailor": ["દરજી"], "grocery": ["કરિયાણાની દુકાન"], "restaurant": ["રેસ્ટોરન્ટ"],
        "pharmacy": ["મેડિકલ સ્ટોર"], "carpenter": ["સુથાર"], "lawyer": ["વકીલ"],
        "salon": ["સલૂન"]},
    "daypart": {"morning": ["સવારે"], "afternoon": ["બપોરે"], "evening": ["સાંજે"],
                "night": ["રાત્રે"]},
    "days": {"today": ["આજે"], "tomorrow": ["કાલે"]},
    "time_fmt": "{h} વાગ્યે",
    "tasks": ["દવા લેવાનું", "મીટિંગમાં જવાનું", "બિલ ભરવાનું", "ફોન રિચાર્જ કરવાનું",
              "દૂધ લાવવાનું"],
    "templates": {
        "send_message": ["{name}ને મેસેજ મોકલો કે {text}", "{name}ને લખો કે {text}",
                         "{name}ને મેસેજ કર કે {text}", "{name}ને સંદેશ મોકલો: {text}"],
        "open_screen": ["{screen} ખોલો", "{screen} ખોલ", "{screen} બતાવો",
                        "મને {screen} પર લઈ જાઓ"],
        "set_reminder": ["{day} {dp} {time} {task} યાદ અપાવો",
                         "{day} {dp} {time} માટે રિમાઇન્ડર સેટ કરો: {task}",
                         "{task} {day} {dp} {time} યાદ અપાવજો"],
        "find_business": ["{category} શોધો", "{category} શોધી આપો", "{category} શોધ"],
        "find_business_near": ["મારી નજીક {category} શોધો", "નજીકનો {category} બતાવો",
                               "નજીકમાં {category} ક્યાં છે"],
        "start_trip": ["ટ્રિપ શરૂ કરો", "ટ્રિપ ચાલુ કરો", "પ્રવાસ શરૂ કરો"],
        "scan_qr": ["QR સ્કેન કરો", "ક્યુઆર કોડ સ્કેન કરો"],
        "scan_barcode": ["બારકોડ સ્કેન કરો", "બારકોડ સ્કેન કર"],
        "scan_document": ["ડોક્યુમેન્ટ સ્કેન કરો", "દસ્તાવેજ સ્કેન કરો"],
        "unknown": ["{name}ને ફોન કરો", "{name}ને કૉલ કર", "પોલીસને ફોન કરો",
                    "મમ્મીને ફોન લગાવો", "સરકારી યોજનાઓ બતાવો",
                    "રેશનકાર્ડ કેવી રીતે બનાવવું", "હોટેલ બુક કરો",
                    "અમદાવાદમાં હોટેલ શોધો", "આજનું હવામાન કેવું છે", "એક જોક સંભળાવો",
                    "ક્રિકેટ સ્કોર શું છે", "કેમ છો", "મને ભૂખ લાગી છે", "ગીત વગાડો",
                    "સમય શું થયો"]},
}

# --------------------------------------------------------------------------
# Target format (matches what Dhee-Pravega / Gemma 4 emits) + strict parser
# --------------------------------------------------------------------------
Q = '<|"|>'


def build_target(tool, args):
    parts = []
    for k, v in args.items():
        if v is True:
            parts.append(f"{k}:true")
        elif v is False:
            parts.append(f"{k}:false")
        else:
            parts.append(f"{k}:{Q}{v}{Q}")
    return "<|tool_call>call:" + tool + "{" + ",".join(parts) + "}<tool_call|>"


_CALL_RE = re.compile(r"^<\|tool_call>call:(\w+)\{(.*)\}<tool_call\|>$", re.S)
_ARG_RE = re.compile(r'(\w+):(<\|"\|>.*?<\|"\|>|true|false)(?:,|$)', re.S)


def parse_call(s):
    """Strict parser. Returns (tool, args) or None. Use the same logic in the app."""
    m = _CALL_RE.match(s.strip())
    if not m:
        return None
    tool, body = m.group(1), m.group(2)
    args, pos = {}, 0
    while pos < len(body):
        am = _ARG_RE.match(body, pos)
        if not am:
            return None
        k, v = am.group(1), am.group(2)
        if v == "true":
            args[k] = True
        elif v == "false":
            args[k] = False
        else:
            args[k] = v[len(Q):-len(Q)]
        pos = am.end()
    return tool, args


# --------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------
HOURS = {"morning": [5, 6, 7, 8, 9, 10, 11], "afternoon": [12, 1, 2, 3],
         "evening": [4, 5, 6, 7], "night": [8, 9, 10, 11]}


def to24(dp, h):
    if dp == "morning":
        return h
    if h == 12:
        return 12
    return h + 12


def random_now(rng):
    d = datetime(2026, 12, 19) + timedelta(days=rng.randint(0, 200))
    return d.replace(hour=rng.randint(6, 22), minute=rng.randint(0, 59))


def gen_send(rng, lex):
    name, text = rng.choice(lex["names"]), rng.choice(lex["message_texts"])
    t = rng.choice(lex["templates"]["send_message"]).format(name=name, text=text)
    return t, "send_message", {"name": name, "text": text}, random_now(rng)


def gen_open(rng, lex):
    s = rng.choice(SCREENS)
    t = rng.choice(lex["templates"]["open_screen"]).format(screen=rng.choice(lex["screens"][s]))
    return t, "open_screen", {"screen": s}, random_now(rng)


def gen_reminder(rng, lex):
    dp = rng.choice(DAYPARTS)
    h = rng.choice(HOURS[dp])
    h24 = to24(dp, h)
    day = rng.choice(["today", "tomorrow"])
    d0 = datetime(2026, 12, 19) + timedelta(days=rng.randint(0, 200))
    if day == "today":
        target = d0.replace(hour=h24, minute=0)
        now = target - timedelta(minutes=rng.randint(30, 600))
        floor = target.replace(hour=0, minute=10)
        if now < floor:
            now = floor
    else:
        target = (d0 + timedelta(days=1)).replace(hour=h24, minute=0)
        now = d0.replace(hour=rng.randint(6, 22), minute=rng.randint(0, 59))
    task = rng.choice(lex["tasks"])
    say = task["say"] if isinstance(task, dict) else task
    title = task["text"] if isinstance(task, dict) else task
    t = rng.choice(lex["templates"]["set_reminder"]).format(
        day=rng.choice(lex["days"][day]), dp=rng.choice(lex["daypart"][dp]),
        time=lex["time_fmt"].format(h=h), task=say, title=title)
    return t, "set_reminder", {"text": title, "time": target.strftime("%Y-%m-%d %H:%M")}, now


def gen_find(rng, lex):
    c = rng.choice(CATEGORIES)
    near = rng.random() < 0.5
    key = "find_business_near" if near else "find_business"
    t = rng.choice(lex["templates"][key]).format(category=rng.choice(lex["categories"][c]))
    return t, "find_business", {"category": c, "near_me": near}, random_now(rng)


def gen_trip(rng, lex):
    return rng.choice(lex["templates"]["start_trip"]), "start_trip", {}, random_now(rng)


def gen_scan(rng, lex):
    k = rng.choice(["qr", "barcode", "document"])
    return rng.choice(lex["templates"]["scan_" + k]), "scan", {"kind": k}, random_now(rng)


def gen_unknown(rng, lex):
    t = rng.choice(lex["templates"]["unknown"]).format(name=rng.choice(lex["names"]))
    return t, "unknown", {}, random_now(rng)


GENS = {"send_message": gen_send, "open_screen": gen_open, "set_reminder": gen_reminder,
        "find_business": gen_find, "start_trip": gen_trip, "scan": gen_scan,
        "unknown": gen_unknown}


TOOL_KEYS = {"send_message": ["send_message"], "open_screen": ["open_screen"],
             "set_reminder": ["set_reminder"], "find_business": ["find_business", "find_business_near"],
             "start_trip": ["start_trip"], "scan": ["scan_qr", "scan_barcode", "scan_document"],
             "unknown": ["unknown"]}


def split_templates(lex):
    """Hold out the last template(s) of each list: the model never trains on those phrasings."""
    tr, un, held = copy.deepcopy(lex), copy.deepcopy(lex), set()
    for key, lst in lex["templates"].items():
        k = 3 if key == "unknown" and len(lst) >= 8 else (1 if len(lst) >= 3 else 0)
        if k:
            tr["templates"][key], un["templates"][key] = lst[:-k], lst[-k:]
            held.add(key)
    allowed = [t for t, keys in TOOL_KEYS.items() if all(x in held for x in keys)]
    return tr, un, allowed


def generate_lang(lang, lex, per_lang, only_tools=None, seed_tag=""):
    rng = random.Random(f"kuhuchat-{lang}{seed_tag}")
    tools = list(only_tools or TOOL_WEIGHTS)
    weights = [TOOL_WEIGHTS[t] for t in tools]
    rows, seen, attempts = [], set(), 0
    while len(rows) < per_lang and attempts < per_lang * 30:
        attempts += 1
        tool = rng.choices(tools, weights)[0]
        text, tname, args, now = GENS[tool](rng, lex)
        fill = lex.get("fillers") or []
        if fill and rng.random() < 0.3:
            text = rng.choice(fill) + text
        key = (text, now.strftime("%Y-%m-%d"), json.dumps(args, sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        target = build_target(tname, args)
        assert parse_call(target) == (tname, args), target
        rows.append({
            "lang": lang, "tool": tname,
            "messages": [
                {"role": "system", "content": SYSTEM.format(now=now.strftime("%Y-%m-%d %H:%M"))},
                {"role": "user", "content": text},
                {"role": "assistant", "content": target}]})
    return rows


# --------------------------------------------------------------------------
# Lexicon handling
# --------------------------------------------------------------------------
def lex_path(lang):
    return os.path.join(LEX_DIR, lang + ".json")


def save_lex(lang, lex):
    os.makedirs(LEX_DIR, exist_ok=True)
    with open(lex_path(lang), "w", encoding="utf-8") as f:
        json.dump(lex, f, ensure_ascii=False, indent=2)


def load_lex(lang):
    with open(lex_path(lang), encoding="utf-8") as f:
        return json.load(f)


def validate_lex(lex):
    """Return a list of problems. Empty list = OK."""
    errs = []
    for k in ("names", "message_texts", "tasks", "fillers"):
        if not isinstance(lex.get(k), list) or (k != "fillers" and not lex[k]):
            errs.append(f"missing/empty list: {k}")
    if "{h}" not in str(lex.get("time_fmt", "")):
        errs.append("time_fmt must contain {h}")
    for s in SCREENS:
        if not lex.get("screens", {}).get(s):
            errs.append(f"screens.{s} missing")
    for c in CATEGORIES:
        if not lex.get("categories", {}).get(c):
            errs.append(f"categories.{c} missing")
    for dp in DAYPARTS:
        if not lex.get("daypart", {}).get(dp):
            errs.append(f"daypart.{dp} missing")
    for d in ("today", "tomorrow"):
        if not lex.get("days", {}).get(d):
            errs.append(f"days.{d} missing")
    for key, need in REQUIRED.items():
        lst = lex.get("templates", {}).get(key)
        if not lst:
            errs.append(f"templates.{key} missing")
            continue
        allowed = need | ALLOWED_EXTRA.get(key, set())
        for t in lst:
            found = set(re.findall(r"\{(\w+)\}", t))
            if not need <= found and key != "unknown":
                errs.append(f"templates.{key}: '{t}' lacks {need - found}")
            if key == "set_reminder" and not (found & {"task", "title"}):
                errs.append(f"templates.{key}: '{t}' needs {{task}} or {{title}}")
            if not found <= allowed:
                errs.append(f"templates.{key}: '{t}' has unknown placeholder {found - allowed}")
    return errs


def call_claude(prompt):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("Set ANTHROPIC_API_KEY first:  $env:ANTHROPIC_API_KEY = 'sk-ant-...'")
    model = os.environ.get("KC_MODEL", "claude-sonnet-5-5")
    body = json.dumps({"model": model, "max_tokens": 12000,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=body,
        headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    return "".join(b.get("text", "") for b in d["content"])


def build_prompt(lang):
    for base in ("en", "gu"):
        if not os.path.exists(lex_path(base)):
            save_lex(base, BUILTIN[base])
    en, gu = load_lex("en"), load_lex("gu")
    prompt = f"""You are building a training lexicon for a voice-command model in {LANGS[lang]}.
The users are ordinary Indians speaking to a phone app in everyday, colloquial {LANGS[lang]},
the way people really talk (not formal textbook language). Write everything in the native script
of {LANGS[lang]} (names too). Keep app words like "QR", "business hub", "banyan map" in whatever
form people really say them (often transliterated English).

Below are two finished lexicons (English and Gujarati) so you can see the exact schema.
Produce the same JSON schema for {LANGS[lang]}, with lang = "{lang}".

Rules:
- Keep every placeholder exactly as written: {{name}} {{text}} {{screen}} {{day}} {{dp}} {{time}} {{task}} {{category}}.
- Each template list needs at least as many entries as the examples; 4-8 varied natural phrasings is better.
  Vary politeness (formal/informal imperative) and word order the way real speakers do.
- Every template in set_reminder must contain {{day}} {{dp}} {{time}} and {{task}} (the spoken phrase) or {{title}} (the clean standalone title; good after a colon). Fix grammar for case endings,
  postpositions and gender of the filled-in words as best you can.
- "tasks" is a list of objects {{"say": ..., "text": ...}}. "say" is the phrase as spoken, phrased so it fits
  grammatically inside the reminder templates. "text" is a short standalone reminder title that reads
  correctly on its own in a notification (a complete phrase, not a fragment). They may differ.
- time_fmt must contain {{h}} (the hour number as a digit), e.g. "{{h}} baje" written in native script.
- "unknown" templates are unsupported requests: phone calls (may use {{name}}), government schemes, hotels,
  weather, jokes, cricket scores, chit-chat, time, music. Use at least 12.
- Return ONLY the JSON object, no markdown fences, no commentary.

ENGLISH:
{json.dumps(en, ensure_ascii=False)}

GUJARATI:
{json.dumps(gu, ensure_ascii=False)}
"""
    return prompt


def expand(lang):
    prompt = build_prompt(lang)
    for attempt in range(3):
        txt = call_claude(prompt)
        try:
            lex = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
        except Exception as e:
            print(f"  {lang}: bad JSON ({e}), retrying")
            continue
        lex["lang"] = lang
        errs = validate_lex(lex)
        if errs:
            print(f"  {lang}: {len(errs)} problems, retrying: {errs[:3]}")
            prompt += "\n\nYour previous attempt had these problems, fix them:\n" + "\n".join(errs[:15])
            continue
        lex["_needs_native_review"] = True
        save_lex(lang, lex)
        print(f"  {lang}: saved lexicons/{lang}.json  (NEEDS NATIVE REVIEW)")
        return
    print(f"  {lang}: FAILED after 3 attempts")


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def cmd_init(_):
    for lang, lex in BUILTIN.items():
        errs = validate_lex(lex)
        if errs:
            sys.exit(f"built-in {lang} invalid: {errs}")
        save_lex(lang, lex)
        print("wrote", lex_path(lang))


def is_test(text):
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 10 == 0


def cmd_gen(a):
    if not os.path.isdir(LEX_DIR) or not os.listdir(LEX_DIR):
        cmd_init(a)
    os.makedirs(OUT_DIR, exist_ok=True)
    train, test, unseen, stats = [], [], [], {}
    for fn in sorted(os.listdir(LEX_DIR)):
        if not fn.endswith(".json"):
            continue
        lang = fn[:-5]
        lex = load_lex(lang)
        errs = validate_lex(lex)
        if errs:
            print(f"skip {lang}: {errs[:3]}")
            continue
        if a.no_unseen:
            tr_lex, un_lex, allowed = lex, None, []
        else:
            tr_lex, un_lex, allowed = split_templates(lex)
        rows = generate_lang(lang, tr_lex, a.per_lang)
        for r in rows:
            (test if is_test(r["messages"][1]["content"]) else train).append(r)
        if un_lex and allowed:
            seen_txt = {r["messages"][1]["content"] for r in rows}
            for r in generate_lang(lang, un_lex, a.unseen_n, only_tools=allowed, seed_tag="-unseen"):
                if r["messages"][1]["content"] not in seen_txt:
                    unseen.append(r)
        stats[lang] = len(rows)
    random.Random(7).shuffle(train)
    for name, rows in (("train", train), ("test", test), ("test_unseen", unseen)):
        with open(os.path.join(OUT_DIR, name + ".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "tools.json"), "w", encoding="utf-8") as f:
        json.dump(TOOLS, f, ensure_ascii=False, indent=2)
    print("languages:", stats)
    print(f"train={len(train)}  test={len(test)}  test_unseen={len(unseen)}  -> {OUT_DIR}")
    by = {}
    for r in train:
        by[r["tool"]] = by.get(r["tool"], 0) + 1
    print("train by tool:", by)


def cmd_check(_):
    bad = 0
    for name in ("train", "test", "test_unseen"):
        p = os.path.join(OUT_DIR, name + ".jsonl")
        if not os.path.exists(p):
            continue
        n = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                n += 1
                if parse_call(r["messages"][2]["content"]) is None:
                    bad += 1
                    print("BAD:", r["messages"][2]["content"])
        print(f"{name}: {n} rows checked")
    print("bad rows:", bad)


def cmd_expand(a):
    for lang in a.langs:
        if lang not in LANGS or lang in BUILTIN:
            print(f"  skip {lang}")
            continue
        print("expanding", lang, "...")
        expand(lang)


def extract_json(txt):
    return json.loads(txt[txt.index("{"): txt.rindex("}") + 1])


def cmd_prompt(a):
    """No API key needed: write one prompt file per language."""
    os.makedirs(os.path.join(HERE, "prompts"), exist_ok=True)
    for lang in a.langs:
        if lang not in LANGS or lang in BUILTIN:
            print("  skip", lang)
            continue
        path = os.path.join(HERE, "prompts", lang + ".txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(build_prompt(lang))
        print("wrote", path)


def cmd_import(a):
    """Read Claude's reply from a text file, check it, save lexicons/<lang>.json."""
    with open(a.file, encoding="utf-8-sig") as f:
        txt = f.read()
    try:
        lex = extract_json(txt)
    except Exception as e:
        sys.exit(f"Could not find a JSON object in {a.file}: {e}")
    lex["lang"] = a.lang
    errs = validate_lex(lex)
    if errs:
        print(f"{len(errs)} problems. Send these back to Claude and ask it to fix them:")
        for e in errs[:25]:
            print("  -", e)
        sys.exit(1)
    lex["_needs_native_review"] = True
    save_lex(a.lang, lex)
    print(f"saved lexicons/{a.lang}.json (NEEDS NATIVE REVIEW)")


ARB_KEYS = {"diary": "diaryTabLabel", "wall": "wall", "gallery": "gallery", "status": "status",
            "groups": "groups", "contacts": "contacts", "settings": "settings",
            "reminders": "hdrReminders", "matrimony": "matrimonyTooltip", "trip": "trips"}


def cmd_arb(a):
    """Add the app's own screen names (from lib/l10n/app_<lang>.arb) as extra spoken aliases."""
    folder = a.folder
    n_added = 0
    for fn in sorted(os.listdir(LEX_DIR)):
        if not fn.endswith(".json"):
            continue
        lang = fn[:-5]
        arb_path = os.path.join(folder, f"app_{lang}.arb")
        if not os.path.exists(arb_path):
            print("  no ARB for", lang)
            continue
        with open(arb_path, encoding="utf-8-sig") as f:
            arb = json.load(f)
        lex = load_lex(lang)
        for scr, key in ARB_KEYS.items():
            v = arb.get(key)
            if not isinstance(v, str) or "{" in v or not v.strip():
                continue
            for form in {v.strip(), v.strip().replace("\u200c", "")}:
                if form not in lex["screens"][scr]:
                    lex["screens"][scr].append(form)
                    n_added += 1
        save_lex(lang, lex)
    print("aliases added:", n_added)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init").set_defaults(fn=cmd_init)
    e = sub.add_parser("expand")
    e.add_argument("langs", nargs="+")
    e.set_defaults(fn=cmd_expand)
    ar = sub.add_parser("arb")
    ar.add_argument("--folder", default=r"C:\\Users\\hirma\\Desktop\\samaj_app_new\\lib\\l10n")
    ar.set_defaults(fn=cmd_arb)
    pr = sub.add_parser("prompt")
    pr.add_argument("langs", nargs="+")
    pr.set_defaults(fn=cmd_prompt)
    im = sub.add_parser("import")
    im.add_argument("lang")
    im.add_argument("file")
    im.set_defaults(fn=cmd_import)
    g = sub.add_parser("gen")
    g.add_argument("--per-lang", type=int, default=1500)
    g.add_argument("--unseen-n", type=int, default=80, help="unseen-phrasing test rows per language")
    g.add_argument("--no-unseen", action="store_true", help="train on every template (no unseen test)")
    g.set_defaults(fn=cmd_gen)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
