#!/usr/bin/env python3
"""
KuhuChat toolbox dataset generator (stage 1). Sits next to generate_dataset.py and does not change it.
Writes to data_tb/ so your working data/ folder is untouched.

  python gen_toolbox.py gen [--per-lang 1500]     build data_tb/train|test|test_unseen.jsonl + tools.json
  python gen_toolbox.py check                     strict-parse every target, script-leak check
  python gen_toolbox.py sample en                 print a few rows per tool (to eyeball)
  python gen_toolbox.py prompt mr                 write prompts/tb_mr.txt (paste into Claude, no API key)
  python gen_toolbox.py import mr reply.txt       check Claude's reply, save lexicons/tb_mr.json

Train:   python kc_train.py train --model google/gemma-4-E2B-it --data data_tb --out out_gemma_tb

What changed vs the 7-tool set:
  * set_reminder no longer carries a calendar date. It returns day (today|tomorrow) and time (HH:MM);
    the APP works out the real date. This removes the "2027-02-29" kind of mistake.
  * ~45 different unsupported requests (music, bank, alarm, delete account...) -> unknown.
  * New tools: open_tool (37 toolbox tools), torch, interest, unit_convert, photo_resize, gst.
  * Spoken lakh/crore/thousand come out as a separate `scale` value; the APP multiplies.
Native speakers must review every lexicon before real training.
"""
import argparse, hashlib, json, os, random, re, sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_dataset as G  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

OUT = os.path.join(HERE, "data_tb")

# ---- the 37 toolbox tools that open_tool can open (torch, qr_scanner, doc_scanner have their own tools) ----
OPEN_IDS = ["calculator", "interest", "unit_converter", "area_volume", "metal_weight", "material_estimator",
            "compass", "sound_meter", "vibration", "speed_trip", "light_meter", "electrical", "civil", "hvac",
            "refrigeration", "flow_sizing", "mechanical", "photonics", "cctv_planner", "bill_maker",
            "quote_maker", "ledger", "service_report", "notebook", "qr_generator", "pdf_tools", "pdf_split",
            "pdf_organize", "pdf_crop", "pdf_watermark", "sign_pdf", "image_pdf", "html_pdf", "print_sheet",
            "photo_resize", "photo_editor", "face_editor"]
PRESETS = ["passport", "exam", "signature", "square"]
KB = [20, 50, 100, 200, 500]
UNIT_CATS = {"area": ["guntha", "sqft", "acre"], "weight": ["kg", "quintal", "gram"],
             "length": ["metre", "feet", "km", "mile"], "temp": ["celsius", "fahrenheit"]}
UNIT_IDS = [u for v in UNIT_CATS.values() for u in v] + ["litre"]
SCALES = ["lakh", "crore", "thousand"]

TB = {}


def _names(lst):
    assert len(lst) == len(OPEN_IDS), (len(lst), len(OPEN_IDS))
    return {k: [v] for k, v in zip(OPEN_IDS, lst)}


TB["en"] = {
    "lang": "en",
    "open_names": _names([
        "calculator", "interest calculator", "unit converter", "area and volume calculator",
        "metal weight calculator", "material estimator", "compass", "sound meter", "vibration meter",
        "speed trip", "light meter", "electrical calculator", "civil calculator", "HVAC calculator",
        "refrigeration calculator", "flow sizing", "mechanical calculator", "photonics", "CCTV planner",
        "bill maker", "quote maker", "ledger", "service report", "notebook", "QR generator", "PDF tools",
        "PDF split", "PDF organizer", "PDF crop", "PDF watermark", "sign PDF", "image to PDF", "HTML to PDF",
        "print sheet", "photo resize", "photo editor", "face editor"]),
    "units": {"guntha": ["guntha"], "sqft": ["square feet"], "acre": ["acre"], "kg": ["kg", "kilo"],
              "quintal": ["quintal"], "gram": ["gram"], "metre": ["metre"], "feet": ["feet"],
              "km": ["kilometre"], "mile": ["mile"], "litre": ["litre"], "celsius": ["celsius"],
              "fahrenheit": ["fahrenheit"]},
    "scale": {"lakh": ["lakh"], "crore": ["crore"], "thousand": ["thousand"]},
    "tunits": {"years": ["years"], "months": ["months"]},
    "presets": {"passport": ["passport size"], "exam": ["exam form"], "signature": ["signature"],
                "square": ["square"]},
    "templates": {
        "open_tool": ["Open {t}", "Show me the {t}", "Start the {t}", "Take me to {t}"],
        "unit_convert": ["Convert {v} {a} to {b}", "How many {b} is {v} {a}", "{v} {a} in {b}"],
        "interest_simple": ["Simple interest on {p} at {r} percent for {t} {u}",
                            "What is the simple interest on {p} at {r} percent for {t} {u}",
                            "Calculate simple interest, {p}, {r} percent, {t} {u}"],
        "interest_compound": ["Compound interest on {p} at {r} percent for {t} {u}",
                              "What is the compound interest on {p} at {r} percent for {t} {u}",
                              "Calculate compound interest, {p}, {r} percent, {t} {u}"],
        "interest_emi": ["EMI for {p} at {r} percent for {t} {u}",
                         "Calculate EMI on a loan of {p} at {r} percent for {t} {u}",
                         "{p} loan, {r} percent, {t} {u}, what is the EMI"],
        "photo_resize_kb": ["Make a {preset} photo under {kb} KB", "Resize my photo for {preset}, under {kb} KB",
                            "{preset} photo, {kb} KB"],
        "photo_resize": ["Make a {preset} photo", "Resize my photo to {preset} size", "{preset} photo resize"],
        "gst_add": ["Add {r} percent GST to {a}", "{a} plus {r} percent GST", "Add GST of {r} percent on {a}"],
        "gst_remove": ["Remove {r} percent GST from {a}", "{a} includes {r} percent GST, remove it",
                       "Take out {r} percent GST from {a}"],
        "torch_steady": ["Torch on", "Turn on the torch", "Switch on the flashlight", "Light the torch"],
        "torch_off": ["Torch off", "Turn off the torch", "Switch off the flashlight"],
        "torch_blink": ["Blink the torch", "Make the torch blink", "Torch blinking mode"],
        "torch_sos": ["Send SOS with the torch", "Torch SOS", "Start the SOS light"],
        "unknown_extra": [
            "Play my favourite song", "Play some music", "Set an alarm for six", "Check my bank balance",
            "Pay 500 rupees to Ramesh", "Delete my account", "Change my phone number", "Order food for me",
            "Book a train ticket", "Call an ambulance", "What is the price of gold today",
            "Translate this to English", "Open YouTube", "Open WhatsApp", "Send money",
            "Switch on the fan", "Turn on the light in my room", "Read me the news",
            "Who is the prime minister", "Tell me a story", "Turn on wifi"]},
}

TB["hi"] = {
    "lang": "hi",
    "open_names": _names([
        "कैलकुलेटर", "ब्याज कैलकुलेटर", "यूनिट कन्वर्टर", "एरिया वॉल्यूम कैलकुलेटर", "मेटल वेट कैलकुलेटर",
        "मटीरियल एस्टिमेटर", "कंपास", "साउंड मीटर", "वाइब्रेशन मीटर", "स्पीड ट्रिप", "लाइट मीटर",
        "इलेक्ट्रिकल कैलकुलेटर", "सिविल कैलकुलेटर", "एचवीएसी कैलकुलेटर", "रेफ्रिजरेशन कैलकुलेटर",
        "फ्लो साइज़िंग", "मैकेनिकल कैलकुलेटर", "फोटोनिक्स", "सीसीटीवी प्लानर", "बिल मेकर", "कोटेशन मेकर",
        "बही खाता", "सर्विस रिपोर्ट", "नोटबुक", "क्यूआर जनरेटर", "पीडीएफ टूल्स", "पीडीएफ स्प्लिट",
        "पीडीएफ ऑर्गनाइज़र", "पीडीएफ क्रॉप", "पीडीएफ वॉटरमार्क", "पीडीएफ पर साइन", "इमेज से पीडीएफ",
        "एचटीएमएल से पीडीएफ", "प्रिंट शीट", "फोटो रिसाइज़", "फोटो एडिटर", "फेस एडिटर"]),
    "units": {"guntha": ["गुंठा"], "sqft": ["वर्ग फीट"], "acre": ["एकड़"], "kg": ["किलो"],
              "quintal": ["क्विंटल"], "gram": ["ग्राम"], "metre": ["मीटर"], "feet": ["फीट"],
              "km": ["किलोमीटर"], "mile": ["मील"], "litre": ["लीटर"], "celsius": ["सेल्सियस"],
              "fahrenheit": ["फ़ारेनहाइट"]},
    "scale": {"lakh": ["लाख"], "crore": ["करोड़"], "thousand": ["हज़ार"]},
    "tunits": {"years": ["साल"], "months": ["महीने"]},
    "presets": {"passport": ["पासपोर्ट साइज़"], "exam": ["परीक्षा फॉर्म"], "signature": ["सिग्नेचर"],
                "square": ["स्क्वेयर"]},
    "templates": {
        "open_tool": ["{t} खोलो", "{t} दिखाओ", "{t} चालू करो", "मुझे {t} पर ले चलो"],
        "unit_convert": ["{v} {a} को {b} में बदलो", "{v} {a} कितने {b} होते हैं", "{v} {a} {b} में"],
        "interest_simple": ["{p} पर {r} प्रतिशत साधारण ब्याज {t} {u} का",
                            "{p} का {r} प्रतिशत पर {t} {u} का साधारण ब्याज बताओ",
                            "{t} {u} के लिए {p} पर {r} प्रतिशत साधारण ब्याज निकालो"],
        "interest_compound": ["{p} पर {r} प्रतिशत चक्रवृद्धि ब्याज {t} {u} का",
                              "{p} का {r} प्रतिशत पर {t} {u} का चक्रवृद्धि ब्याज बताओ",
                              "{t} {u} के लिए {p} पर {r} प्रतिशत चक्रवृद्धि ब्याज निकालो"],
        "interest_emi": ["{p} का लोन {r} प्रतिशत पर {t} {u} के लिए ईएमआई कितनी होगी",
                         "{p} पर {r} प्रतिशत ब्याज, {t} {u}, ईएमआई निकालो",
                         "{t} {u} की ईएमआई {p} पर {r} प्रतिशत"],
        "photo_resize_kb": ["{preset} फोटो {kb} केबी से कम में बनाओ", "मेरी फोटो {preset} के लिए {kb} केबी से कम करो",
                            "{preset} फोटो {kb} केबी"],
        "photo_resize": ["{preset} फोटो बनाओ", "फोटो को {preset} साइज़ में बदलो", "{preset} फोटो रिसाइज़ करो"],
        "gst_add": ["{a} में {r} प्रतिशत जीएसटी जोड़ो", "{a} पर {r} प्रतिशत जीएसटी लगाओ",
                    "{a} में {r} प्रतिशत जीएसटी जोड़ दो"],
        "gst_remove": ["{a} में से {r} प्रतिशत जीएसटी हटाओ", "{a} में {r} प्रतिशत जीएसटी शामिल है, हटा दो",
                       "{a} से {r} प्रतिशत जीएसटी निकालो"],
        "torch_steady": ["टॉर्च चालू करो", "टॉर्च जलाओ", "टॉर्च ऑन करो", "टॉर्च चालू कर दो"],
        "torch_off": ["टॉर्च बंद करो", "टॉर्च बुझाओ", "टॉर्च ऑफ करो"],
        "torch_blink": ["टॉर्च ब्लिंक करो", "टॉर्च को टिमटिमाओ", "टॉर्च ब्लिंकिंग मोड में चलाओ"],
        "torch_sos": ["टॉर्च से एसओएस भेजो", "टॉर्च एसओएस", "एसओएस लाइट चालू करो"],
        "unknown_extra": [
            "मेरा पसंदीदा गाना चलाओ", "कुछ संगीत चलाओ", "छह बजे का अलार्म लगाओ", "मेरा बैंक बैलेंस बताओ",
            "रमेश को पाँच सौ रुपये भेजो", "मेरा अकाउंट डिलीट करो", "मेरा फोन नंबर बदलो",
            "मेरे लिए खाना ऑर्डर करो", "ट्रेन का टिकट बुक करो", "एम्बुलेंस बुलाओ", "आज सोने का भाव क्या है",
            "इसे अंग्रेज़ी में अनुवाद करो", "यूट्यूब खोलो", "व्हाट्सएप खोलो", "पैसे भेजो", "पंखा चालू करो",
            "मेरे कमरे की लाइट जलाओ", "समाचार सुनाओ", "प्रधानमंत्री कौन है", "एक कहानी सुनाओ",
            "वाईफाई चालू करो"]},
}

TB["gu"] = {
    "lang": "gu",
    "open_names": _names([
        "કેલ્ક્યુલેટર", "વ્યાજ કેલ્ક્યુલેટર", "યુનિટ કન્વર્ટર", "એરિયા વોલ્યુમ કેલ્ક્યુલેટર",
        "મેટલ વેઇટ કેલ્ક્યુલેટર", "મટિરિયલ એસ્ટીમેટર", "હોકાયંત્ર", "સાઉન્ડ મીટર", "વાઇબ્રેશન મીટર",
        "સ્પીડ ટ્રિપ", "લાઇટ મીટર", "ઇલેક્ટ્રિકલ કેલ્ક્યુલેટર", "સિવિલ કેલ્ક્યુલેટર", "એચવીએસી કેલ્ક્યુલેટર",
        "રેફ્રિજરેશન કેલ્ક્યુલેટર", "ફ્લો સાઇઝિંગ", "મિકેનિકલ કેલ્ક્યુલેટર", "ફોટોનિક્સ", "સીસીટીવી પ્લાનર",
        "બિલ મેકર", "ક્વોટેશન મેકર", "ખાતાવહી", "સર્વિસ રિપોર્ટ", "નોટબુક", "ક્યુઆર જનરેટર", "પીડીએફ ટૂલ્સ",
        "પીડીએફ સ્પ્લિટ", "પીડીએફ ઓર્ગેનાઇઝર", "પીડીએફ ક્રોપ", "પીડીએફ વોટરમાર્ક", "પીડીએફ પર સહી",
        "ઇમેજ ટુ પીડીએફ", "એચટીએમએલ ટુ પીડીએફ", "પ્રિન્ટ શીટ", "ફોટો રિસાઇઝ", "ફોટો એડિટર", "ફેસ એડિટર"]),
    "units": {"guntha": ["ગુંઠા"], "sqft": ["ચોરસ ફૂટ"], "acre": ["એકર"], "kg": ["કિલો"],
              "quintal": ["ક્વિન્ટલ"], "gram": ["ગ્રામ"], "metre": ["મીટર"], "feet": ["ફૂટ"],
              "km": ["કિલોમીટર"], "mile": ["માઇલ"], "litre": ["લિટર"], "celsius": ["સેલ્સિયસ"],
              "fahrenheit": ["ફેરનહીટ"]},
    "scale": {"lakh": ["લાખ"], "crore": ["કરોડ"], "thousand": ["હજાર"]},
    "tunits": {"years": ["વર્ષ"], "months": ["મહિના"]},
    "presets": {"passport": ["પાસપોર્ટ સાઇઝ"], "exam": ["પરીક્ષા ફોર્મ"], "signature": ["સહી"],
                "square": ["ચોરસ"]},
    "templates": {
        "open_tool": ["{t} ખોલો", "{t} બતાવો", "{t} શરૂ કરો", "મને {t} પર લઈ જાઓ"],
        "unit_convert": ["{v} {a} ને {b} માં ફેરવો", "{v} {a} કેટલા {b} થાય", "{v} {a} {b} માં"],
        "interest_simple": ["{p} પર {r} ટકા સાદું વ્યાજ {t} {u} માટે",
                            "{p} નું {r} ટકાના દરે {t} {u} નું સાદું વ્યાજ બતાવો",
                            "{t} {u} માટે {p} પર {r} ટકા સાદું વ્યાજ કાઢો"],
        "interest_compound": ["{p} પર {r} ટકા ચક્રવૃદ્ધિ વ્યાજ {t} {u} માટે",
                              "{p} નું {r} ટકાના દરે {t} {u} નું ચક્રવૃદ્ધિ વ્યાજ બતાવો",
                              "{t} {u} માટે {p} પર {r} ટકા ચક્રવૃદ્ધિ વ્યાજ કાઢો"],
        "interest_emi": ["{p} ની લોન {r} ટકા પર {t} {u} માટે ઈએમઆઈ કેટલી થશે",
                         "{p} પર {r} ટકા વ્યાજ, {t} {u}, ઈએમઆઈ કાઢો",
                         "{t} {u} ની ઈએમઆઈ {p} પર {r} ટકા"],
        "photo_resize_kb": ["{preset} ફોટો {kb} કેબી થી ઓછો બનાવો", "મારો ફોટો {preset} માટે {kb} કેબી થી ઓછો કરો",
                            "{preset} ફોટો {kb} કેબી"],
        "photo_resize": ["{preset} ફોટો બનાવો", "ફોટો {preset} સાઇઝમાં ફેરવો", "{preset} ફોટો રિસાઇઝ કરો"],
        "gst_add": ["{a} માં {r} ટકા જીએસટી ઉમેરો", "{a} પર {r} ટકા જીએસટી લગાવો",
                    "{a} માં {r} ટકા જીએસટી ઉમેરી દો"],
        "gst_remove": ["{a} માંથી {r} ટકા જીએસટી કાઢો", "{a} માં {r} ટકા જીએસટી શામેલ છે, કાઢી નાખો",
                       "{a} થી {r} ટકા જીએસટી હટાવો"],
        "torch_steady": ["ટોર્ચ ચાલુ કરો", "ટોર્ચ સળગાવો", "ટોર્ચ ઓન કરો", "ટોર્ચ ચાલુ કરી દો"],
        "torch_off": ["ટોર્ચ બંધ કરો", "ટોર્ચ ઓલવો", "ટોર્ચ ઓફ કરો"],
        "torch_blink": ["ટોર્ચ બ્લિંક કરો", "ટોર્ચ ઝબકાવો", "ટોર્ચ બ્લિંકિંગ મોડમાં ચલાવો"],
        "torch_sos": ["ટોર્ચથી એસઓએસ મોકલો", "ટોર્ચ એસઓએસ", "એસઓએસ લાઇટ ચાલુ કરો"],
        "unknown_extra": [
            "મારું મનપસંદ ગીત વગાડો", "થોડું સંગીત વગાડો", "છ વાગ્યાનું એલાર્મ મૂકો", "મારું બેંક બેલેન્સ જણાવો",
            "રમેશને પાંચસો રૂપિયા મોકલો", "મારું એકાઉન્ટ ડિલીટ કરો", "મારો ફોન નંબર બદલો",
            "મારા માટે જમવાનું મંગાવો", "ટ્રેનની ટિકિટ બુક કરો", "એમ્બ્યુલન્સ બોલાવો",
            "આજે સોનાનો ભાવ શું છે", "આને અંગ્રેજીમાં અનુવાદ કરો", "યુટ્યુબ ખોલો", "વોટ્સએપ ખોલો",
            "પૈસા મોકલો", "પંખો ચાલુ કરો", "મારા રૂમની લાઇટ ચાલુ કરો", "સમાચાર સંભળાવો",
            "વડાપ્રધાન કોણ છે", "એક વાર્તા કહો", "વાઇફાઇ ચાલુ કરો"]},
}

TB_TEMPLATE_KEYS = {
    "open_tool": {"t"}, "unit_convert": {"v", "a", "b"},
    "interest_simple": {"p", "r", "t", "u"}, "interest_compound": {"p", "r", "t", "u"},
    "interest_emi": {"p", "r", "t", "u"}, "photo_resize_kb": {"preset", "kb"}, "photo_resize": {"preset"},
    "gst_add": {"a", "r"}, "gst_remove": {"a", "r"}, "torch_steady": set(), "torch_off": set(),
    "torch_blink": set(), "torch_sos": set(), "unknown_extra": set()}


# --------------------------------------------------------------------------
# lexicon loading / validation
# --------------------------------------------------------------------------
def tb_path(lang):
    return os.path.join(G.LEX_DIR, f"tb_{lang}.json")


def load_tb(lang):
    if os.path.exists(tb_path(lang)):
        with open(tb_path(lang), encoding="utf-8") as f:
            return json.load(f)
    return TB.get(lang)


def main_lex(lang):
    if os.path.exists(G.lex_path(lang)):
        return G.load_lex(lang)
    return G.BUILTIN.get(lang)


def validate_tb(tb):
    errs = []
    for i in OPEN_IDS:
        if not tb.get("open_names", {}).get(i):
            errs.append(f"open_names.{i} missing")
    for u in UNIT_IDS:
        if not tb.get("units", {}).get(u):
            errs.append(f"units.{u} missing")
    for s in SCALES:
        if not tb.get("scale", {}).get(s):
            errs.append(f"scale.{s} missing")
    for s in ("years", "months"):
        if not tb.get("tunits", {}).get(s):
            errs.append(f"tunits.{s} missing")
    for p in PRESETS:
        if not tb.get("presets", {}).get(p):
            errs.append(f"presets.{p} missing")
    for key, need in TB_TEMPLATE_KEYS.items():
        lst = tb.get("templates", {}).get(key)
        if not lst or len(lst) < 3:
            errs.append(f"templates.{key} needs at least 3 entries")
            continue
        for t in lst:
            found = set(re.findall(r"\{(\w+)\}", t))
            if found != need:
                errs.append(f"templates.{key}: '{t}' has placeholders {sorted(found)}, must be {sorted(need)}")
    if len(tb.get("templates", {}).get("unknown_extra", [])) < 15:
        errs.append("templates.unknown_extra needs at least 15 entries")
    return errs


# --------------------------------------------------------------------------
# generators
# --------------------------------------------------------------------------
C = random.Random  # alias


def pick(rng, lst):
    return rng.choice(lst)


def g_open_tool(rng, main, tb):
    i = rng.choice(OPEN_IDS)
    t = pick(rng, tb["templates"]["open_tool"]).format(t=pick(rng, tb["open_names"][i]))
    return t, "open_tool", {"tool": i}


def g_torch(rng, main, tb):
    mode = rng.choice(["steady", "off", "blink", "sos"])
    key = "torch_off" if mode == "off" else "torch_" + mode
    return pick(rng, tb["templates"][key]), "torch", {"mode": mode}


def _principal(rng, tb):
    r = rng.random()
    if r < 0.5:
        sc = rng.choice(["lakh", "lakh", "crore", "thousand"])
        n = rng.choice({"lakh": [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25], "crore": [1, 2, 3, 5],
                        "thousand": [5, 10, 20, 25, 50, 75]}[sc])
        return f"{n} {pick(rng, tb['scale'][sc])}", str(n), sc
    n = rng.choice([5000, 10000, 20000, 25000, 50000, 75000, 100000, 150000, 200000])
    return str(n), str(n), None


def g_interest(rng, main, tb):
    mode = rng.choice(["simple", "compound", "emi"])
    phrase, digits, scale = _principal(rng, tb)
    rate = rng.choice([6, 7, 8, 9, 10, 12, 15, 18, 24])
    if rng.random() < 0.7:
        tu, t = "years", rng.randint(1, 10)
    else:
        tu, t = "months", rng.choice([3, 6, 9, 12, 18, 24, 36])
    text = pick(rng, tb["templates"]["interest_" + mode]).format(
        p=phrase, r=rate, t=t, u=pick(rng, tb["tunits"][tu]))
    args = {"mode": mode, "principal": digits}
    if scale:
        args["scale"] = scale
    args.update({"rate": str(rate), "time": str(t), "time_unit": tu})
    return text, "interest", args


def g_unit(rng, main, tb):
    cat = rng.choice(list(UNIT_CATS))
    a, b = rng.sample(UNIT_CATS[cat], 2)
    v = rng.choice([1, 2, 3, 5, 10, 12, 20, 25, 40, 50, 100, 250, 500])
    t = pick(rng, tb["templates"]["unit_convert"]).format(
        v=v, a=pick(rng, tb["units"][a]), b=pick(rng, tb["units"][b]))
    return t, "unit_convert", {"value": str(v), "from_unit": a, "to_unit": b}


def g_photo(rng, main, tb):
    p = rng.choice(PRESETS)
    if rng.random() < 0.7:
        kb = rng.choice(KB)
        t = pick(rng, tb["templates"]["photo_resize_kb"]).format(preset=pick(rng, tb["presets"][p]), kb=kb)
        return t, "photo_resize", {"preset": p, "max_kb": str(kb)}
    t = pick(rng, tb["templates"]["photo_resize"]).format(preset=pick(rng, tb["presets"][p]))
    return t, "photo_resize", {"preset": p}


def g_gst(rng, main, tb):
    act = rng.choice(["add", "remove"])
    r = rng.choice([5, 12, 18, 28])
    a = rng.choice([100, 250, 500, 999, 1000, 1500, 2000, 4500, 10000, 25000])
    t = pick(rng, tb["templates"]["gst_" + act]).format(a=a, r=r)
    return t, "gst", {"action": act, "amount": str(a), "rate": str(r)}


def g_reminder(rng, main, tb):
    dp = rng.choice(G.DAYPARTS)
    h = rng.choice(G.HOURS[dp])
    h24 = G.to24(dp, h)
    day = rng.choice(["today", "tomorrow"])
    task = rng.choice(main["tasks"])
    say = task["say"] if isinstance(task, dict) else task
    title = task["text"] if isinstance(task, dict) else task
    t = rng.choice(main["templates"]["set_reminder"]).format(
        day=rng.choice(main["days"][day]), dp=rng.choice(main["daypart"][dp]),
        time=main["time_fmt"].format(h=h), task=say, title=title)
    return t, "set_reminder", {"text": title, "day": day, "time": f"{h24:02d}:00"}


def g_unknown(rng, main, tb):
    pool = main["templates"]["unknown"] + tb["templates"]["unknown_extra"]
    return rng.choice(pool).format(name=rng.choice(main["names"])), "unknown", {}


def _old(fn):
    def w(rng, main, tb):
        t, tool, args, _now = fn(rng, main)
        return t, tool, args
    return w


GENS = {
    "open_tool": g_open_tool, "torch": g_torch, "interest": g_interest, "unit_convert": g_unit,
    "photo_resize": g_photo, "gst": g_gst, "set_reminder": g_reminder, "unknown": g_unknown,
    "send_message": _old(G.gen_send), "open_screen": _old(G.gen_open), "find_business": _old(G.gen_find),
    "start_trip": _old(G.gen_trip), "scan": _old(G.gen_scan)}

WEIGHTS = {"open_tool": .14, "torch": .05, "interest": .08, "unit_convert": .08, "photo_resize": .06,
           "gst": .04, "unknown": .12, "send_message": .10, "open_screen": .10, "set_reminder": .10,
           "find_business": .08, "start_trip": .02, "scan": .03}


# --------------------------------------------------------------------------
# train / unseen split of phrasings
# --------------------------------------------------------------------------
def _split_list(lst, k):
    return (lst[:-k], lst[-k:]) if k and len(lst) > k else (lst, lst)


def split_pair(main, tb):
    m_tr, m_un, t_tr, t_un = (copy_ for copy_ in (json.loads(json.dumps(main)), json.loads(json.dumps(main)),
                                                  json.loads(json.dumps(tb)), json.loads(json.dumps(tb))))
    for key, lst in main["templates"].items():
        k = 3 if key == "unknown" and len(lst) >= 8 else (1 if len(lst) >= 3 else 0)
        m_tr["templates"][key], m_un["templates"][key] = _split_list(lst, k)
    for key, lst in tb["templates"].items():
        k = max(3, len(lst) // 6) if key == "unknown_extra" else 1
        t_tr["templates"][key], t_un["templates"][key] = _split_list(lst, k)
    return m_tr, m_un, t_tr, t_un


def is_test(text):
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 10 == 0


def make_rows(lang, main, tb, n, tag=""):
    rng = random.Random(f"kuhuchat-tb-{lang}{tag}")
    tools, w = list(WEIGHTS), list(WEIGHTS.values())
    rows, seen, tries = [], set(), 0
    while len(rows) < n and tries < n * 40:
        tries += 1
        tool = rng.choices(tools, w)[0]
        text, tname, args = GENS[tool](rng, main, tb)
        fill = main.get("fillers") or []
        if fill and rng.random() < 0.25:
            text = rng.choice(fill) + text
        now = G.random_now(rng)
        key = (text, json.dumps(args, sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        target = G.build_target(tname, args)
        assert G.parse_call(target) == (tname, args), target
        rows.append({"lang": lang, "tool": tname, "messages": [
            {"role": "system", "content": G.SYSTEM.format(now=now.strftime("%Y-%m-%d %H:%M"))},
            {"role": "user", "content": text}, {"role": "assistant", "content": target}]})
    return rows


# --------------------------------------------------------------------------
# tools.json (for the server / app)
# --------------------------------------------------------------------------
def _fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req}}}


def tools_v2():
    keep = [t for t in G.TOOLS if t["function"]["name"] not in ("set_reminder",)]
    s = {"type": "string"}
    new = [
        _fn("set_reminder", "Set a reminder. day is today or tomorrow, time is HH:MM (24 h). The APP computes the real date.",
            {"text": s, "day": {"type": "string", "enum": ["today", "tomorrow"]}, "time": s}, ["text", "day", "time"]),
        _fn("open_tool", "Open a toolbox tool.", {"tool": {"type": "string", "enum": OPEN_IDS}}, ["tool"]),
        _fn("torch", "Control the torch.", {"mode": {"type": "string", "enum": ["steady", "off", "blink", "sos"]}}, ["mode"]),
        _fn("interest", "Interest / EMI calculator inputs. Numbers are digits as spoken; scale is lakh, crore or thousand if spoken, and the APP multiplies.",
            {"mode": {"type": "string", "enum": ["simple", "compound", "emi"]}, "principal": s,
             "scale": {"type": "string", "enum": SCALES}, "rate": s, "time": s,
             "time_unit": {"type": "string", "enum": ["years", "months"]}},
            ["mode", "principal", "rate", "time", "time_unit"]),
        _fn("unit_convert", "Unit converter inputs.", {"value": s, "from_unit": {"type": "string", "enum": UNIT_IDS},
                                                      "to_unit": {"type": "string", "enum": UNIT_IDS}},
            ["value", "from_unit", "to_unit"]),
        _fn("photo_resize", "Photo resize preset and optional size cap in KB.",
            {"preset": {"type": "string", "enum": PRESETS}, "max_kb": {"type": "string", "enum": [str(k) for k in KB]}},
            ["preset"]),
        _fn("gst", "Add or remove GST.", {"action": {"type": "string", "enum": ["add", "remove"]}, "amount": s, "rate": s},
            ["action", "amount", "rate"]),
    ]
    return keep + new


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
BLOCKS = {"hi": [(0x0A80, 0x0AFF), (0x0980, 0x09FF), (0x0A00, 0x0A7F)],
          "gu": [(0x0900, 0x097F), (0x0980, 0x09FF), (0x0A00, 0x0A7F)]}


def script_leak(lang, s):
    for lo, hi in BLOCKS.get(lang, []):
        if any(lo <= ord(c) <= hi for c in s):
            return True
    return False


def langs_available():
    out = []
    for lang in G.LANGS:
        if load_tb(lang) and main_lex(lang):
            out.append(lang)
    return out


def cmd_gen(a):
    os.makedirs(OUT, exist_ok=True)
    train, test, unseen, stats, skipped = [], [], [], {}, []
    for lang in G.LANGS:
        main, tb = main_lex(lang), load_tb(lang)
        if not main or not tb:
            skipped.append(lang)
            continue
        e1, e2 = G.validate_lex(main), validate_tb(tb)
        if e1 or e2:
            print(f"skip {lang}: {(e1 + e2)[:4]}")
            continue
        m_tr, m_un, t_tr, t_un = split_pair(main, tb)
        rows = make_rows(lang, m_tr, t_tr, a.per_lang)
        for r in rows:
            (test if is_test(r["messages"][1]["content"]) else train).append(r)
        seen = {r["messages"][1]["content"] for r in rows}
        for r in make_rows(lang, m_un, t_un, a.unseen_n, tag="-unseen"):
            if r["messages"][1]["content"] not in seen:
                unseen.append(r)
        stats[lang] = len(rows)
    random.Random(7).shuffle(train)
    for name, rows in (("train", train), ("test", test), ("test_unseen", unseen)):
        with open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "tools.json"), "w", encoding="utf-8") as f:
        json.dump(tools_v2(), f, ensure_ascii=False, indent=2)
    print("languages built:", stats)
    if skipped:
        print("languages with no toolbox lexicon yet (use: prompt <lang>):", skipped)
    print(f"train={len(train)} test={len(test)} test_unseen={len(unseen)} -> {OUT}")
    by = {}
    for r in train:
        by[r["tool"]] = by.get(r["tool"], 0) + 1
    print("train by tool:", dict(sorted(by.items())))


def cmd_check(_):
    bad = leak = 0
    for name in ("train", "test", "test_unseen"):
        p = os.path.join(OUT, name + ".jsonl")
        if not os.path.exists(p):
            continue
        n = 0
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            n += 1
            tgt = r["messages"][2]["content"]
            if G.parse_call(tgt) is None:
                bad += 1
                print("BAD:", tgt)
            if script_leak(r["lang"], r["messages"][1]["content"] + tgt):
                leak += 1
                if leak <= 10:
                    print("SCRIPT LEAK:", r["lang"], r["messages"][1]["content"], tgt)
        print(f"{name}: {n} rows")
    print("bad rows:", bad, " script leaks:", leak)


def cmd_sample(a):
    main, tb = main_lex(a.lang), load_tb(a.lang)
    rng = random.Random(3)
    for tool in WEIGHTS:
        for _ in range(a.n):
            t, tn, args = GENS[tool](rng, main, tb)
            print(f"{tn:14} {t}   ->   {G.build_target(tn, args)}")


def build_tb_prompt(lang):
    return f"""You are building a training lexicon for a voice-command model in {G.LANGS[lang]}.
Users are ordinary Indians speaking to a phone app in everyday colloquial {G.LANGS[lang]}. Write everything in the
native script. App/tool words (PDF, QR, GST, EMI, CCTV, HVAC, torch, calculator) are written the way people really say
them, usually transliterated English. Below are finished English, Hindi and Gujarati lexicons. Produce the same JSON
schema for {G.LANGS[lang]} with lang = "{lang}".

Rules:
- Keep every placeholder exactly as written. Each template list needs the same placeholders as the examples and at
  least 3 entries (4 is better), in varied natural phrasings. Fix case endings and postpositions for the language.
- open_names: one spoken name per tool id, same ids as the examples.
- units, scale (lakh/crore/thousand), tunits (years/months), presets: spoken forms in {G.LANGS[lang]}.
- unknown_extra: at least 15 unsupported requests (music, alarm, bank balance, payments, ordering food, tickets, news...).
- Never mix scripts. No Hindi words inside a Marathi file, and so on.
- Return ONLY the JSON object, no markdown fences, no commentary.

ENGLISH:
{json.dumps(TB['en'], ensure_ascii=False)}

HINDI:
{json.dumps(TB['hi'], ensure_ascii=False)}

GUJARATI:
{json.dumps(TB['gu'], ensure_ascii=False)}
"""


def cmd_prompt(a):
    os.makedirs(os.path.join(HERE, "prompts"), exist_ok=True)
    for lang in a.langs:
        if lang not in G.LANGS or lang in TB:
            print("  skip", lang)
            continue
        p = os.path.join(HERE, "prompts", f"tb_{lang}.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(build_tb_prompt(lang))
        print("wrote", p)


def cmd_import(a):
    txt = open(a.file, encoding="utf-8-sig").read()
    try:
        tb = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
    except Exception as e:
        sys.exit(f"no JSON found: {e}")
    tb["lang"] = a.lang
    errs = validate_tb(tb)
    if errs:
        print(f"{len(errs)} problems. Send these back to Claude to fix:")
        for e in errs[:25]:
            print("  -", e)
        sys.exit(1)
    tb["_needs_native_review"] = True
    os.makedirs(G.LEX_DIR, exist_ok=True)
    with open(tb_path(a.lang), "w", encoding="utf-8") as f:
        json.dump(tb, f, ensure_ascii=False, indent=2)
    print(f"saved {tb_path(a.lang)} (NEEDS NATIVE REVIEW)")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--per-lang", type=int, default=1500)
    g.add_argument("--unseen-n", type=int, default=80)
    g.set_defaults(fn=cmd_gen)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    s = sub.add_parser("sample")
    s.add_argument("lang")
    s.add_argument("--n", type=int, default=2)
    s.set_defaults(fn=cmd_sample)
    pr = sub.add_parser("prompt")
    pr.add_argument("langs", nargs="+")
    pr.set_defaults(fn=cmd_prompt)
    im = sub.add_parser("import")
    im.add_argument("lang")
    im.add_argument("file")
    im.set_defaults(fn=cmd_import)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
