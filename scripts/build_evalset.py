"""Write the larger evaluation set: data/evalset/{hi,mr,gu,en}.jsonl and its card, README.md.

    uv run --no-sync python scripts/build_evalset.py [--size small|middle|large] [--out data/evalset]

Free and offline. Same schema as data/bench (`natspeak.bench.data.BenchItem`). The set is made of blocks:
a block is LINES lines a language, holding exactly PER_KIND values of each of the eight kinds. Small is one
block, middle two, large four. A smaller size is always the first lines of a larger one, so `--n` picks it.

Carrier sentences come from src/natspeak/bench/templates.py, from the lines of data/bench and from lines the
listening pages have already played (HEARD); REWORDED holds old ones that were changed and NEW the ones
written for this set. A sentence is used at most twice in a block. FITS says which values suit it.
The tags of a line say what is in it:

    block:1            the block it belongs to
    shape:hi-b07       the carrier sentence
    0:amount:paise     the format of value 0; "range_low" and "range_high" are the two ends of one range
    voice:2  pace:1.0  the voice slot and vendor speed proposed in docs/eval-plan.md, the same for every arm
    date_swap          a date in digits that is also a valid date with day and month swapped
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from scipy.optimize import Bounds, LinearConstraint, milp

from natspeak.bench import data as bench
from natspeak.bench.data import BenchItem, group_indian
from natspeak.bench.templates import TEMPLATES
from natspeak.contracts.models import SpanKind

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/evalset"
SEED = 20261228
LANGUAGES = bench.LANGUAGES
KINDS = tuple(k.value for k in SpanKind)
SIZES = {"small": 1, "middle": 2, "large": 4}  # in blocks
PER_KIND = 25  # values of a kind, a language, a block
LINES = 84  # lines a language, a block
PLACE = 6  # values of a kind wanted in each third of the line, a block (a wish, not a rule)
# Sarvam's bulbul:v4-flash personas. Their documentation says the language in a name is no restriction.
VOICE_NAMES = ("shubh_enhi_ads", "aparna_hi_customer", "ratan_hi_customer_expressive", "simran_en_customer")
VOICES = len(VOICE_NAMES)
PACES = ("1.0", "0.7", "1.0", "1.3")  # half the lines at the vendor's own speed
MONTHS_EN = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

# ---- carrier sentences: {kind}, {kind:arg}. Quantity args are LOW:HIGH, with ":d" where a decimal is natural

# Sentences from the wording check (28 Dec, 32 of 32 yes) and the dictation pilot, put together in twos.
HEARD = {
    "hi-IN": [
        ("bill_payment",
         "आपका बिजली का बिल {amount} है, कृपया समय पर "
         "भुगतान करें। मदद के लिए {phone} पर कॉल करें।"),
        ("kyc_reference",
         "आपकी शिकायत दर्ज हो गई है। शिकायत संख्या {code:ref} "
         "है, इसे संभालकर रखें। मदद के लिए {phone} पर कॉल करें।"),
        ("travel_time",
         "बस {time} चलेगी और सफ़र में {quantity:2:14:d} "
         "घंटे लगेंगे। मदद के लिए {phone} पर कॉल करें।"),
        ("emi_due",
         "आपका {amount:big} का लोन मंज़ूर हो "
         "गया है। आपकी अगली किस्त {date} को कटेगी।"),
        ("delivery_eta",
         "आपके पार्सल का वज़न {quantity:1:20:d} किलो है। "
         "डिलीवरी में कोई दिक्कत हो तो {phone} पर कॉल करें।"),
        ("delivery_eta",
         "आपके गैस सिलेंडर की अगली डिलीवरी {date} को होगी। "
         "डिलीवरी में कोई दिक्कत हो तो {phone} पर कॉल करें।"),
        ("travel_time", "आपकी कैब {code:vehicle} सोसाइटी के मुख्य गेट पर खड़ी है।"),
        ("order_confirmation",
         "गोदाम में {quantity:scale} बोरियाँ "
         "रखी हैं। मदद के लिए {phone} पर कॉल करें।"),
    ],
    "mr-IN": [
        ("bill_payment",
         "आपले पाण्याचे बिल {amount} आहे, कृपया वेळेत "
         "भरा. अधिक माहितीसाठी {phone} वर फोन करा."),
        ("delivery_eta",
         "आपल्या पार्सलचा ट्रॅकिंग क्रमांक {code:ref} आहे, "
         "तो जपून ठेवा. अधिक माहितीसाठी {phone} वर फोन करा."),
        ("travel_time",
         "बस {time} सुटेल आणि प्रवासाला {quantity:2:14:d} "
         "तास लागतील. अधिक माहितीसाठी {phone} वर फोन करा."),
        ("emi_due", "तुमचे वीज बिल {amount} आहे. तुमचा पुढचा हप्ता {date} रोजी कापला जाईल."),
        ("delivery_eta",
         "तुमच्या पार्सलचे वजन {quantity:1:20:d} "
         "किलो आहे. मदतीसाठी {phone} वर फोन करा."),
        ("appointment",
         "आपली पुढची तपासणी {date} रोजी आहे. "
         "अधिक माहितीसाठी {phone} वर फोन करा."),
        ("travel_time", "आपली गाडी {code:vehicle} इमारतीखाली उभी आहे."),
        ("order_confirmation",
         "टाकीत {quantity:1:900:d} लिटर पाणी "
         "शिल्लक आहे. मदतीसाठी {phone} वर फोन करा."),
    ],
    "gu-IN": [
        ("bill_payment", "તમારું વીજળીનું બિલ {amount} છે. મદદ માટે {phone} પર ફોન કરો."),
        ("kyc_reference",
         "તમારી ફરિયાદ નોંધાઈ ગઈ છે. ફરિયાદ નંબર {code:ref} "
         "છે, સાચવીને રાખજો. મદદ માટે {phone} પર ફોન કરો."),
        ("travel_time",
         "બસ {time} ઊપડશે અને મુસાફરીમાં {quantity:2:14:d} "
         "કલાક લાગશે. મદદ માટે {phone} પર ફોન કરો."),
        ("emi_due",
         "તમારા ખાતામાં {amount:big} જમા થયા "
         "છે. તમારો આગલો હપ્તો {date}ના રોજ કપાશે."),
        ("delivery_eta",
         "તમારા પાર્સલનું વજન {quantity:1:20:d} કિલો "
         "છે. કુરિયરની પૂછપરછ માટે {phone} પર ફોન કરજો."),
        ("appointment", "તમારી આગલી મુલાકાત {date}ના રોજ છે. મદદ માટે {phone} પર ફોન કરો."),
        ("travel_time", "તમારી ટેક્સી {code:vehicle} બહાર ઊભી છે."),
        ("order_confirmation",
         "ગોડાઉનમાં {quantity:scale} થેલીઓ "
         "પડી છે. મદદ માટે {phone} પર ફોન કરો."),
    ],
    "en-IN": [
        ("bill_payment", "Your electricity bill is {amount}. For help, please call {phone}."),
        ("kyc_reference",
         "Your complaint number is {code:ref}. Please "
         "keep it safe. For help, please call {phone}."),
        ("travel_time",
         "The bus leaves at {time} and the journey takes "
         "{quantity:2:14:d} hours. For help, please call {phone}."),
        ("emi_due",
         "Your loan of {amount:big} has been "
         "approved. Your next payment is due on {date}."),
        ("delivery_eta",
         "Your parcel weighs {quantity:2:20:d} kilos. To "
         "change your delivery slot, please call {phone}."),
        ("appointment",
         "Your next dental check-up is on "
         "{date}. For help, please call {phone}."),
        ("travel_time", "Your cab {code:vehicle} is waiting at the main gate."),
        ("bill_payment",
         "We have received your payment of {amount}. "
         "Thank you. Your next payment is due on {date}."),
    ],
}
# Written for this set: ranges, percent signs, long numbers, case endings, and values in other places in the
# line. Nobody fluent has read these.
NEW = {
    "hi-IN": [
        ("delivery_eta",
         "आपका पार्सल {quantity:range} मिनट "
         "में पहुँचेगा, संपर्क नंबर {phone} है।"),
        ("appointment", "हमारा अधिकारी {date} को {time:range} के बीच आएगा।"),
        ("bill_payment",
         "मकान की मरम्मत का ख़र्च {amount:range} के बीच "
         "आएगा। सवाल हो तो {phone} पर कॉल करें।"),
        ("order_confirmation",
         "होटल की बुकिंग {date:range} की "
         "है, बुकिंग नंबर {code:ref} है।"),
        ("bill_payment",
         "इस बिल पर आपको {quantity:3:40:d}% "
         "की छूट मिली है, कुल राशि {amount} है।"),
        ("order_confirmation",
         "ऑर्डर नंबर {code:long} रद्द हो गया है, "
         "{amount} आपके खाते में लौटा दिए गए हैं।"),
        ("bank_balance", "खाता नंबर {code:long} में {amount} जमा हुए हैं।"),
        ("callback_number", "{phone} पर {name} से बात करके समय पक्का कर लीजिए।"),
        ("address_confirmation", "{address} वाली शाखा {time:9:11} खुलती है।"),
        ("callback_number", "आपकी शिकायत {code:ref} दर्ज है। हेल्पलाइन नंबर: {phone}।"),
        ("delivery_eta", "सामान लेने {address} आइए, काउंटर {time:16:20} तक खुला है।"),
        ("bill_payment", "{address} पर पानी की सप्लाई {date} को बंद रहेगी।"),
        ("travel_time", "आपकी सीट पक्की है। नाम {name}, बस {code:vehicle}, समय {time:6:22}।"),
        ("callback_number", "दुकान {time:9:11} के बाद खुलेगी। पूछताछ के लिए नंबर: {phone}।"),
        ("delivery_eta", "सामान {address} पर पहुँचा दिया है, लेने वाले का नाम {name}।"),
        ("callback_number", "{phone} आपका रजिस्टर्ड नंबर है न?"),
        ("appointment", "हमारे प्रतिनिधि {name} {date} को आपसे मिलेंगे।"),
        ("kyc_reference", "{name} जी, आपका बीमा {date:far} तक मान्य है।"),
    ],
    "mr-IN": [
        ("delivery_eta",
         "आपले पार्सल {quantity:range} मिनिटांत "
         "पोहोचेल, संपर्क क्रमांक {phone} आहे."),
        ("appointment", "आमचे कर्मचारी {date} रोजी {time:range} येतील."),
        ("bill_payment",
         "घराच्या दुरुस्तीचा खर्च {amount:range} "
         "येईल. शंका असल्यास {phone} वर बोला."),
        ("order_confirmation",
         "हॉटेलची नोंदणी {date:range} अशी "
         "आहे, नोंदणी क्रमांक {code:ref} आहे."),
        ("bill_payment",
         "या बिलावर आपल्याला {quantity:3:40:d}% "
         "सूट मिळाली आहे, एकूण रक्कम {amount} आहे."),
        ("order_confirmation",
         "ऑर्डर क्रमांक {code:long} रद्द झाला आहे, "
         "{amount} आपल्या खात्यात परत केले आहेत."),
        ("bank_balance", "खाते क्रमांक {code:long} मध्ये {amount} जमा झाले आहेत."),
        ("callback_number", "{phone} वर {name} यांच्याशी बोलून वेळ ठरवा."),
        ("address_confirmation", "{address} येथील शाखा {time:9:11} उघडते."),
        ("callback_number", "आपली तक्रार {code:ref} नोंदवली आहे. मदत क्रमांक: {phone}."),
        ("emi_due", "आपला {amount:1500:15000}चा हप्ता {date:past} रोजी जमा झाला आहे."),
        ("address_confirmation", "कार्यालय {time:16:20:bare} वाजेपर्यंत उघडे आहे, पत्ता {address}."),
        ("otp", "आपला ओटीपी {code:otp} आहे, तो {quantity:2:10} मिनिटांत संपेल."),
        ("otp", "आपला नवीन पिन {code:pin} आहे, तो कोणालाही सांगू नका."),
        ("bill_payment", "{address} येथे पाणीपुरवठा {date} रोजी बंद राहील."),
        ("delivery_eta", "सामान {address} येथे पोहोचवले आहे, घेणाऱ्याचे नाव {name}."),
        ("callback_number", "{phone} हा आपला नोंदणीकृत क्रमांक आहे ना?"),
        ("appointment", "आमचे प्रतिनिधी {name} {date} रोजी आपल्याला भेटतील."),
        ("kyc_reference", "{name} जी, आपला विमा {date:far} पर्यंत वैध आहे."),
        ("collections_reminder", "आपली {amount:500:9000}ची थकबाकी {date} पूर्वी भरा."),
    ],
    "gu-IN": [
        ("delivery_eta",
         "તમારું પાર્સલ {quantity:range} મિનિટમાં "
         "પહોંચશે, સંપર્ક નંબર {phone} છે."),
        ("appointment", "અમારા કર્મચારી {date}ના રોજ {time:range} આવશે."),
        ("bill_payment", "ઘરના સમારકામનો ખર્ચ {amount:range} થશે, પ્રશ્ન હોય તો {phone} પર પૂછો."),
        ("order_confirmation",
         "હોટેલનું બુકિંગ {date:range} માટે "
         "છે, બુકિંગ નંબર {code:ref} છે."),
        ("bill_payment", "આ બિલ પર તમને {quantity:3:40:d}% છૂટ મળી છે, કુલ રકમ {amount} છે."),
        ("order_confirmation",
         "ઓર્ડર નંબર {code:long} રદ થયો છે, "
         "{amount} તમારા ખાતામાં પાછા આપ્યા છે."),
        ("bank_balance", "ખાતા નંબર {code:long} માં {amount} જમા થયા છે."),
        ("callback_number", "{phone} પર {name} સાથે વાત કરીને સમય નક્કી કરો."),
        ("address_confirmation", "{address} વાળી શાખા {time:9:11:bare} વાગ્યાથી ખુલ્લી છે."),
        ("callback_number", "તમારી ફરિયાદ {code:ref} નોંધાઈ છે. હેલ્પલાઇન નંબર: {phone}."),
        ("emi_due", "તમારો {amount:1500:15000}નો હપ્તો {date:past}ના રોજ જમા થયો છે."),
        ("address_confirmation", "ઓફિસ {time:9:12:bare} વાગ્યાથી ખુલ્લી છે, સરનામું {address}."),
        ("otp", "તમારો ઓટીપી {code:otp} છે, તે {quantity:2:10} મિનિટ ચાલશે."),
        ("bill_payment", "{address} પર પાણી પુરવઠો {date}ના રોજ બંધ રહેશે."),
        ("delivery_eta", "સામાન {address} પર પહોંચાડ્યો છે, લેનારનું નામ {name}."),
        ("delivery_eta",
         "{name} જી, તમારું પાર્સલ {address} "
         "પરથી {time:10:18:bare} વાગ્યાથી મળશે."),
        ("delivery_eta", "પાણીનું ટેન્કર {time:7:18} {address} પર આવશે."),
        ("address_confirmation",
         "તમારું સરનામું {address} છે "
         "ને? ન હોય તો {phone} પર જણાવો."),
        ("callback_number", "{phone} તમારો નોંધાયેલો નંબર છે ને?"),
        ("appointment", "અમારા પ્રતિનિધિ {name} {date}ના રોજ તમને મળશે."),
        ("kyc_reference", "{name} જી, તમારો વીમો {date:far} સુધી માન્ય છે."),
        ("collections_reminder", "તમારી {amount:500:9000}ની બાકી રકમ {date} પહેલાં ભરો."),
    ],
    "en-IN": [
        ("delivery_eta",
         "Your parcel will arrive in {quantity:range} "
         "minutes. The contact number is {phone}."),
        ("appointment", "The technician will visit on {date}, {time:range}."),
        ("bill_payment", "The house repair will cost {amount:range}. For questions, call {phone}."),
        ("order_confirmation",
         "Your hotel booking is for "
         "{date:range}, booking number {code:ref}."),
        ("bill_payment", "You got {quantity:3:40:d}% off this bill. The total is {amount}."),
        ("order_confirmation",
         "Order number {code:long} is cancelled, "
         "and {amount} is back in your account."),
        ("bank_balance", "We have credited {amount} to account number {code:long}."),
        ("callback_number", "Please call {phone} and ask for {name}."),
        ("address_confirmation", "Our branch at {address} opens at {time:9:11}."),
        ("callback_number", "On {phone}, our team can help you until {time:16:21}."),
        ("travel_time", "Your driver today is {name}, in cab {code:vehicle}."),
        ("bill_payment", "At {address}, the water supply will be off on {date}."),
        ("otp", "Your OTP is {code:otp}, valid for {quantity:2:10} minutes."),
        ("callback_number", "We spoke to {name} on {date:past} about your claim."),
        ("address_confirmation", "We have {phone} as the number for {name}. Is it right?"),
        ("travel_time", "From {address}, the shuttle leaves at {time:6:21}."),
        ("bank_balance", "The card ending {code:last4} was charged {amount} on {date:past}."),
        ("delivery_eta",
         "The parcel for {name} weighs {quantity:2:20:d} "
         "kilos and will come by {time:10:20}."),
        ("delivery_eta", "We left {name}'s parcel at {address}."),
        ("appointment", "At {time:9:18} on {date}, our agent {name} will visit you."),
        ("callback_number", "{phone} is your registered number. Is that right?"),
        ("travel_time", "{address} is where the bus will stop at {time:6:21}."),
    ],
}
# Older sentences changed for this set: the clock word was in the wrong case. Nobody fluent has read these.
REWORDED = {
    "mr-b22": "आपला तक्रार क्रमांक तयार आहे. पुढील माहितीसाठी {phone} वर {time:9:18:bare} वाजल्यानंतर फोन करा.",
    "mr-t-callback_number-1": "तक्रारीबद्दल माहितीसाठी {phone} वर {time:9:18:bare} वाजल्यानंतर फोन करा.",
    "mr-t-emi_due-3": "आपला हप्ता {amount} जमा झाला नाही. {time:10:18:bare} वाजेपर्यंत खात्यात पैसे ठेवा.",
    "gu-b20": "મીઠાઈ લેવા {time:9:20:ob} પછી {address} પર પધારજો.",
    "gu-t-collections_reminder-3": "ઉધારી ચૂકવવા {time:10:20:ob} પહેલાં દુકાને આવજો, રકમ {amount} છે.",
}
# What fits each sentence. a: rupees, low:high, one for each amount in order ("big" is lakhs, "huge" lakhs or
# crores). d: past (2024 to 2026) or far (2028 to 2031); without it 2027. t: the hours it can be.
BILL = "150:6000"  # an amount no line below speaks of
FITS = """
hi-b01 a=500:25000 | hi-b02 a=big | hi-b03 a=500:9000 t=10:19 | hi-b04 a=1500:15000 | hi-b05 a=8000:45000
hi-b06 a=2000:20000 | hi-b08 a=150:8000 | hi-b10 a=150:60000 | hi-b11 a=huge d=past
hi-b12 a=100:990,1000:10000 | hi-b13 t=10:21 | hi-b15 t=9:20 | hi-b16 t=9:19 | hi-b17 t=7:18
hi-b18 t=9:19 | hi-b23 t=8:11 | hi-b27 t=5:23 | hi-b28 t=5:23 | hi-b29 d=far | hi-h3 t=5:23 | hi-h4 a=big
hi-t-collections_reminder-2 a=big | hi-t-collections_reminder-3 a=500:25000 t=9:19
hi-t-emi_due-1 a=1500:15000 | hi-t-emi_due-2 a=1500:20000 | hi-t-emi_due-3 a=1500:15000
hi-t-otp-2 a=150:8000 | hi-t-bank_balance-3 a=150:60000 | hi-t-delivery_eta-1 t=10:21
hi-t-delivery_eta-3 t=9:20 | hi-t-appointment-1 t=9:19 | hi-t-appointment-3 t=9:19
hi-t-callback_number-1 t=8:11 | hi-t-travel_time-2 t=5:23 | hi-t-travel_time-3 t=6:21
mr-h1 a=150:3000 | mr-h3 t=5:23 | mr-b01 a=500:8000 | mr-b02 a=big | mr-b03 a=150:4000
mr-b04 a=1500:20000 | mr-b05 a=5000:25000 | mr-b07 t=8:21 | mr-b09 a=50000:900000 | mr-b10 a=100:600
mr-b11 a=850:1150 t=8:18 | mr-b15 t=6:10 | mr-b16 t=9:19 | mr-b18 a=2000:45000 d=past | mr-b20 t=7:18
mr-b21 a=150:3000 | mr-b23 t=9:20 | mr-b26 t=5:23 | mr-b28 a=100:2500
mr-t-collections_reminder-1 a=500:8000 | mr-t-collections_reminder-2 a=big
mr-t-collections_reminder-3 a=150:4000 | mr-t-emi_due-1 a=1500:20000 | mr-t-emi_due-2 a=1500:20000
mr-t-emi_due-3 a=1500:15000 | mr-t-bank_balance-1 a=huge | mr-t-bank_balance-2 a=100:600
mr-t-bank_balance-3 a=150:60000 | mr-t-delivery_eta-1 a=850:1150 t=8:18 | mr-t-appointment-2 t=6:10
mr-t-bill_payment-1 a=300:1500 | mr-t-bill_payment-2 a=2000:45000 | mr-t-order_confirmation-2 a=150:3000
mr-t-order_confirmation-3 t=9:20 | mr-t-travel_time-1 t=5:23 | mr-t-travel_time-3 a=100:2500
gu-h3 t=5:23 | gu-h4 a=huge | gu-b01 a=big | gu-b02 a=500:9000 | gu-b03 a=1500:25000 | gu-b05 a=150:750
gu-b06 t=9:20 | gu-b08 a=big | gu-b09 a=150:60000 | gu-b10 a=100:900 | gu-b11 t=11:21 | gu-b13 t=9:17
gu-b14 t=9:17 | gu-b22 t=9:20 | gu-b26 t=5:23 | gu-b27 t=6:22 | gu-b28 d=far | gu-b30 d=past
gu-t-collections_reminder-1 a=big | gu-t-collections_reminder-2 a=500:9000
gu-t-collections_reminder-3 a=500:9000 | gu-t-emi_due-1 a=1500:25000 | gu-t-emi_due-3 a=150:750
gu-t-bank_balance-1 a=big | gu-t-bank_balance-2 a=150:60000 | gu-t-bank_balance-3 a=100:900
gu-t-delivery_eta-1 t=11:21 | gu-t-appointment-1 t=9:17 | gu-t-appointment-3 t=9:19
gu-t-callback_number-2 t=9:20 | gu-t-travel_time-1 t=5:23 | gu-t-travel_time-3 a=150:4000
gu-t-kyc_reference-1 d=far | gu-t-kyc_reference-3 d=past
en-h3 t=5:23 | en-h4 a=big | en-b01 a=500:9000 d=past | en-b02 a=big | en-b03 a=500:15000
en-b04 a=5000:60000 | en-b05 a=1500:20000 | en-b08 t=9:21 | en-b09 a=huge d=far | en-b10 a=100:3000
en-b12 t=9:20 | en-b14 t=9:18 | en-b15 t=9:18 | en-b16 t=9:18 | en-b17 a=200:9000 | en-b18 a=500:4000
en-b20 a=500:9000 | en-b22 t=9:19 | en-b23 t=7:10 | en-b26 t=5:23 | en-b29 d=far
en-t-collections_reminder-1 a=500:9000 d=past | en-t-collections_reminder-3 a=300:6000 t=12:21
en-t-emi_due-1 a=500:15000 | en-t-emi_due-2 a=5000:60000 | en-t-emi_due-3 a=1500:20000 | en-t-otp-3 t=9:21
en-t-bank_balance-1 a=huge d=far | en-t-bank_balance-2 a=100:3000 | en-t-bank_balance-3 a=150:9000
en-t-delivery_eta-2 t=9:20 | en-t-appointment-1 t=9:18 | en-t-appointment-3 t=9:18
en-t-bill_payment-1 a=200:9000 | en-t-bill_payment-2 a=500:4000 | en-t-order_confirmation-2 a=500:9000
en-t-callback_number-2 t=9:19 | en-t-callback_number-3 t=7:10 | en-t-travel_time-1 t=5:23
en-t-kyc_reference-1 d=far | en-t-kyc_reference-3 t=9:18
"""

# ---- word lists: those of natspeak.bench.data, the names in data/bench, and these

MORE_FIRST = {
    "hi-IN": "अमित प्रिया राहुल नेहा विकास रेखा संजय गीता मनोज पल्लवी",
    "mr-IN": "राहुल स्नेहा मंदार वैशाली नितीन सुजाता प्रसाद अर्चना गणेश मृणाल",
    "gu-IN": "જયેશ હેતલ કેતન દિપ્તી રમેશ નીતા વિપુલ આરતી મહેશ સોનલ",
    "en-IN": "Priya Thomas Meera Vikram Sana George Kavita Rohit Maria Suresh",
}
MORE_LAST = {
    "hi-IN": "शर्मा गुप्ता मिश्रा चौधरी राठी त्रिपाठी पांडेय अग्रवाल सोलंकी मल्होत्रा",
    "mr-IN": "कुलकर्णी देशमुख जाधव पाटील भोसले साठे कदम शिंदे मोरे आपटे",
    "gu-IN": "પટેલ શાહ દેસાઈ જોષી ત્રિવેદી મહેતા પરમાર ચૌહાણ સોની રાવલ",
    "en-IN": "Fernandes Menon Iyer Khan Mathew Kapoor Reddy D'Souza Bose Nair",
}
FLOORS = {
    "hi-IN": "पहली मंज़िल|दूसरी मंज़िल|तीसरी मंज़िल|गेट 3|काउंटर 2",
    "mr-IN": "पहिला मजला|दुसरा मजला|तिसरा मजला|फलाट 3|खिडकी 2",
    "gu-IN": "પહેલો માળ|બીજો માળ|ત્રીજો માળ|પ્લેટફોર્મ 3|બારી 2",
    "en-IN": "First Floor|Second Floor|Third Floor|Platform 3|Counter 2",
}
MORE_STREET = {
    "hi-IN": "सूरज भवन|पुराना बस अड्डा|बिजली घर|शांति कुंज|गांधी मार्ग",
    "mr-IN": "सूर्यकिरण इमारत|जुने बस स्थानक|वीज भवन|शांती निवास|गांधी मार्ग",
    "gu-IN": "સૂર્યકિરણ ભવન|જૂનું બસ સ્ટેશન|વીજ ભવન|શાંતિ નિવાસ|ગાંધી માર્ગ",
    "en-IN": "Sunrise Building|Old Bus Stand|Power House|Peace Villa|Gandhi Road",
}
MORE_AREA = {
    "hi-IN": "स्टेशन रोड|मंडी मार्ग|तालाब रोड|राम नगर|शिवपुरी",
    "mr-IN": "मंडई रस्ता|तलाव रस्ता|बाजार पेठ|राम नगर|शिवाजी चौक",
    "gu-IN": "બજાર રોડ|સ્ટેશન માર્ગ|સરોવર માર્ગ|રામ નગર|શિવપુર",
    "en-IN": "Temple Street|Market Street|Lake Road|Ram Nagar|Station Road",
}

CITY = {
    "hi-IN": "इंदौर|लखनऊ|जयपुर|पटना|भोपाल|रायपुर",
    "mr-IN": "पुणे|नाशिक|नागपूर|कोल्हापूर|सोलापूर|अकोला",
    "gu-IN": "સુરત|રાજકોટ|વડોદરા|ભાવનગર|જામનગર|આણંદ",
    "en-IN": "Pune|Bengaluru|Chennai|Kochi|Kolkata|Guwahati",
}
LANDMARK = {
    "hi-IN": "शिव मंदिर के पास|सरकारी अस्पताल के सामने|बस स्टैंड के पीछे|जामा मस्जिद के पास",
    "mr-IN": "शिव मंदिराजवळ|सरकारी रुग्णालयासमोर|बस स्थानकामागे|जामा मशिदीजवळ",
    "gu-IN": "શિવ મંદિર પાસે|સરકારી હોસ્પિટલ સામે|બસ સ્ટેન્ડ પાછળ|જામા મસ્જિદ પાસે",
    "en-IN": "near Shiv Temple|opposite City Hospital|behind the Bus Stand|near St Mary's Church",
}
# Names from more communities, kept whole so that first and last names fit.
FULL_NAMES = {
    "hi-IN": "आयशा सिद्दीकी|इमरान अंसारी|सलमा ख़ान|जोसेफ़ डिसूज़ा|हरप्रीत सिंह|गुरमीत कौर|लक्ष्मी अय्यर|मारिया फर्नांडिस"
             "|सुजाता वाल्मीकि|बिरसा मुंडा|देबाशीष चटर्जी|तेनज़िन भूटिया",
    "mr-IN": "आयेशा शेख|इम्रान मुल्ला|सलमा पठाण|जॉन डिसोझा|हरप्रीत सिंग|भीमराव कांबळे|लक्ष्मी अय्यर|मारिया फर्नांडिस"
             "|रमाबाई गायकवाड|सुरेश वळवी|नसीम तांबोळी|दीपा नायर",
    "gu-IN": "આયેશા શેખ|ઇમરાન પઠાણ|સલીમ વોરા|જોસેફ ડિસોઝા|હરપ્રીત સિંહ|લક્ષ્મી ઐયર|મારિયા ફર્નાન્ડિસ|રૂસ્તમ દારૂવાલા"
             "|નસીમ મન્સૂરી|મનુભાઈ મકવાણા|કાળીબેન રાઠવા|દીપા નાયર",
    "en-IN": "Ayesha Siddiqui|Harpreet Singh|Lakshmi Subramanian|Tenzin Bhutia|Mohammed Ansari|Gurpreet Kaur"
             "|Debashish Chatterjee|Lalrin Sailo|Sunita Kamble|Birsa Munda|Nasreen Shaikh|Venkatesh Rao",
}

# ---- written formats, and how many of the PER_KIND values of a block each should have

QUOTA = {
    "amount": {"round": 8, "plain": 6, "paise": 5, "no_comma": 1, "rs": 1, "slash_dash": 1},
    "date": {"slash": 7, "dash": 3, "day_month": 5, "day_month_year": 5, "short_month": 2},
    "date en": {"slash": 7, "dash": 2, "day_month": 3, "day_month_year": 4, "short_month": 2, "ordinal": 2,
                "month_first": 3},
    "time": {"day_part": 12, "whole_hour": 4, "clock_24": 4, "am_pm": 4},
    "phone": {"5_5": 8, "solid": 5, "3_3_4": 3, "4_3_3": 2, "plus_91": 3},
    "phone service": {"toll_free": 2, "landline": 1, "hyphen": 1},
    "code otp": {"digits_6": 4, "digits_3_3": 1, "digits_4": 1, "mixed_6": 1},
    "code pin": {"digits_4": 1},
    "code last4": {"last_four": 1},
    "code long": {"long_10": 1, "long_12": 1, "long_14": 1, "long_groups": 1},
    "code pincode": {"digits_6": 1, "digits_3_3": 1},
    "code vehicle": {"plate_spaces": 2, "plate_solid": 1, "plate_hyphens": 1},
    "code ref": {"hyphens_2": 2, "hyphens_4": 2, "prefix_digits": 2, "prefix_hyphen": 1, "mixed_9": 1},
    "address": {"house": 7, "floor": 4, "block": 4, "landmark": 5, "four_parts": 5},
}
SERVICE_PHONES = 4  # of a block's phone numbers: toll-free, landline or with a hyphen
# How many codes of each sort and how many amounts in lakhs a block holds; the other codes are references.
SORTS = {"code:long": 4, "code:last4": 2, "code:secret": 5, "code:pincode": 2, "code:vehicle": 4,
         "amount:big": 4}
# Said with a half or quarter word. The first ones come once in every language before any other.
ROUND_FIRST = (1500, 150, 2500)
ROUND = (250, 350, 450, 500, 750, 850, 1000, 1250, 2000, 2250, 3500, 4500, 5000, 5500, 7500, 8500, 9000,
         12500, 15000, 17500, 22500, 25000, 35000, 45000, 150000, 250000, 450000)
TO = {"hi-IN": " से ", "mr-IN": " ते ", "gu-IN": " થી ", "en-IN": " to "}
SCALES = {"lakh": 10**5, "crore": 10**7}
THOUSAND = {"hi-IN": "हज़ार", "mr-IN": "हजार", "gu-IN": "હજાર", "en-IN": "thousand"}


@dataclass(frozen=True)
class Shape:
    """One carrier sentence. `source` is templates, bench, heard, reworded or new."""

    id: str
    scenario: str
    text: str
    source: str

    def slots(self) -> list[tuple[str, str]]:
        return [s.partition(":")[::2] for s in re.findall(r"\{([^{}]+)\}", self.text)]

    def places(self) -> Counter:
        """Values by kind and by the third of the line they stand in (0, 1, 2), each as eight letters."""
        out, at = Counter(), 0
        whole = len(re.sub(r"\{[^{}]+\}", "x" * 8, self.text))
        for i, piece in enumerate(re.split(r"\{([^{}]+)\}", self.text)):
            if i % 2:
                out[piece.partition(":")[0], min(2, 3 * (at + 4) // whole)] += 1
            at += 8 if i % 2 else len(piece)
        return out

    def counts(self) -> Counter:
        """Values by kind and by the sorts of SORTS; a range is two."""
        out = Counter()
        for kind, arg in self.slots():
            out[kind] += 2 if arg.startswith("range") else 1
            sort = {"otp": "secret", "pin": "secret", "huge": "big"}.get(arg, arg)
            out[f"{kind}:{sort}"] += 1
        return out


def _bench_slot(kind: str, surface: str, value: str, scenario: str) -> str:
    """The slot a value of data/bench leaves behind: the same kind and size, any value."""
    if kind == "quantity":
        n = float(value)
        low = max(2, round(n / 2))
        return f"{{quantity:{low}:{max(low + 6, round(n * 1.8))}{':d' if '.' in value else ''}}}"
    if kind == "code":
        if " " in surface:
            arg = "vehicle"
        elif not value.isdigit() and scenario != "otp":
            arg = "ref"
        elif scenario == "address_confirmation":
            arg = "pincode"
        else:
            arg = "pin" if len(value) == 4 else "otp"
        return f"{{code:{arg}}}"
    return f"{{{kind}}}"


def _bench_shapes(language: str) -> list[Shape]:
    out = []
    for item in bench.load_items(language):
        text, at = "", 0
        whole = True
        for s in item.spans:
            surface = item.text[s.char_start : s.char_end]
            whole &= s.kind != "date" or not s.value.endswith("-00")  # a month alone fits no other sentence
            title = re.match(r"डॉक्टर ", surface) if s.kind == "name" else None
            text += item.text[at : s.char_start] + (title[0] if title else "")
            text += _bench_slot(s.kind.value, surface, s.value, item.scenario)
            at = s.char_end
        if whole:
            out.append(Shape(item.id, item.scenario, text + item.text[at:], "bench"))
    return out


def _fitted(shape: Shape, fits: dict[str, dict[str, str]]) -> Shape:
    """The sentence with its own range of rupees, years and hours in every slot that has none."""
    fit = fits.get(shape.id, {})
    amounts = iter(fit.get("a", "").split(",") if fit.get("a") else ())
    text = re.sub(r"\{amount(?::big)?\}", lambda m: f"{{amount:{next(amounts, BILL)}}}", shape.text)
    text = text.replace("{date}", f"{{date:{fit.get('d', 'next')}}}")
    text = text.replace("{time}", f"{{time:{fit.get('t', '8:20')}}}")
    if "bank_balance" in shape.scenario:  # four digits there are the last ones of an account or a card
        text = text.replace("{code:pin}", "{code:last4}")
    return replace(shape, text=text)


def shapes(language: str) -> list[Shape]:
    """Every carrier sentence of a language, none twice."""
    lang = language[:2]
    out = [Shape(f"{lang}-n{i}", s, t, "new") for i, (s, t) in enumerate(NEW[language], 1)]
    out += [Shape(f"{lang}-h{i}", s, t, "heard") for i, (s, t) in enumerate(HEARD[language], 1)]
    out += _bench_shapes(language)
    # The bare hour count of a journey may be a decimal.
    hours = re.compile(r"\{quantity:2:14\}")
    out += [Shape(f"{lang}-t-{scenario}-{i}", scenario, hours.sub("{quantity:2:14:d}", t), "templates")
            for scenario, texts in TEMPLATES[language].items() for i, t in enumerate(texts, 1)]
    fits = {name: dict(x.split("=") for x in settings) for name, *settings in
            (line.split() for line in re.split(r"[|\n]", FITS) if line.strip())}
    seen: set[str] = set()
    unique = []
    for s in out:
        words = re.sub(r"\{[^{}]+\}|[\s.,।;?]", "", s.text)
        if words not in seen and s.id not in LEFT_OUT:
            seen.add(words)
            if s.id in REWORDED:
                s = replace(s, text=REWORDED[s.id], source="reworded")
            unique.append(_fitted(s, fits))
    return unique


# The floor of the address is read into the code before it, with no word between them.
LEFT_OUT = frozenset({"mr-b12"})
# In every block: ranges, decimals, large counts, years other than 2027, and a case ending on an amount.
ALWAYS = re.compile(r":(?:d|scale|range|past|far)\}|\{amount[^{}]*\}(?:चा|ची|નો|ની)")
WANTED = {**dict.fromkeys(KINDS, PER_KIND), **SORTS}


def choose(pool: list[Shape], rng: random.Random, used: Counter) -> list[Shape]:
    """LINES shapes holding exactly the values of WANTED, none more than twice.

    A small integer program. A first use of a sentence is cheap, a second one dear, and one used in an earlier
    block dearer still. Every sentence that ALWAYS finds comes at least once. A kind of value
    that falls short of PLACE values in the first, middle or last third of its lines costs most of all.
    """
    n, counts, places = len(pool), [s.counts() for s in pool], [s.places() for s in pool]
    always = [bool(ALWAYS.search(s.text)) for s in pool]
    spots = [(k, third) for k in KINDS for third in range(3)]
    cost = [used[s.id] + rng.random() for s in pool]
    cost += [2 + used[s.id] + rng.random() for s in pool] + [5.0] * len(spots)
    none = [0] * len(spots)
    exact = [[c[k] for c in counts] * 2 + none for k in WANTED] + [[1] * (2 * n) + none]
    enough = [[p[spot] for p in places] * 2 + [int(spot == x) for x in spots] for spot in spots]
    want = [*WANTED.values(), LINES]
    found = milp(
        cost, integrality=[1] * len(cost),
        bounds=Bounds([*map(int, always), *[0] * (n + len(spots))], [1] * (2 * n) + [PLACE] * len(spots)),
        constraints=[LinearConstraint(exact, want, want), LinearConstraint(enough, PLACE, float("inf"))],
        options={"mip_rel_gap": 0.02},
    )
    if not found.success:
        raise RuntimeError("no choice of sentences gives the counts; change LINES")
    picked = [i % n for i in range(2 * n) if found.x[i] > 0.5]
    rng.shuffle(picked)
    used.update(pool[i].id for i in picked)
    return [pool[i] for i in picked]


def even(labels: list, vectors: list[list[int]], rng: random.Random, steps: int = 6000) -> list:
    """The labels dealt out again so that each has its share of everything the vectors count."""
    labels = list(labels)
    rng.shuffle(labels)
    names = sorted(set(labels))
    size, n = len(vectors[0]), len(labels)
    share = {x: labels.count(x) / n for x in names}
    want = {x: [share[x] * sum(v[k] for v in vectors) for k in range(size)] for x in names}
    have = {x: [sum(v[k] for v, y in zip(vectors, labels, strict=True) if y == x) for k in range(size)]
            for x in names}

    def miss(x: str, row: list[int]) -> float:
        return sum((h - w) ** 2 for h, w in zip(row, want[x], strict=True))

    for _ in range(steps):
        i, j = rng.randrange(n), rng.randrange(n)
        a, b = labels[i], labels[j]
        if a == b:
            continue
        row_a = [h - x + y for h, x, y in zip(have[a], vectors[i], vectors[j], strict=True)]
        row_b = [h + x - y for h, x, y in zip(have[b], vectors[i], vectors[j], strict=True)]
        if miss(a, row_a) + miss(b, row_b) <= miss(a, have[a]) + miss(b, have[b]):
            have[a], have[b] = row_a, row_b
            labels[i], labels[j] = b, a
    return labels


CUT = "\x1f"  # in a drawn text: the value ends here, what follows joins the two ends of a range


class Values:
    """Draws the values of one language, keeping each format near its quota."""

    def __init__(self, language: str, rng: random.Random):
        self.language, self.rng = language, rng
        self.words = bench._WORDS[language]
        self.done: dict[str, Counter] = defaultdict(Counter)
        self.rounds = list(ROUND_FIRST)
        self.service = False  # whether the next phone number is a service number
        names = [s.value.split() for i in bench.load_items(language) for s in i.spans if s.kind == "name"]
        names = [n for n in names if len(n) == 2]
        self.first = list(dict.fromkeys([*self.words["first"].split(), *(n[0] for n in names),
                                         *MORE_FIRST[language].split()]))
        self.last = list(dict.fromkeys([*self.words["last"].split(), *(n[1] for n in names),
                                        *MORE_LAST[language].split()]))
        self.street = [*self.words["street"], *MORE_STREET[language].split("|")]
        self.area = [*self.words["area"], *MORE_AREA[language].split("|")]

    def pick(self, key: str, allowed=lambda f: True) -> str:
        """The allowed format furthest behind its quota."""
        quota = {f: n for f, n in QUOTA[key].items() if allowed(f)}
        fmt = min(quota, key=lambda f: ((self.done[key][f] + 1) / quota[f], self.rng.random()))
        self.done[key][fmt] += 1
        return fmt

    def slot(self, kind: str, arg: str) -> list[tuple[str, str, str]]:
        """[(text, value, format)]. For a range, two of them."""
        if arg == "range":
            low, high = getattr(self, f"_{kind}_range")()
            return [(*low, "range_low"), (*high, "range_high")]
        return [getattr(self, f"_{kind}")(arg)]

    def _joint(self) -> str:
        """What stands between the ends of a range: a hyphen or the word for "to"."""
        return CUT + ("-" if self.rng.random() < 0.5 else TO[self.language])

    # -- amounts

    def _amount(self, arg: str) -> tuple[str, str, str]:
        rng = self.rng
        if arg in ("big", "huge"):
            unit = "crore" if arg == "huge" and rng.random() < 0.5 else "lakh"
            if rng.random() < 0.6:
                hundredths = rng.randrange(105, 995, 5)
                number = f"{hundredths / 100:.2f}".rstrip("0").rstrip(".")
                return f"₹{number} {self.words[unit]}", str(hundredths * SCALES[unit] // 100), f"scale_{unit}"
            rupees = rng.randrange(105, 995, 5) * SCALES[unit] // 100
            if rng.random() < 0.3:
                rupees += rng.randrange(1, 1000)
            return f"₹{group_indian(rupees)}", str(rupees), f"{unit}_digits"
        low, high = map(int, arg.split(":"))
        rounds = [n for n in ROUND if low <= n <= high]
        fmt = self.pick("amount", lambda f: f != "round" or rounds)
        if fmt == "round":
            first = next((n for n in self.rounds if low <= n <= high), None)
            if first:
                self.rounds.remove(first)
            rupees = first or rng.choice(rounds)
        else:
            rupees = rng.randrange(low, high + 1)
        if fmt == "paise":
            paise = f"{rng.randrange(1, 100):02d}"
            return f"₹{group_indian(rupees)}.{paise}", f"{rupees}.{paise}", fmt
        text = {"no_comma": f"₹{rupees}", "rs": f"Rs. {group_indian(rupees)}",
                "slash_dash": f"₹{group_indian(rupees)}/-"}.get(fmt, f"₹{group_indian(rupees)}")
        return text, str(rupees), fmt

    def _amount_range(self) -> list[tuple[str, str]]:
        joint = self._joint()
        sign = "" if joint.endswith("-") else "₹"
        if self.rng.random() < 0.3:
            low = self.rng.randrange(1, 8)
            high = low + self.rng.randrange(1, 3)
            return [(f"₹{low}{joint}", str(low * 10**5)), (f"{high} {self.words['lakh']}", str(high * 10**5))]
        low = self.rng.randrange(500, 6000, 500)
        high = low + self.rng.choice((500, 1000, 1500))
        return [(f"₹{group_indian(low)}{joint}", str(low)), (f"{sign}{group_indian(high)}", str(high))]

    # -- dates

    def _day(self, when: str) -> dt.date:
        """Half of the dates can be misread with day and month swapped."""
        years = {"past": (2024, 2025, 2026), "far": (2028, 2029, 2030, 2031)}.get(when, (2027,))
        year = self.rng.choice(years)
        if self.rng.random() < 0.5:
            return dt.date(year, self.rng.randrange(1, 13), self.rng.randrange(1, 13))
        return dt.date(year, 1, 1) + dt.timedelta(days=self.rng.randrange(355))

    def _date(self, arg: str) -> tuple[str, str, str]:
        fmt = self.pick("date en" if self.language == "en-IN" else "date")
        day = self._day(arg)
        month, d = self.words["months"].split()[day.month - 1], day.day
        nth = {1: "st", 2: "nd", 3: "rd"}.get(d % 10 if d // 10 != 1 else 0, "th")
        text = {
            "slash": f"{day:%d/%m/%Y}", "dash": f"{day:%d-%m-%Y}", "day_month": f"{d} {month}",
            "day_month_year": f"{d} {month} {day.year}",
            "short_month": f"{d} {MONTHS_EN[day.month - 1]} {day.year}",
            "ordinal": f"{d}{nth} {month}", "month_first": f"{month} {d}, {day.year}",
        }[fmt]
        yearless = fmt in ("day_month", "ordinal")
        return text, f"0000-{day:%m-%d}" if yearless else day.isoformat(), fmt

    def _date_range(self) -> list[tuple[str, str]]:
        month, low = self.rng.randrange(1, 13), self.rng.randrange(1, 25)
        high = low + self.rng.randrange(2, 5)
        name = self.words["months"].split()[month - 1]
        return [(f"{low}{self._joint()}", f"0000-{month:02d}-{low:02d}"),
                (f"{high} {name}", f"0000-{month:02d}-{high:02d}")]

    # -- times

    def _part(self, hour: int) -> str:
        parts = bench._DAYPARTS[self.language][0]
        return parts[0 if hour < 4 else 1 if hour < 12 else 2 if hour < 16 else 3 if hour < 20 else 4]

    def _time(self, arg: str) -> tuple[str, str, str]:
        """`arg` is LOW:HIGH hours, HIGH left out, and what is odd about the clock word: "bare", it follows
        in the sentence with an ending of its own, or "ob", Gujarati વાગ્યા."""
        rng, english = self.rng, self.language == "en-IN"
        low, high, *case = arg.split(":")
        low, high, case = int(low), int(high), case[0] if case else ""
        fmt = self.pick("time", lambda f: not (
            (f == "clock_24" and high < 15) or (f == "am_pm" and case)))
        hour = rng.randrange(max(low, 13) if fmt == "clock_24" else low, high)
        minute = 0
        if fmt != "whole_hour":
            minute = rng.randrange(5, 60, 5) if rng.random() < 0.7 else rng.choice(
                [m for m in range(1, 60) if m % 5])
        twelve, half = (hour - 1) % 12 + 1, "AM" if hour < 12 else "PM"
        suffix = "" if english else {
            "": " " + bench._DAYPARTS[self.language][1], "bare": "",
            "ob": " વાગ્યા"}[case]
        value = f"{hour:02d}:{minute:02d}"
        if fmt == "clock_24":
            text = f"{hour}:{minute:02d}{suffix}"
        elif fmt == "whole_hour":
            text = f"{twelve} {half}" if english else f"{self._part(hour)} {twelve}{suffix}"
        elif fmt == "am_pm" and english:
            text = f"{twelve}.{minute:02d} {half.lower()}"
        elif fmt == "am_pm":  # Hindi goes on without a clock word; Marathi and Gujarati keep theirs
            text = f"{twelve}:{minute:02d} {half}" + ("" if self.language == "hi-IN" else suffix)
        elif english:
            text = f"{twelve}:{minute:02d} {half}"
        else:
            text = f"{self._part(hour)} {twelve}:{minute:02d}{suffix}"
        return text, value, "am_pm_dot" if english and fmt == "am_pm" else fmt

    def _time_range(self) -> list[tuple[str, str]]:
        low = self.rng.choice((8, 9, 16, 17))
        high, minute = low + 2, self.rng.choice((0, 0, 30))
        a, b = ((h - 1) % 12 + 1 for h in (low, high))
        a, b = (f"{h}:{minute}" if minute else str(h) for h in (a, b))
        joint = self._joint()
        first, last = (f"{a}{joint}", f"{b} {'AM' if low < 12 else 'PM'}") if self.language == "en-IN" else (
            f"{self._part(low)} {a}{joint}", f"{b} {bench._DAYPARTS[self.language][1]}")
        return [(first, f"{low:02d}:{minute:02d}"), (last, f"{high:02d}:{minute:02d}")]

    # -- phones and codes

    def _phone(self, arg: str) -> tuple[str, str, str]:
        rng, fmt = self.rng, self.pick("phone service" if self.service else "phone")
        if fmt == "toll_free":
            n = "1800" + bench._digits(rng, rng.choice((6, 7)))
            return f"{n[:4]} {n[4:7]} {n[7:]}", n, fmt
        if fmt == "landline":
            code = rng.choice(("022", "020", "079", "080", "011"))
            n = code + rng.choice("24") + bench._digits(rng, 7)
            return f"{n[:3]} {n[3:7]} {n[7:]}", n, fmt
        n = rng.choice("6789") + bench._digits(rng, 9)
        text = {"solid": n, "3_3_4": f"{n[:3]} {n[3:6]} {n[6:]}", "4_3_3": f"{n[:4]} {n[4:7]} {n[7:]}",
                "plus_91": f"+91 {n[:5]} {n[5:]}", "hyphen": f"{n[:5]}-{n[5:]}"}.get(fmt, f"{n[:5]} {n[5:]}")
        return text, n, fmt

    def _code(self, arg: str) -> tuple[str, str, str]:
        rng, fmt = self.rng, self.pick(f"code {arg}")

        def digits(n: int) -> str:
            return bench._digits(rng, n)

        def letters(n: int) -> str:  # never "RS": before a figure the scorer reads it as rupees
            while (drawn := bench._letters(rng, n)) == "RS":
                pass
            return drawn

        if arg == "long":
            code = str(rng.randrange(1, 6)) + digits(11 if fmt == "long_groups" else int(fmt[5:]) - 1)
            joint = rng.choice(" -")
            text = joint.join((code[:4], code[4:8], code[8:])) if fmt == "long_groups" else code
            return text, code, fmt
        if fmt.startswith("digits") or fmt == "last_four":
            code = digits(4) if fmt in ("digits_4", "last_four") else str(rng.randrange(1, 9)) + digits(5)
            return (f"{code[:3]} {code[3:]}" if fmt == "digits_3_3" else code), code, fmt
        if fmt.startswith("plate"):
            parts = [rng.choice(("MH", "GJ", "KA", "UP", "DL")), digits(2), letters(2), digits(4)]
            joint = {"plate_spaces": " ", "plate_solid": "", "plate_hyphens": "-"}[fmt]
        elif fmt == "mixed_6":
            parts, joint = [letters(1), digits(1), letters(1), digits(1), letters(1), digits(1)], ""
        elif fmt == "mixed_9":
            parts, joint = [letters(2), digits(2), letters(1), digits(4)], ""
        elif fmt == "hyphens_2":
            parts, joint = [letters(2), digits(2) + letters(1), digits(4)], "-"
        elif fmt == "hyphens_4":
            parts, joint = [letters(2), digits(1) + letters(1) + digits(1) + letters(1), digits(4)], "-"
        else:
            parts = [rng.choice(("REF", "TKT", "CRN", "FRN", "GRV")), digits(5)]
            joint = "-" if fmt == "prefix_hyphen" else ""
        return joint.join(parts), "".join(parts), fmt

    # -- quantities

    def _quantity(self, arg: str) -> tuple[str, str, str]:
        rng = self.rng
        if arg == "scale":
            unit = rng.choice(("lakh", "thousand"))
            tenths = rng.randrange(11, 95)
            size = SCALES.get(unit, 1000)
            word = self.words["lakh"] if unit == "lakh" else THOUSAND[self.language]
            number = f"{tenths / 10:g}"
            return f"{number} {word}", str(tenths * size // 10), "scale"
        low, high, *decimal = arg.split(":")
        whole = rng.randint(int(low), int(high))
        if decimal and rng.random() < 0.8:
            half = rng.random() < 0.6
            part = rng.choice((".5", ".5", ".25", ".75") if half else [f".{i}" for i in "12346789"])
            return f"{whole}{part}", f"{whole}{part}", "half_quarter" if half else "decimal"
        return group_indian(whole), str(whole), "whole_comma" if whole > 999 else "whole"

    def _quantity_range(self) -> list[tuple[str, str]]:
        low = self.rng.randrange(5, 50, 5)
        return [(f"{low}{self._joint()}", str(low)), (str(low + 5), str(low + 5))]

    # -- names and addresses

    def _name(self, arg: str) -> tuple[str, str, str]:
        if self.rng.random() < 0.35:
            text = self.rng.choice(FULL_NAMES[self.language].split("|"))
        else:
            text = f"{self.rng.choice(self.first)} {self.rng.choice(self.last)}"
        return text, text, "two_words"

    def _address(self, arg: str) -> tuple[str, str, str]:
        rng, fmt = self.rng, self.pick("address")
        houses, city = self.words["house"].split(), rng.choice(CITY[self.language].split("|"))
        house = f"{rng.choice(houses)} {rng.randrange(2, 999)}"
        if fmt == "landmark":
            parts = [house, rng.choice(LANDMARK[self.language].split("|")), city]
        else:
            if fmt == "floor":
                house = rng.choice(FLOORS[self.language].split("|"))
            elif fmt == "block":
                house = f"{rng.choice(houses)} {rng.choice('ABCD')}-{rng.randrange(101, 999)}"
            parts = [house, rng.choice(self.street), rng.choice(self.area)]
            parts += [city] if fmt == "four_parts" else []
        text = ", ".join(parts)
        return text, text, fmt


def fill(shape: Shape, values: Values, language: str) -> tuple[str, list[dict], list[str]]:
    """The line, its spans and the format tags."""
    text, spans, tags = "", [], []
    for i, piece in enumerate(re.split(r"\{([^{}]+)\}", shape.text)):
        if i % 2 == 0:  # Marathi and Gujarati join a case ending to a word, not to a figure
            joined = language in ("mr-IN", "gu-IN") and spans and text and not text[-1].isdigit()
            ending = bench._POSTPOSITION.match(piece) or piece.startswith(" पासून ")
            text += piece[1:] if joined and ending else piece
            continue
        kind, _, arg = piece.partition(":")
        for drawn, value, fmt in values.slot(kind, arg):
            surface, _, joint = drawn.partition(CUT)
            tags.append(f"{len(spans)}:{kind}:{fmt}")
            spans.append({"kind": kind, "char_start": len(text), "char_end": len(text) + len(surface),
                          "value": value})
            if fmt in ("slash", "dash") and int(value[8:]) <= 12 and value[5:7] != value[8:]:
                tags.append("date_swap")
            text += surface + joint
    return text, spans, tags


# Whose number it is, where the sentence says so without a name in it: these get no service number.
OWN_PHONE = frozenset("hi-b07 hi-n16 mr-n17 gu-n19 en-n21 en-b13 en-t-delivery_eta-3".split())


def _serves(shape: Shape) -> bool:
    return "{phone}" in shape.text and not re.search(r"\{name\}|:vehicle", shape.text) and (
        shape.id not in OWN_PHONE)


def build(language: str, blocks: int, seed: int = SEED) -> list[BenchItem]:
    """`blocks` blocks of a language. The first blocks are the same however many are asked for."""
    pool, used, seen, out = shapes(language), Counter(), set(), []
    for block in range(1, blocks + 1):
        rng = random.Random(f"{language}:{seed}:{block}")
        values = Values(language, rng)
        chosen = choose(pool, rng, used)
        kinds = [[c[k] for k in KINDS] for c in (s.counts() for s in chosen)]
        half = even([0, 1] * (LINES // 2), kinds, rng)  # the first half of a block is a fair sample of it
        order = sorted(range(LINES), key=lambda i: half[i])
        chosen, kinds = [chosen[i] for i in order], [kinds[i] for i in order]
        voices = even([v + 1 for v in range(VOICES)] * (LINES // VOICES), kinds, rng)
        by_voice = [k + [int(v == x + 1) for x in range(VOICES)] for k, v in zip(kinds, voices, strict=True)]
        paces = even(list(PACES) * (LINES // len(PACES)), by_voice, rng)
        service = set(rng.sample([i for i, s in enumerate(chosen) if _serves(s)], SERVICE_PHONES))
        for i, shape in enumerate(chosen):
            values.service = i in service
            while True:
                text, spans, tags = fill(shape, values, language)
                if text not in seen:
                    break
            seen.add(text)
            out.append(BenchItem(
                id=f"ev-{language[:2]}-{len(out) + 1:04d}", language=language, text=text, spans=spans,
                scenario=shape.scenario, needs_native_review=True,
                tags=[f"block:{block}", f"shape:{shape.id}", *dict.fromkeys(tags), f"voice:{voices[i]}",
                      f"pace:{paces[i]}"],
            ))
    return out


def dump(items: list[BenchItem]) -> str:
    return "".join(json.dumps(i.model_dump(mode="json"), ensure_ascii=False) + "\n" for i in items)


def card(sets: dict[str, list[BenchItem]], size: str, seed: int) -> str:
    """README.md: what is in the set, counted from the lines themselves."""
    langs = list(sets)
    lines = sum(map(len, sets.values()))
    values = sum(len(i.spans) for items in sets.values() for i in items)
    head = "| | " + " | ".join(langs) + " |\n| --- |" + " --- |" * len(langs) + "\n"
    kinds = {x: Counter(s.kind.value for i in items for s in i.spans) for x, items in sets.items()}
    formats: dict[str, dict[tuple[str, str], int]] = {}
    for x, items in sets.items():
        formats[x] = Counter(tuple(t.split(":")[1:]) for i in items for t in i.tags if re.match(r"\d:", t))
    keys = sorted({k for f in formats.values() for k in f}, key=lambda k: (KINDS.index(k[0]), k[1]))
    pools = {x: {s.id: s for s in shapes(x)} for x in langs}
    sources = {x: Counter(pools[x][t[6:]].source for i in items for t in i.tags if t.startswith("shape:"))
               for x, items in sets.items()}
    distinct = {x: Counter(s.source for s in pools[x].values()
                           if any(f"shape:{s.id}" in i.tags for i in items)) for x, items in sets.items()}

    def row(name: str, cell) -> str:
        return f"| {name} | " + " | ".join(str(cell(x)) for x in langs) + " |\n"

    out = f"""# Evaluation set, {size} size

Written by `scripts/build_evalset.py` (seed {seed}); do not edit by hand. {lines} lines, {values} values.
The plan it is for: `docs/eval-plan.md`. Freeze it before a run and change nothing after.

**Everything here is invented.** A phone number here could belong to someone: never dial or message one.

- Schema: `BenchItem` in `src/natspeak/bench/data.py`, the same as `data/bench/`.
- Each block of {LINES} lines a language holds exactly {PER_KIND} values of each kind.
- The first {LINES} lines of a file are the small size, so `--n {LINES}` picks it.
- Tags on a line: its block, its carrier sentence, the written format of each value, a voice slot and a speed.

## Values by kind

{head}"""
    for k in KINDS:
        out += row(k, lambda x, k=k: kinds[x][k])
    out += row("all values", lambda x: sum(kinds[x].values())) + row("lines", lambda x: len(sets[x]))
    out += row("dates that can be swapped", lambda x: sum("date_swap" in i.tags for i in sets[x]))

    def many(x: str, kind: str, test) -> int:
        return sum(test(s.value) for i in sets[x] for s in i.spans if s.kind == kind)

    out += row("amounts of a lakh or more", lambda x: many(x, "amount", lambda v: float(v) >= 10**5))
    out += row("round amounts under a lakh (multiples of 50)",
               lambda x: many(x, "amount", lambda v: float(v) % 50 == 0 and float(v) < 10**5))
    out += row("dates in another year than 2027",
               lambda x: many(x, "date", lambda v: v[:4] not in ("0000", "2027")))
    out += "\n## Where in the line: first, middle and last third of the sentence\n\n" + head
    for k in KINDS:
        spots = {x: Counter() for x in langs}
        for x in langs:
            for i in sets[x]:
                spots[x].update(pools[x][i.tags[1][6:]].places())
        out += row(k, lambda x, k=k, spots=spots: ", ".join(str(spots[x][k, t]) for t in range(3)))
    out += "\n## Values by written format\n\n" + head.replace("| |", "| Kind, format |", 1)
    for k in keys:
        out += row(" ".join(k), lambda x, k=k: formats[x][k])
    out += "\n## Carrier sentences: different sentences (lines made from them)\n\n" + head
    names = {"templates": "`bench/templates.py`, read by nobody fluent", "bench": "lines of `data/bench`",
             "heard": "sentences heard on the listening pages", "new": "new, read by nobody fluent",
             "reworded": "reworded for this set, read by nobody fluent"}
    for source, name in names.items():
        out += row(name, lambda x, s=source: f"{distinct[x][s]} ({sources[x][s]})")
    out += row("most lines from one sentence", lambda x: max(
        Counter(t for i in sets[x] for t in i.tags if t.startswith("shape:")).values()))
    out += "\n## The narrators\n\nThe voice slots on Sarvam `bulbul:v4-flash`, the same in every language.\n"
    out += "Our choice by default. Slot 1 is the model's own default voice.\n\n"
    out += "".join(f"- `voice:{n}`: `{name}`\n" for n, name in enumerate(VOICE_NAMES, 1))
    out += "\n## New and reworded sentences\n\n"
    out += "Written or changed for this set. **Nobody fluent has read them.**\n"
    for x in langs:
        mine = [s for s in pools[x].values() if s.source in ("new", "reworded")]
        out += "\n" + "".join(f"- {s.id}: {s.text}\n" for s in mine)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--size", choices=SIZES, default="middle")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sets = {x: build(x, SIZES[args.size], args.seed) for x in LANGUAGES}
    for language, items in sets.items():
        (args.out / f"{language[:2]}.jsonl").write_text(dump(items), encoding="utf-8")
    (args.out / "README.md").write_text(card(sets, args.size, args.seed), encoding="utf-8")
    print(f"{args.out}: {sum(map(len, sets.values()))} lines, "
          f"{sum(len(i.spans) for items in sets.values() for i in items)} values")


if __name__ == "__main__":
    main()
