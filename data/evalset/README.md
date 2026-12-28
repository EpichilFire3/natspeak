# Evaluation set, middle size

Written by `scripts/build_evalset.py` (seed 20261228); do not edit by hand. 672 lines, 1600 values.
The plan it is for: `docs/eval-plan.md`. Freeze it before a run and change nothing after.

**Everything here is invented.** A phone number here could belong to someone: never dial or message one.

- Schema: `BenchItem` in `src/voice_ai/bench/data.py`, the same as `data/bench/`.
- Each block of 84 lines a language holds exactly 25 values of each kind.
- The first 84 lines of a file are the small size, so `--n 84` picks it.
- Tags on a line: its block, its carrier sentence, the written format of each value, a voice slot and a speed.

## Values by kind

| | hi-IN | mr-IN | gu-IN | en-IN |
| --- | --- | --- | --- | --- |
| amount | 50 | 50 | 50 | 50 |
| date | 50 | 50 | 50 | 50 |
| time | 50 | 50 | 50 | 50 |
| phone | 50 | 50 | 50 | 50 |
| code | 50 | 50 | 50 | 50 |
| quantity | 50 | 50 | 50 | 50 |
| name | 50 | 50 | 50 | 50 |
| address | 50 | 50 | 50 | 50 |
| all values | 400 | 400 | 400 | 400 |
| lines | 168 | 168 | 168 | 168 |
| dates that can be swapped | 13 | 16 | 11 | 11 |
| amounts of a lakh or more | 8 | 8 | 12 | 10 |
| round amounts under a lakh (multiples of 50) | 19 | 18 | 18 | 18 |
| dates in another year than 2027 | 5 | 4 | 7 | 15 |

## Where in the line: first, middle and last third of the sentence

| | hi-IN | mr-IN | gu-IN | en-IN |
| --- | --- | --- | --- | --- |
| amount | 15, 21, 12 | 10, 32, 6 | 12, 24, 10 | 11, 25, 12 |
| date | 14, 22, 12 | 11, 25, 10 | 1, 33, 12 | 10, 12, 24 |
| time | 13, 21, 14 | 12, 10, 24 | 12, 12, 22 | 8, 9, 31 |
| phone | 12, 4, 34 | 4, 15, 31 | 4, 4, 42 | 7, 10, 33 |
| code | 24, 13, 13 | 20, 20, 10 | 24, 18, 8 | 17, 21, 12 |
| quantity | 15, 21, 12 | 8, 32, 8 | 18, 22, 6 | 12, 24, 12 |
| name | 39, 7, 4 | 40, 6, 4 | 41, 5, 4 | 34, 8, 8 |
| address | 17, 17, 16 | 12, 11, 27 | 15, 12, 23 | 10, 6, 34 |

## Values by written format

| Kind, format | hi-IN | mr-IN | gu-IN | en-IN |
| --- | --- | --- | --- | --- |
| amount crore_digits | 0 | 1 | 0 | 0 |
| amount lakh_digits | 1 | 5 | 4 | 1 |
| amount no_comma | 1 | 0 | 2 | 0 |
| amount paise | 9 | 9 | 8 | 9 |
| amount plain | 10 | 12 | 10 | 10 |
| amount range_high | 2 | 2 | 4 | 2 |
| amount range_low | 2 | 2 | 4 | 2 |
| amount round | 15 | 14 | 14 | 15 |
| amount rs | 1 | 2 | 0 | 2 |
| amount scale_crore | 0 | 0 | 0 | 2 |
| amount scale_lakh | 7 | 2 | 4 | 5 |
| amount slash_dash | 2 | 1 | 0 | 2 |
| date dash | 6 | 6 | 6 | 4 |
| date day_month | 10 | 8 | 10 | 6 |
| date day_month_year | 10 | 10 | 9 | 8 |
| date month_first | 0 | 0 | 0 | 5 |
| date ordinal | 0 | 0 | 0 | 3 |
| date range_high | 2 | 4 | 4 | 4 |
| date range_low | 2 | 4 | 4 | 4 |
| date short_month | 4 | 4 | 4 | 2 |
| date slash | 16 | 14 | 13 | 14 |
| time am_pm | 7 | 6 | 6 | 0 |
| time am_pm_dot | 0 | 0 | 0 | 6 |
| time clock_24 | 8 | 8 | 7 | 8 |
| time day_part | 24 | 22 | 23 | 24 |
| time range_high | 2 | 4 | 4 | 2 |
| time range_low | 2 | 4 | 4 | 2 |
| time whole_hour | 7 | 6 | 6 | 8 |
| phone 3_3_4 | 6 | 6 | 6 | 6 |
| phone 4_3_3 | 4 | 4 | 4 | 4 |
| phone 5_5 | 16 | 16 | 16 | 16 |
| phone hyphen | 2 | 2 | 2 | 2 |
| phone landline | 2 | 2 | 2 | 2 |
| phone plus_91 | 6 | 6 | 6 | 6 |
| phone solid | 10 | 10 | 10 | 10 |
| phone toll_free | 4 | 4 | 4 | 4 |
| code digits_3_3 | 2 | 3 | 2 | 2 |
| code digits_4 | 2 | 0 | 4 | 4 |
| code digits_6 | 9 | 10 | 8 | 8 |
| code hyphens_2 | 4 | 4 | 4 | 4 |
| code hyphens_4 | 4 | 4 | 4 | 4 |
| code last_four | 4 | 4 | 4 | 4 |
| code long_10 | 2 | 2 | 2 | 2 |
| code long_12 | 2 | 2 | 2 | 2 |
| code long_14 | 2 | 2 | 2 | 2 |
| code long_groups | 2 | 2 | 2 | 2 |
| code mixed_6 | 1 | 1 | 0 | 0 |
| code mixed_9 | 2 | 2 | 2 | 2 |
| code plate_hyphens | 2 | 2 | 2 | 2 |
| code plate_solid | 2 | 2 | 2 | 2 |
| code plate_spaces | 4 | 4 | 4 | 4 |
| code prefix_digits | 4 | 4 | 4 | 4 |
| code prefix_hyphen | 2 | 2 | 2 | 2 |
| quantity decimal | 4 | 4 | 3 | 8 |
| quantity half_quarter | 6 | 6 | 7 | 7 |
| quantity range_high | 2 | 2 | 4 | 2 |
| quantity range_low | 2 | 2 | 4 | 2 |
| quantity scale | 3 | 0 | 2 | 0 |
| quantity whole | 33 | 31 | 30 | 31 |
| quantity whole_comma | 0 | 5 | 0 | 0 |
| name two_words | 50 | 50 | 50 | 50 |
| address block | 8 | 8 | 8 | 8 |
| address floor | 8 | 8 | 8 | 8 |
| address four_parts | 10 | 10 | 10 | 10 |
| address house | 14 | 14 | 14 | 14 |
| address landmark | 10 | 10 | 10 | 10 |

## Carrier sentences: different sentences (lines made from them)

| | hi-IN | mr-IN | gu-IN | en-IN |
| --- | --- | --- | --- | --- |
| `bench/templates.py`, read by nobody fluent | 23 (46) | 14 (37) | 8 (17) | 11 (29) |
| lines of `data/bench` | 24 (55) | 19 (64) | 22 (74) | 22 (64) |
| sentences heard on the listening pages | 8 (17) | 5 (14) | 5 (10) | 3 (9) |
| new, read by nobody fluent | 18 (50) | 16 (50) | 20 (59) | 21 (66) |
| reworded for this set, read by nobody fluent | 0 (0) | 1 (3) | 2 (8) | 0 (0) |
| most lines from one sentence | 4 | 4 | 4 | 4 |

## The narrators

The voice slots on Sarvam `bulbul:v4-flash`, the same in every language.
Our choice by default. Slot 1 is the model's own default voice.

- `voice:1`: `shubh_enhi_ads`
- `voice:2`: `aparna_hi_customer`
- `voice:3`: `ratan_hi_customer_expressive`
- `voice:4`: `simran_en_customer`

## New and reworded sentences

Written or changed for this set. **Nobody fluent has read them.**

- hi-n1: आपका पार्सल {quantity:range} मिनट में पहुँचेगा, संपर्क नंबर {phone} है।
- hi-n2: हमारा अधिकारी {date:next} को {time:range} के बीच आएगा।
- hi-n3: मकान की मरम्मत का ख़र्च {amount:range} के बीच आएगा। सवाल हो तो {phone} पर कॉल करें।
- hi-n4: होटल की बुकिंग {date:range} की है, बुकिंग नंबर {code:ref} है।
- hi-n5: इस बिल पर आपको {quantity:3:40:d}% की छूट मिली है, कुल राशि {amount:150:6000} है।
- hi-n6: ऑर्डर नंबर {code:long} रद्द हो गया है, {amount:150:6000} आपके खाते में लौटा दिए गए हैं।
- hi-n7: खाता नंबर {code:long} में {amount:150:6000} जमा हुए हैं।
- hi-n8: {phone} पर {name} से बात करके समय पक्का कर लीजिए।
- hi-n9: {address} वाली शाखा {time:9:11} खुलती है।
- hi-n10: आपकी शिकायत {code:ref} दर्ज है। हेल्पलाइन नंबर: {phone}।
- hi-n11: सामान लेने {address} आइए, काउंटर {time:16:20} तक खुला है।
- hi-n12: {address} पर पानी की सप्लाई {date:next} को बंद रहेगी।
- hi-n13: आपकी सीट पक्की है। नाम {name}, बस {code:vehicle}, समय {time:6:22}।
- hi-n14: दुकान {time:9:11} के बाद खुलेगी। पूछताछ के लिए नंबर: {phone}।
- hi-n15: सामान {address} पर पहुँचा दिया है, लेने वाले का नाम {name}।
- hi-n16: {phone} आपका रजिस्टर्ड नंबर है न?
- hi-n17: हमारे प्रतिनिधि {name} {date:next} को आपसे मिलेंगे।
- hi-n18: {name} जी, आपका बीमा {date:far} तक मान्य है।

- mr-n1: आपले पार्सल {quantity:range} मिनिटांत पोहोचेल, संपर्क क्रमांक {phone} आहे.
- mr-n2: आमचे कर्मचारी {date:next} रोजी {time:range} येतील.
- mr-n3: घराच्या दुरुस्तीचा खर्च {amount:range} येईल. शंका असल्यास {phone} वर बोला.
- mr-n4: हॉटेलची नोंदणी {date:range} अशी आहे, नोंदणी क्रमांक {code:ref} आहे.
- mr-n5: या बिलावर आपल्याला {quantity:3:40:d}% सूट मिळाली आहे, एकूण रक्कम {amount:150:6000} आहे.
- mr-n6: ऑर्डर क्रमांक {code:long} रद्द झाला आहे, {amount:150:6000} आपल्या खात्यात परत केले आहेत.
- mr-n7: खाते क्रमांक {code:long} मध्ये {amount:150:6000} जमा झाले आहेत.
- mr-n8: {phone} वर {name} यांच्याशी बोलून वेळ ठरवा.
- mr-n9: {address} येथील शाखा {time:9:11} उघडते.
- mr-n10: आपली तक्रार {code:ref} नोंदवली आहे. मदत क्रमांक: {phone}.
- mr-n11: आपला {amount:1500:15000}चा हप्ता {date:past} रोजी जमा झाला आहे.
- mr-n12: कार्यालय {time:16:20:bare} वाजेपर्यंत उघडे आहे, पत्ता {address}.
- mr-n13: आपला ओटीपी {code:otp} आहे, तो {quantity:2:10} मिनिटांत संपेल.
- mr-n14: आपला नवीन पिन {code:pin} आहे, तो कोणालाही सांगू नका.
- mr-n15: {address} येथे पाणीपुरवठा {date:next} रोजी बंद राहील.
- mr-n16: सामान {address} येथे पोहोचवले आहे, घेणाऱ्याचे नाव {name}.
- mr-n17: {phone} हा आपला नोंदणीकृत क्रमांक आहे ना?
- mr-n18: आमचे प्रतिनिधी {name} {date:next} रोजी आपल्याला भेटतील.
- mr-n19: {name} जी, आपला विमा {date:far} पर्यंत वैध आहे.
- mr-n20: आपली {amount:500:9000}ची थकबाकी {date:next} पूर्वी भरा.
- mr-b22: आपला तक्रार क्रमांक तयार आहे. पुढील माहितीसाठी {phone} वर {time:9:18:bare} वाजल्यानंतर फोन करा.
- mr-t-emi_due-3: आपला हप्ता {amount:1500:15000} जमा झाला नाही. {time:10:18:bare} वाजेपर्यंत खात्यात पैसे ठेवा.
- mr-t-callback_number-1: तक्रारीबद्दल माहितीसाठी {phone} वर {time:9:18:bare} वाजल्यानंतर फोन करा.

- gu-n1: તમારું પાર્સલ {quantity:range} મિનિટમાં પહોંચશે, સંપર્ક નંબર {phone} છે.
- gu-n2: અમારા કર્મચારી {date:next}ના રોજ {time:range} આવશે.
- gu-n3: ઘરના સમારકામનો ખર્ચ {amount:range} થશે, પ્રશ્ન હોય તો {phone} પર પૂછો.
- gu-n4: હોટેલનું બુકિંગ {date:range} માટે છે, બુકિંગ નંબર {code:ref} છે.
- gu-n5: આ બિલ પર તમને {quantity:3:40:d}% છૂટ મળી છે, કુલ રકમ {amount:150:6000} છે.
- gu-n6: ઓર્ડર નંબર {code:long} રદ થયો છે, {amount:150:6000} તમારા ખાતામાં પાછા આપ્યા છે.
- gu-n7: ખાતા નંબર {code:long} માં {amount:150:6000} જમા થયા છે.
- gu-n8: {phone} પર {name} સાથે વાત કરીને સમય નક્કી કરો.
- gu-n9: {address} વાળી શાખા {time:9:11:bare} વાગ્યાથી ખુલ્લી છે.
- gu-n10: તમારી ફરિયાદ {code:ref} નોંધાઈ છે. હેલ્પલાઇન નંબર: {phone}.
- gu-n11: તમારો {amount:1500:15000}નો હપ્તો {date:past}ના રોજ જમા થયો છે.
- gu-n12: ઓફિસ {time:9:12:bare} વાગ્યાથી ખુલ્લી છે, સરનામું {address}.
- gu-n13: તમારો ઓટીપી {code:otp} છે, તે {quantity:2:10} મિનિટ ચાલશે.
- gu-n14: {address} પર પાણી પુરવઠો {date:next}ના રોજ બંધ રહેશે.
- gu-n15: સામાન {address} પર પહોંચાડ્યો છે, લેનારનું નામ {name}.
- gu-n16: {name} જી, તમારું પાર્સલ {address} પરથી {time:10:18:bare} વાગ્યાથી મળશે.
- gu-n17: પાણીનું ટેન્કર {time:7:18} {address} પર આવશે.
- gu-n18: તમારું સરનામું {address} છે ને? ન હોય તો {phone} પર જણાવો.
- gu-n19: {phone} તમારો નોંધાયેલો નંબર છે ને?
- gu-n20: અમારા પ્રતિનિધિ {name} {date:next}ના રોજ તમને મળશે.
- gu-n21: {name} જી, તમારો વીમો {date:far} સુધી માન્ય છે.
- gu-n22: તમારી {amount:500:9000}ની બાકી રકમ {date:next} પહેલાં ભરો.
- gu-b20: મીઠાઈ લેવા {time:9:20:ob} પછી {address} પર પધારજો.
- gu-t-collections_reminder-3: ઉધારી ચૂકવવા {time:10:20:ob} પહેલાં દુકાને આવજો, રકમ {amount:500:9000} છે.

- en-n1: Your parcel will arrive in {quantity:range} minutes. The contact number is {phone}.
- en-n2: The technician will visit on {date:next}, {time:range}.
- en-n3: The house repair will cost {amount:range}. For questions, call {phone}.
- en-n4: Your hotel booking is for {date:range}, booking number {code:ref}.
- en-n5: You got {quantity:3:40:d}% off this bill. The total is {amount:150:6000}.
- en-n6: Order number {code:long} is cancelled, and {amount:150:6000} is back in your account.
- en-n7: We have credited {amount:150:6000} to account number {code:long}.
- en-n8: Please call {phone} and ask for {name}.
- en-n9: Our branch at {address} opens at {time:9:11}.
- en-n10: On {phone}, our team can help you until {time:16:21}.
- en-n11: Your driver today is {name}, in cab {code:vehicle}.
- en-n12: At {address}, the water supply will be off on {date:next}.
- en-n13: Your OTP is {code:otp}, valid for {quantity:2:10} minutes.
- en-n14: We spoke to {name} on {date:past} about your claim.
- en-n15: We have {phone} as the number for {name}. Is it right?
- en-n16: From {address}, the shuttle leaves at {time:6:21}.
- en-n17: The card ending {code:last4} was charged {amount:150:6000} on {date:past}.
- en-n18: The parcel for {name} weighs {quantity:2:20:d} kilos and will come by {time:10:20}.
- en-n19: We left {name}'s parcel at {address}.
- en-n20: At {time:9:18} on {date:next}, our agent {name} will visit you.
- en-n21: {phone} is your registered number. Is that right?
- en-n22: {address} is where the bus will stop at {time:6:21}.
