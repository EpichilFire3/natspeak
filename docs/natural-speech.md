# Natural speech: how each kind of value is said

These are the rules for saying values on a call in Hindi, Marathi, Gujarati and Indian English. The kit calls them
natural speech, or style v3. It is the library default.

The rules began as one speaker's preference about form and naturalness. The evaluation of 29 December 2026 measured
them as a whole: on Sarvam `bulbul:v4-flash`, 7.8 % of values with digits were not heard, against 14.6 % as written
(1,200 values a version, judged by recognisers: `out/bench/evalset-v4flash/RESULT.md`). On ElevenLabs `eleven_v4` there
was no measurable difference (`out/bench/evalset-eleven-v4/RESULT.md`). No native speaker has reviewed the words.

**How to use it**

- Plain text: `normalize(text, language)` from `natspeak.text.normalize`. Options: `number_system`, `date_order`
  (`"DMY"`, `"MDY"`, `"YMD"`), `clock` (`"numbers"` or `"colloquial"`), `repeat` (on by default).
- Marked values: `style="v3"` in `natspeak.adapt.policy.make_plan`, or `natspeak.text.style_v3.forms(...)`.
- Command line: `natspeak say`, with `--style`, `--number-system`, `--date-order`, `--clock` and `--no-repeat`.
- Tests: `tests/text/test_natural_speech.py`.

In the examples, the repeat of phone numbers and codes is left out. See "The repeat".

## Amounts

**Whole amounts are said in the standard way, in words.** Hindi, Marathi and Gujarati always count in lakh and crore.
In English, commas decide first (`3,45,000` is lakh, `345,000` is thousand and million), then the currency sign (₹, Rs,
Rs., INR and /- give lakh, $ gives million). With neither, `en-IN` uses lakh. A written "million" or "lakh" beats the
currency sign.

| Written | Said |
| --- | --- |
| `₹345000` (Hindi) | तीन लाख पैंतालीस हज़ार रुपये |
| `₹3,45,000` (English) | three lakh forty five thousand rupees |
| `₹345,000` (English) | three hundred and forty five thousand rupees |
| `Rs. 2,340/-` | two thousand three hundred and forty rupees |

Why: commas are often missing, and below one lakh both systems look the same. In Hindi, "तीन सौ पैंतालीस हज़ार" is not
how anyone says it.

**Paise and cents are said as one number, never after "point".** `.5` is fifty, and `.00` is left out. With three or
more decimals, the value is said with "point" and single digits.

| Written | Said |
| --- | --- |
| `₹2,340.54` (Hindi) | दो हज़ार तीन सौ चालीस रुपये चौवन पैसे |
| `₹2,340.54` (Marathi) | दोन हजार तीनशे चाळीस रुपये चोपन्न पैसे |
| `₹2,340.54` (Gujarati) | બે હજાર ત્રણસો ચાલીસ રૂપિયા ચોપન પૈસા |
| `$1,250.54` (English) | one thousand two hundred and fifty dollars and fifty four cents |
| `₹12.5` | twelve rupees and fifty paise |
| `₹96.725` | ninety six point seven two five rupees |

Why: both Sarvam models said paise as a decimal in 16 of 16 amounts (recogniser transcripts, `docs/friction.md`).

**An exact half or quarter takes the half or quarter word.** Amounts and quantities follow the same rule. In Hindi,
Marathi and Gujarati it starts at a hundred. In English it starts at a thousand: `₹150` stays "one hundred and fifty"
and `₹1,250` stays "one thousand two hundred and fifty". An amount with paise, or one that is not an exact half or
quarter, is said in the standard way.

| Written | Hindi | Marathi | Gujarati | English |
| --- | --- | --- | --- | --- |
| `₹150` | डेढ़ सौ रुपये | दीडशे रुपये | દોઢસો રૂપિયા | one hundred and fifty rupees |
| `₹1,500` | डेढ़ हज़ार रुपये | दीड हजार रुपये | દોઢ હજાર રૂપિયા | one and a half thousand rupees |
| `₹1.5 lakh crore` | डेढ़ लाख करोड़ रुपये | दीड लाख कोटी रुपये | દોઢ લાખ કરોડ રૂપિયા | one and a half lakh crore rupees |

Also: `₹4.75 lakh` is "four and three quarter lakh rupees". `₹2,500 crore` is "ढाई हज़ार करोड़ रुपये". `₹1.2 lakh crore`
is "एक लाख बीस हज़ार करोड़ रुपये". `₹975` takes no quarter word.

**A magnitude written with a decimal is expanded.** `₹3.45 लाख` is "तीन लाख पैंतालीस हज़ार रुपये".

**Billion and trillion** are part of the amount. `$1.5 trillion` is "one and a half trillion dollars" in English and
"डेढ़ लाख करोड़ डॉलर" in Hindi, which counts in lakh and crore. `$1,500 billion` is "one and a half trillion dollars".

**Short magnitudes** are said in full beside a currency: `₹1.2 Cr` is "one crore twenty lakh rupees", `₹5L` "five lakh
rupees", `₹50k` "fifty thousand rupees" and `$3.5M` "three and a half million dollars". Without a currency, `5L` may be
litres and stays. `Rs. 5,000.00 Cr` is a credit on a bank statement, so its "Cr" stays.

**A minus before an amount** is said: `-₹500` is "minus five hundred rupees" (माइनस, मायनस, માઇનસ).

**Marathi case endings** join the unit: `₹500ला` is "पाचशे रुपयांना".

## Dates

**The order is worked out from the plainest clue to the least plain.** First, a four-digit first field is year first.
Next, a field above 12 settles which is the day and which is the month. Only then does the locale decide: day first for
`en-IN`, `hi-IN`, `mr-IN` and `gu-IN`, month first for `en-US`. The option `date_order` overrides the locale.

**The month is always said by name.**

| Written | Said |
| --- | --- |
| `2027-01-09` | ninth January twenty twenty seven; नौ जनवरी दो हज़ार सत्ताईस |
| `06/07/2027` (`en-IN`) | sixth July twenty twenty seven |
| `06/07/2027` (`en-US`) | seventh June twenty twenty seven |
| `07/13/2027` (`en-IN`) | thirteenth July twenty twenty seven |
| `06/07/2027` (Marathi) | सहा जुलै दोन हजार सत्तावीस |
| `06/07/2027` (Gujarati) | છ જુલાઈ બે હજાર સત્તાવીસ |

Why: the wrong reading of a slash date is another real date. `eleven_v4` read English slash dates month first, 6 of 6
(`data/probe/findings.md`).

**A short month name between hyphens** is a date: `5-Jan-2026` and `05-JAN-26` are "fifth January twenty twenty six".

**`a/b` without a year** is a date only next to a date word, such as "on", "by", "dated", "तक", "तारीख" or "को".
Otherwise it is said as "a by b".

| Written | Said |
| --- | --- |
| `on 3/4` | on third April |
| `3/4 तक` | तीन अप्रैल तक |
| `3/4` | three by four; तीन बटा चार |
| `Flat 12/3` | Flat twelve by three |

Why: `3/4`, `24/7` and a flat number are not dates, and no rule can settle a bare `a/b`. "By" is right for flats and
understood for fractions.

## Times

**The default is the numbers.** "Quarter to seven" makes the listener subtract to write 6:45.

**The part of the day is said as a word of the sentence's language**, and Latin AM or PM is not left in an
Indian-language line. The hours are: 05:00 to 11:59 morning, 12:00 to 16:59 afternoon, 17:00 to 19:59 evening, 20:00 to 04:59 night.

| Written | Said |
| --- | --- |
| `6:45 PM` (Hindi) | शाम छह बजकर पैंतालीस मिनट |
| `6:45 PM` (Marathi) | संध्याकाळी सहा वाजून पंचेचाळीस मिनिटे |
| `6:45 PM` (Gujarati) | સાંજે છ વાગીને પિસ્તાલીસ મિનિટે |
| `6:45 PM` (English) | six forty five in the evening |
| `18:45` (Hindi) | शाम छह बजकर पैंतालीस मिनट |
| `10:15 AM को` | सुबह दस बजकर पंद्रह मिनट पर |

Why: voices drop or garble AM and PM. In the 29 December evaluation, times with AM or PM were not heard 22 of 25 times
as written and 3 of 25 in natural speech.

- The hours above also override a part of the day that the text already has: `शाम 4:05` is "दोपहर चार बजकर पाँच मिनट",
  and `सुबह 4:30` is "रात चार बजकर तीस मिनट".
- A time with no AM, PM or part of the day gets none: `6:45` is "six forty five".
- A marked value in the application holds a 24-hour time, so it gets its part of the day.

**Quarter and half words are an option**, `clock="colloquial"`.

| Written | Said |
| --- | --- |
| `6:45 PM` | quarter to seven in the evening; સાંજે પોણા સાત વાગ્યે |
| `6:15 PM` | शाम सवा छह बजे |
| `6:30 PM` | संध्याकाळी साडेसहा वाजता |

**Before "after", "before", "until" and "from"**, a Marathi or Gujarati time takes the form that the word needs.

| Written | Said |
| --- | --- |
| `10:30 AM पूर्वी या` | सकाळी दहा वाजून तीस मिनिटांपूर्वी या |
| `10 AM नंतर या` | सकाळी दहा वाजल्यानंतर या |
| `10 AM પછી આવો` | સવારે દસ વાગ્યા પછી આવો |
| `10:30 વાગ્યા પછી આવો` | દસ વાગીને ત્રીસ મિનિટ પછી આવો |

## Phone numbers

**One digit at a time, grouped as written.** A space or a hyphen is a pause. With no gaps written, a ten-digit mobile
number is said as 5 and 5, a country code stands apart, and a 1800 number is said as 1800, then three digits,
then the rest. Zero is "शून्य" (and its
Marathi and Gujarati forms). Never "double": each digit is said.

| Written | Said |
| --- | --- |
| `98765 43210` (Hindi) | नौ आठ सात छह पाँच, चार तीन दो एक शून्य |
| `9822012345` (Marathi) | नऊ आठ दोन दोन शून्य, एक दोन तीन चार पाच |
| `9822012345` (Gujarati) | નવ આઠ બે બે શૂન્ય, એક બે ત્રણ ચાર પાંચ |
| `+91 98765 43210` | plus nine one, nine eight seven six five, four three two one zero |
| `18001234567` | one eight zero zero, one two three, four five six seven |
| `98888 00000` | nine eight eight eight eight, zero zero zero zero zero |

## Codes

**One character at a time.** Letters are not read as a word, and a prefix such as `REF` is spelt, not dropped. A hyphen
is spoken as "dash" (डैश, डॅश, ડેશ). A slash, a dot and an underscore are spoken too. A space is a pause.

| Written | Said |
| --- | --- |
| `REF66129` (Hindi) | R E F, छह छह एक, दो नौ |
| `KE-2F2L-0077` (Hindi) | K E डैश, दो F दो L डैश, शून्य शून्य सात सात |
| `KE-2F2L-0077` (Marathi) | K E डॅश, दोन F दोन L डॅश, शून्य शून्य सात सात |
| `KE-2F2L-0077` (Gujarati) | K E ડેશ, બે F બે L ડેશ, શૂન્ય શૂન્ય સાત સાત |
| `MH-12/AB.1234` (English) | M H dash, one two slash, A B dot, one two three four |
| `OTP 4821` (Hindi) | OTP चार आठ दो एक |

Why: a caller who hears the code without its prefix has a different code from the one on their screen. We cannot know
what pattern a code follows, so a hyphen may be part of it. "Dash" is short.

**The last digits of a card or account** are a code: `Card ending 4821` is "Card ending four eight two one", and so is
a number after "last 4 digits", "अंतिम 4 अंक", "शेवटचे 4 अंक" or "છેલ્લા 4 અંક".

**An e-mail address or UPI id** is said in full, once: `ravi92@gmail.com` is "ravi nine two at the rate gmail dot com"
and, in Hindi, "ravi नौ दो ऐट द रेट gmail डॉट com" (Marathi ॲट द रेट, Gujarati ઍટ ધ રેટ). Its words stay as written.

Short names such as `A4` and `5G` stay in English and are not repeated.

## Quantities

**Whole quantities** are said like amounts, with no currency sign to go by. Half and quarter words follow the rule for
amounts.

| Written | Said |
| --- | --- |
| `1,50,000 गाड़ियाँ` | डेढ़ लाख गाड़ियाँ |
| `2500 लोग` | ढाई हज़ार लोग |
| `150 કાર` | દોઢસો કાર |
| `2,500 cars` | two and a half thousand cars |
| `150 cars` | one hundred and fifty cars |

The English quantity `2500 crore` stays "two thousand five hundred crore". A bare 1800 to 1999 in Hindi, Marathi or
Gujarati is read like a year.

**A decimal quantity** takes a half or quarter word where one exists and the whole part is under 100. Every other
decimal is "point" and then single digits, in all four languages (पॉइंट, પોઇન્ટ).

| Written | Said |
| --- | --- |
| `0.5 किलो`, `0.25 किलो`, `0.75 किलो` | आधा किलो, पाव किलो, पौन किलो |
| `1.5 घंटे` | डेढ़ घंटे |
| `2.5 तास` | अडीच तास |
| `2.5 કલાક` | અઢી કલાક |
| `9.5 hours` | nine and a half hours |
| `1.75 kg` | one and three quarters kg |
| `0.5 kg` | zero point five kg |
| `5.54 किलो` (Hindi, Marathi) | पाँच पॉइंट पाँच चार किलो; पाच पॉइंट पाच चार किलो |
| `101.5 किलो` | एक सौ एक पॉइंट पाँच किलो |

Why: "साढ़े बारह सौ" for 1250.5 would be a trap, so large whole parts take "point".

**A written magnitude** is expanded in Hindi, Marathi and Gujarati: `3.45 लाख लोग` is "तीन लाख पैंतालीस हज़ार लोग".
English keeps it: `3.45 lakh people` is "three point four five lakh people".

**Percent** takes Marathi endings too: `7.5%ने` is "साडेसात टक्क्यांनी", and `1%` is "एक टक्का".

## Ranges and the hyphen rule

**A hyphen or en dash between two values of one kind is said as "to"** (से, ते, થી). Between times, the part of the day is
said once if both times share it. In a phone number a hyphen is a pause. In a code it is "dash".

| Written | Hindi | Marathi | Gujarati | English |
| --- | --- | --- | --- | --- |
| `10:30-11:30 AM` | सुबह दस बजकर तीस मिनट से ग्यारह बजकर तीस मिनट तक | सकाळी दहा वाजून तीस मिनिटे ते अकरा वाजून तीस मिनिटांपर्यंत | સવારે દસ વાગીને ત્રીસ મિનિટ થી અગિયાર વાગીને ત્રીસ મિનિટ સુધી | ten thirty to eleven thirty in the morning |
| `27 December-2 January` | सत्ताईस दिसंबर से दो जनवरी | सत्तावीस डिसेंबर ते दोन जानेवारी | સત્તાવીસ ડિસેમ્બર થી બે જાન્યુઆરી | twenty seventh December to second January |
| `₹1,500-2,500` | डेढ़ हज़ार से ढाई हज़ार रुपये | दीड हजार ते अडीच हजार रुपये | દોઢ હજાર થી અઢી હજાર રૂપિયા | one and a half thousand to two and a half thousand rupees |
| `Mon-Fri` | सोमवार से शुक्रवार | सोमवार ते शुक्रवार | સોમવાર થી શુક્રવાર | Monday to Friday |

More cases:

- Money: `₹1-2 lakh` is "one to two lakh rupees", and `₹1 to 2 lakh` is said the same way. In money, percent and degrees
  the larger number may come first: `₹700-500` is "સાતસો થી પાંચસો રૂપિયા".
- Times and days: `11-2 PM` is "eleven in the morning to two in the afternoon". `10-12 January` is "tenth to twelfth
  January". `10-12 बजे आएँ` is "दस से बारह बजे आएँ".
- A range of times with minutes ends with "until" in Hindi (तक), Marathi (पर्यंत) and Gujarati (સુધી), as in the table.
- Quantities: `10-12 people` is "ten to twelve people", and `5 kg-10 kg` is "five to ten kg".
- Floors and other ordinals: `5th-7th floor` is "fifth to seventh floor", and `5वीं-7वीं मंज़िल` is "पाँचवीं से सातवीं मंज़िल".
  In an Indian-language line, `5th-7th floor` keeps the English figures: "5th से 7th floor".
- First to fourth, and sixth in Hindi and Gujarati, have words of their own: `1ला` is "पहला" in Hindi and "पहिला" in
  Marathi, `2रा मजला` is "दुसरा मजला", `1લા માળે` is "પહેલા માળે". `4થી` is "ચોથી" only before a month or તારીખ, since it
  is also "from four", and `3જી નેટવર્ક` (3G) is left alone.
- Temperatures: `10-12°C` is "दहा ते बारा°C".
- Years: `2026-27` is "twenty twenty six to twenty seven".
- Short weekday names are said in full: `सोम-शुक्र` is "सोमवार से शुक्रवार".

**Two bare numbers are a range only beside a word that goes with one**, such as "from", "between", "open", a weekday, तक or
के बीच. `open 9-5` is "open nine to five", and `9-5 तक` is "नौ से पाँच तक". With no such word, `9-5` keeps its hyphen.

**A time word wins over a code word.** `OTP 10-12 बजे` is a time: "OTP दस से बारह बजे". `OTP 10-12 है` is a code:
"OTP एक शून्य डैश, एक दो है".

## The repeat

**Every phone number and code is said twice by default.** `repeat=False` turns this off. The second saying comes after
the sentence that holds the value, never in the middle of it, behind a short lead-in: "I repeat", "फिर से",
"पुन्हा एकदा", "ફરીથી".

| Written | Said |
| --- | --- |
| `Call 98765 43210 now. Thank you.` | Call nine eight seven six five, four three two one zero now. I repeat, nine eight seven six five, four three two one zero. Thank you. |
| `आपका कोड REF66129 है। धन्यवाद।` | आपका कोड R E F, छह छह एक, दो नौ है। फिर से, R E F, छह छह एक, दो नौ। धन्यवाद। |

Why: the caller may be writing the value down.

## Parts of the day

| Hours | Part of the day |
| --- | --- |
| 05:00 to 11:59 | morning |
| 12:00 to 16:59 | afternoon |
| 17:00 to 19:59 | evening |
| 20:00 to 04:59 | night |

So `4:59 AM` is "four fifty nine at night", `12:00 PM` is "twelve o'clock in the afternoon", and `8 PM` is "eight
o'clock at night".

## Open cases

- These keep their hyphen or minus: `-5`, `-5-10°C`, `3/4-5/6`, a bare `9-5`, `700-500 people` and `सोमवार को 9-5`.
- An application cannot mark a weekday or an ordinal. In a line with marked values they stay as written.
- The sign °C is left to the voice. The value finder reads a single `5°C` as the code 5C.
- `शाम 5-7` before a word that is not on the list of verbs in `ranges.py` is read as a time and a quantity.
- `सुबह 10:30 बजे से 11:30 बजे आएँ`, with बजे written twice, is said as two times. It ends in "पर", not "तक".
- `10-12 AM` is read as 22:00 to 00:00: "ten to twelve at night".
- `10:30 वाजल्यानंतर` is said "दहा तीस वाजल्यानंतर", and `10:30 વાગ્યાથી` is said "દસ ત્રીસ વાગ્યાથી".
- A Hindi time with AM or PM and no word for "at" gets no "पर": `1:05 PM फ़ोन करेंगे` is "दोपहर एक बजकर पाँच मिनट
  फ़ोन करेंगे".
- The value finder reads `10 AM के बाद` in Hindi as a code. The plain-text path says it right.
- The repeat is plain text, not a marked value, so a slower speed for a value does not reach the second saying.
