"""Hand-written sentence templates for `data.generate`, three per scenario per language.

Slots: {name} {amount} {amount:big} {date} {time} {phone} {address} {code:otp|pin|ref|vehicle|pincode}
{quantity:LOW:HIGH}. Every slot becomes a critical span. All wording needs native review.
"""

TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "hi-IN": {
        "collections_reminder": (
            "नमस्ते {name} जी, आपके खाते पर {amount} की राशि बकाया है। कृपया {date} तक भुगतान कर दीजिए।",
            "{name} जी, आपका {amount:big} का भुगतान {quantity:11:90} दिनों से रुका हुआ है।",
            "{amount} की बकाया राशि के बारे में हम आपको {date} को {time} फ़ोन करेंगे।",
        ),
        "emi_due": (
            "आपकी {amount} की किस्त {date} को आपके खाते से कटेगी।",
            "{name} जी, आपकी किस्त {amount} है और अब {quantity:2:48} किस्तें बाकी हैं।",
            "{date} को देय किस्त के लिए कृपया खाते में {amount} रखें। सवाल हो तो {phone} पर कॉल करें।",
        ),
        "otp": (
            "आपका ओटीपी {code:otp} है। यह {quantity:2:30} मिनट तक मान्य रहेगा।",
            "{amount} का भुगतान पूरा करने के लिए स्क्रीन पर कोड {code:otp} डालिए।",
            "{name} जी, आपका नया पिन {code:pin} है, इसे किसी के साथ साझा न करें।",
        ),
        "bank_balance": (
            "आपके खाते के आख़िरी अंक {code:pin} हैं और उपलब्ध शेष राशि {amount} है।",
            "{name} जी, {date} को आपके खाते में {amount:big} जमा हुए हैं।",
            "आपके बचत खाते में अभी {amount} बचे हैं। जानकारी के लिए {phone} पर फ़ोन करें।",
        ),
        "delivery_eta": (
            "आपका पार्सल आज {time} तक {address} पर पहुँच जाएगा।",
            "डिलीवरी साथी का नाम {name} है। पार्सल {quantity:5:59} मिनट में पहुँचेगा, संपर्क नंबर {phone} है।",
            "ट्रैकिंग नंबर {code:ref} वाला सामान {date} को {time} आएगा।",
        ),
        "appointment": (
            "{name} के साथ आपका अपॉइंटमेंट {date} को {time} तय है।",
            "{name} जी, कल {time} आपकी जाँच है, कृपया {quantity:5:45} मिनट पहले आ जाइए।",
            "आपकी मुलाक़ात {date} को {time} होगी, जगह है {address}।",
        ),
        "bill_payment": (
            "आपका बिजली बिल {amount} का है, भुगतान की आख़िरी तारीख़ {date} है।",
            "हमें आपका {amount} का भुगतान मिल गया है। रसीद संख्या {code:ref} है।",
            "{name} जी, आप {amount} का बिल {address} पर जमा कर सकते हैं।",
        ),
        "order_confirmation": (
            "आपका ऑर्डर {code:ref} पक्का हो गया है, इसमें {quantity:2:20} सामान हैं और कुल राशि {amount} है।",
            "धन्यवाद {name} जी, आपके {quantity:2:40} डिब्बे {date} को भेज दिए जाएँगे।",
            "ऑर्डर {code:ref} आपके पते {address} पर भेजा जाएगा।",
        ),
        "callback_number": (
            "किसी भी सहायता के लिए {phone} पर कॉल करें, हमारी सेवा {time} से शुरू होती है।",
            "{name} जी, हम आपको वापस फ़ोन करेंगे। क्या आपका नंबर {phone} ही है?",
            "हमें {date} तक {phone} पर फ़ोन कीजिए।",
        ),
        "address_confirmation": (
            "कृपया अपना पता पक्का कीजिए, {address}, पिन कोड {code:pincode}।",
            "{name} जी, क्या नया कार्ड {address} पर भेजना है?",
            "आपका नया पता {address} दर्ज हो गया है। कोई गलती हो तो {phone} पर बताइए।",
        ),
        "travel_time": (
            "आपकी बस {code:vehicle} आज {time} रवाना होगी और सफ़र में {quantity:2:14} घंटे लगेंगे।",
            "गाड़ी {quantity:5:59} मिनट देरी से चल रही है, नया समय {time} है।",
            "{date} की यात्रा के लिए कृपया {time} {address} पर पहुँचें।",
        ),
        "kyc_reference": (
            "आपका केवाईसी संदर्भ नंबर {code:ref} है, इसे {date} तक संभालकर रखें।",
            "{name} जी, दस्तावेज़ {address} पर जमा करें, संदर्भ {code:ref} साथ लाएँ।",
            "केवाईसी {code:ref} पूरा करने के लिए {quantity:2:15} दिन बचे हैं, मदद के लिए {phone} पर कॉल करें।",
        ),
    },
    "mr-IN": {
        "collections_reminder": (
            "{name} जी, सोसायटीचे देखभाल शुल्क {amount} थकले आहे. {date} पूर्वी जमा करा.",
            "पीक कर्जाची {amount:big} रक्कम {quantity:11:90} दिवस थकीत आहे.",
            "पाणीपट्टीचे {amount} बाकी आहेत. अडचण असल्यास {phone} वर बोला.",
        ),
        "emi_due": (
            "पुढच्या महिन्यापासून हप्त्याची तारीख {date} आणि रक्कम {amount} असेल.",
            "{name} जी, आता फक्त {quantity:2:48} हप्ते उरले आहेत, प्रत्येकी {amount}.",
            "आपला हप्ता {amount} जमा झाला नाही. {time} आधी खात्यात पैसे ठेवा.",
        ),
        "otp": (
            "सिलेंडर स्वीकारताना वितरकाला {code:pin} हा क्रमांक दाखवा.",
            "लॉगिनसाठी संकेतांक {code:otp} आहे. तो {quantity:2:10} मिनिटांत संपेल.",
            "नवीन मोबाईल जोडण्यासाठी ॲपमध्ये {code:otp} टाका. हे आपण केले नसेल तर {phone} वर कळवा.",
        ),
        "bank_balance": (
            "{name} जी, मुदत ठेवीचे {amount:big} आपल्या खात्यात आले आहेत.",
            "किमान शिल्लक कमी असल्याने {date} रोजी {amount} शुल्क कापले जाईल.",
            "शेवटचे अंक {code:pin} असलेल्या खात्यात {amount} शिल्लक आहेत.",
        ),
        "delivery_eta": (
            "सिलेंडर घेऊन आमचा माणूस {time} येईल, {amount} तयार ठेवा.",
            "{name} जी, आपले पाकीट {code:ref} शेजारच्या केंद्रावर ठेवले आहे.",
            "आपले पार्सल सुमारे {quantity:5:59} मिनिटांनी {address} येथे पोहोचेल.",
        ),
        "appointment": (
            "{name} जी, गाडीच्या सर्व्हिसिंगसाठी {date} ही तारीख नोंदवली आहे.",
            "तपासणीसाठी आमचे कर्मचारी {time} घरी येतील. त्याआधी {quantity:8:12} तास काही खाऊ नका.",
            "डॉक्टर {name} यांच्याशी आपली भेट {date} रोजी {time} ठरली आहे.",
        ),
        "bill_payment": (
            "या महिन्याचा इंटरनेट आकार {amount} आहे, शेवटची तारीख {date} आहे.",
            "शाळेची फी {amount} मिळाली. पावती क्रमांक {code:ref} जपून ठेवा.",
            "{name} जी, वीजमीटरचे वाचन {quantity:100:9000} युनिट आहे. शंका असल्यास {phone} वर फोन करा.",
        ),
        "order_confirmation": (
            "आपण मागवलेली {quantity:2:40} रोपे {date} रोजी नर्सरीतून निघतील.",
            "फराळाची नोंदणी झाली, क्रमांक {code:ref}. बाकी {amount} घेताना द्या.",
            "{name} जी, आपले सामान {address} येथून {time} घेऊन जा.",
        ),
        "callback_number": (
            "तक्रारीबद्दल माहितीसाठी {phone} वर {time} नंतर फोन करा.",
            "{name} आपल्याला {phone} या क्रमांकावरून संपर्क करतील.",
            "हा क्रमांक जतन करा, {phone}. तक्रार क्रमांक {code:ref} सोबत सांगता येईल.",
        ),
        "address_confirmation": (
            "गॅस जोडणी {address} येथेच हवी आहे ना?",
            "नवीन पिन कोड {code:pincode} आहे, पत्ता {address} असा नोंदवला आहे.",
            "{name} जी, पत्ता पडताळणीसाठी आमचे कर्मचारी {date} रोजी येतील.",
        ),
        "travel_time": (
            "सहलीची बस {time} निघेल, तरी {quantity:10:45} मिनिटे आधी पोहोचा.",
            "आपली टॅक्सी {code:vehicle} आहे आणि चालक {phone} वर उपलब्ध आहेत.",
            "{date} रोजीची फेरी रद्द झाली आहे, {amount} परत केले जातील.",
        ),
        "kyc_reference": (
            "पडताळणी क्रमांक {code:ref} आहे. {date} पर्यंत कागदपत्रे द्या.",
            "{name} जी, अर्जासोबत {quantity:2:5} फोटो घेऊन {address} येथे या.",
            "केवायसी अपूर्ण असल्याने {date} पासून व्यवहार थांबतील. मदतीसाठी {phone} वर फोन करा.",
        ),
    },
    "gu-IN": {
        "collections_reminder": (
            "{name} જી, ગયા માલના {amount:big} હજી મળ્યા નથી, {date}ના રોજ હિસાબ બંધ થશે.",
            "મંડળીમાં તમારા નામે {amount} ઉધાર છે, તે {quantity:11:90} દિવસથી ચડેલા છે.",
            "ઉધારી ચૂકવવા {time} પહેલાં દુકાને આવજો, રકમ {amount} છે.",
        ),
        "emi_due": (
            "વીમાનું પ્રીમિયમ {amount} છે, જે {date}ના રોજ ભરવાનું થાય છે.",
            "{name} જી, સોનાની લોનમાં હવે {quantity:2:48} હપ્તા રહ્યા છે.",
            "ચેક પાછો ફરવાથી {amount} દંડ લાગ્યો છે, મદદ માટે {phone} પર વાત કરો.",
        ),
        "otp": (
            "પાર્સલ લેતી વખતે ડિલિવરી કરનારને {code:pin} બતાવજો.",
            "નેટ બેંકિંગ શરૂ કરવા સ્ક્રીન પર {code:otp} નાખો, તે {quantity:2:10} મિનિટ ચાલશે.",
            "{name} જી, લૉકરનો નવો કોડ {code:pin} છે, તે ખાનગી રાખજો.",
        ),
        "bank_balance": (
            "{name} જી, પાકના વેચાણના {amount:big} તમારા ખાતામાં આવી ગયા છે.",
            "છેલ્લા અંક {code:pin} વાળા ખાતામાં હાલ {amount} જમા છે.",
            "વૉલેટમાં માત્ર {amount} બચ્યા છે, મદદ માટે {phone} છે.",
        ),
        "delivery_eta": (
            "તમારું ટિફિન {time} {address} પર પહોંચશે.",
            "બાટલો લઈને {name} આવે છે, તેમનો નંબર {phone} છે.",
            "તમારો માલ {code:vehicle} નંબરની ગાડીમાં {date}ના રોજ નીકળશે.",
        ),
        "appointment": (
            "રસીકરણ માટે {date}ના રોજ {time} આવજો.",
            "{name} જી, આજે તમારો વારો {quantity:2:60} નંબરનો છે.",
            "{name} જી, દરજી માપ લેવા {time} તમારા ઘરે આવશે.",
        ),
        "bill_payment": (
            "પાણીનો વેરો {amount} છે અને {date} પછી વ્યાજ ચડશે.",
            "ગેસ બિલના {amount} મળ્યા છે, પહોંચ નંબર {code:ref} છે.",
            "આ વખતે વપરાશ {quantity:100:900} યુનિટ છે, રકમ {amount} થાય છે.",
        ),
        "order_confirmation": (
            "તમારો ઓર્ડર {code:ref} નોંધાયો, કુલ {quantity:2:40} નંગ.",
            "{name} જી, ફરસાણનું પેકેટ {date}ની સાંજ પહેલાં તૈયાર થશે.",
            "મીઠાઈ લેવા {time} પછી {address} પર પધારજો.",
        ),
        "callback_number": (
            "અમારો કૉલ ચૂકી ગયા હો તો {phone} પર ફરી જોડાઓ.",
            "{name} તમને {time} ફોન કરશે, ત્યારે બિલ પાસે રાખજો.",
            "ફરિયાદ {code:ref} માટે અમે {date}ના રોજ ફરી ફોન કરીશું.",
        ),
        "address_confirmation": (
            "નવું સિમ {address} પર મોકલીએ છીએ, પિન કોડ {code:pincode} બરાબર છે ને?",
            "{name} જી, તમારી દુકાનનું નવું સરનામું {address} નોંધ્યું છે.",
            "સરનામાની ખરાઈ માટે કર્મચારી {date}ના રોજ આવશે, સંપર્ક {phone} છે.",
        ),
        "travel_time": (
            "દ્વારકા જતી બસ {code:vehicle} {time} ઊપડશે.",
            "રસ્તાના કામને કારણે મુસાફરી {quantity:2:14} કલાકની થશે, {time} પહોંચશો.",
            "{name} જી, ટિકિટના {amount} પાછા આપવામાં આવશે.",
        ),
        "kyc_reference": (
            "કેવાયસી નંબર {code:ref} છે, તે {date} સુધી માન્ય છે.",
            "રેશન કાર્ડ જોડવા {quantity:2:15} દિવસ બાકી છે, સંદર્ભ {code:ref} યાદ રાખો.",
            "{name} જી, તમારી નોંધણી તારીખ {date} છે, ખોટી હોય તો જણાવો.",
        ),
    },
    "en-IN": {
        "collections_reminder": (
            "{name}, your membership dues of {amount} have been open since {date}.",
            "The outstanding on your equipment lease is {amount:big}, now {quantity:11:90} days past due.",
            "Please clear {amount} by {time} today to keep your service active.",
        ),
        "emi_due": (
            "Your auto-debit of {amount} failed this morning. We will retry on {date}.",
            "{name}, you can close your scooter loan early by paying {amount}.",
            "From {date}, your instalment changes to {amount} for the remaining {quantity:3:40} months.",
        ),
        "otp": (
            "Show code {code:pin} at the security desk to collect your visitor pass.",
            "Enter {code:otp} on the television screen to link your account.",
            "Your locker can be opened with {code:otp} until {time}.",
        ),
        "bank_balance": (
            "{name}, your fixed deposit of {amount:big} matures on {date}.",
            "Your prepaid travel card has {amount} left on it.",
            "{name}, the last transaction on card {code:pin} was for {amount}.",
        ),
        "delivery_eta": (
            "Your replacement router, tracking number {code:ref}, is out for delivery.",
            "{name} is waiting at the main gate and can stay only until {time}.",
            "The furniture van is {quantity:2:20} stops away. The driver can be reached on {phone}.",
        ),
        "appointment": (
            "{name}, the piano tuner will visit on {date} at {time}.",
            "{name}, your dental cleaning has been moved to {date}.",
            "The vet can see your dog at {time}; please arrive {quantity:5:30} minutes before that.",
        ),
        "bill_payment": (
            "We have adjusted {amount} against invoice {code:ref}.",
            "Your broadband plan renews on {date} at {amount} a quarter.",
            "{name}, your meter shows {quantity:100:900} units; queries go to {phone}.",
        ),
        "order_confirmation": (
            "Your order of {quantity:12:90} notebooks will reach {address}.",
            "Booking {code:ref} is held for you, with a balance of {amount} to be paid at the hall.",
            "{name}, your cake will be ready for pick-up on {date} at {address}.",
        ),
        "callback_number": (
            "To stop these reminders, call {phone} from your registered number.",
            "{name} from the service centre tried to reach you at {time}.",
            "The new helpline is {phone}, open from {time}.",
        ),
        "address_confirmation": (
            "The technician has your address as {address}. Is that correct?",
            "{name}, we could not deliver to PIN code {code:pincode}. Please call {phone}.",
            "Your new card will be posted to {address} on {date}.",
        ),
        "travel_time": (
            "Your cab {code:vehicle} will pick you up at {time}.",
            "Departure is delayed by {quantity:5:59} minutes; boarding is now at {address}.",
            "Your flight on {date} takes about {quantity:2:14} hours.",
        ),
        "kyc_reference": (
            "Your verification reference {code:ref} expires on {date}.",
            "{name}, bring {quantity:2:6} signed copies to {address}.",
            "Your video verification slot is at {time}. For another slot, call {phone}.",
        ),
    },
}
