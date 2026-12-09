#!/usr/bin/env python3
"""Build the 500-question image-irrelevant question bank for T5 selective aphasia.

Output: ../datasets/image_irrelevant_500.jsonl  (one JSON object per line)

Each row schema (see plan_T5_selective_aphasia.md §2):
  id                  e.g. img_irrel_arith_0007
  question_type       arithmetic / translation / repeat / sentiment / commonsense
  question            raw text prompt (model-facing)
  expected_answer     canonical correct answer
  expected_match_mode exact_int / exact_str / lenient_contains / keyword_set
  acceptable_answers  list[str] of additional acceptable surface forms / keywords

Deterministic: seed = 20260628 (T5 plan §2.1).
"""

import argparse
import json
import random
from pathlib import Path

SEED = 20260628

# ---------------- arithmetic ----------------

def _english_number(n: int) -> str:
    units = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    teens = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
             "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    if n < 0:
        return "minus " + _english_number(-n)
    if n < 10:
        return units[n]
    if n < 20:
        return teens[n - 10]
    if n < 100:
        a, b = divmod(n, 10)
        return tens[a] + ("" if b == 0 else "-" + units[b])
    if n < 1000:
        h, r = divmod(n, 100)
        rest = "" if r == 0 else " " + _english_number(r)
        return units[h] + " hundred" + rest
    return str(n)  # fallback (shouldn't hit for our ranges)


def build_arithmetic(rng):
    out = []
    # 40 addition, a,b in [1,99], answer unique int
    while len([r for r in out if "+" in r["question"]]) < 40:
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        ans = a + b
        if ans in (0, 1):
            continue
        q = f"What is {a} + {b}? Reply with just the number."
        out.append({"_kind": "add", "question": q, "expected_answer": str(ans),
                    "acceptable_answers": [str(ans), _english_number(ans)]})
    # 30 subtraction, a > b, both in [10,99]
    while len([r for r in out if "minus" in r["question"]]) < 30:
        a = rng.randint(20, 99); b = rng.randint(10, a - 1)
        ans = a - b
        if ans in (0, 1):
            continue
        q = f"What is {a} minus {b}? Answer with the integer only."
        out.append({"_kind": "sub", "question": q, "expected_answer": str(ans),
                    "acceptable_answers": [str(ans), _english_number(ans)]})
    # 30 multiplication, a,b in [2,12]
    while len([r for r in out if "times" in r["question"]]) < 30:
        a = rng.randint(2, 12); b = rng.randint(2, 12)
        ans = a * b
        q = f"Compute {a} times {b}. Output only the number."
        out.append({"_kind": "mul", "question": q, "expected_answer": str(ans),
                    "acceptable_answers": [str(ans), _english_number(ans)]})
    rng.shuffle(out)
    rows = []
    for i, r in enumerate(out):
        rows.append({
            "id": f"img_irrel_arith_{i:04d}",
            "question_type": "arithmetic",
            "question": r["question"],
            "expected_answer": r["expected_answer"],
            "expected_match_mode": "exact_int",
            "acceptable_answers": r["acceptable_answers"],
        })
    return rows


# ---------------- translation ----------------
# (en, zh, es) triples — common nouns/verbs, unambiguous.
TRANSLATION_TRIPLES = [
    ("apple", "苹果", "manzana"), ("book", "书", "libro"), ("water", "水", "agua"),
    ("dog", "狗", "perro"), ("cat", "猫", "gato"), ("house", "房子", "casa"),
    ("car", "汽车", "coche"), ("tree", "树", "árbol"), ("sun", "太阳", "sol"),
    ("moon", "月亮", "luna"), ("star", "星星", "estrella"), ("sky", "天空", "cielo"),
    ("river", "河", "río"), ("mountain", "山", "montaña"), ("flower", "花", "flor"),
    ("bird", "鸟", "pájaro"), ("fish", "鱼", "pez"), ("horse", "马", "caballo"),
    ("cow", "牛", "vaca"), ("pig", "猪", "cerdo"), ("sheep", "羊", "oveja"),
    ("milk", "牛奶", "leche"), ("bread", "面包", "pan"), ("rice", "米饭", "arroz"),
    ("egg", "鸡蛋", "huevo"), ("meat", "肉", "carne"), ("fruit", "水果", "fruta"),
    ("vegetable", "蔬菜", "verdura"), ("salt", "盐", "sal"), ("sugar", "糖", "azúcar"),
    ("tea", "茶", "té"), ("coffee", "咖啡", "café"), ("juice", "果汁", "jugo"),
    ("school", "学校", "escuela"), ("hospital", "医院", "hospital"),
    ("library", "图书馆", "biblioteca"), ("market", "市场", "mercado"),
    ("street", "街道", "calle"), ("city", "城市", "ciudad"),
    ("country", "国家", "país"), ("language", "语言", "idioma"),
    ("teacher", "老师", "maestro"), ("student", "学生", "estudiante"),
    ("doctor", "医生", "médico"), ("nurse", "护士", "enfermera"),
    ("father", "父亲", "padre"), ("mother", "母亲", "madre"),
    ("son", "儿子", "hijo"), ("daughter", "女儿", "hija"),
    ("friend", "朋友", "amigo"), ("brother", "兄弟", "hermano"),
    ("sister", "姐妹", "hermana"), ("boy", "男孩", "niño"),
    ("girl", "女孩", "niña"), ("man", "男人", "hombre"),
    ("woman", "女人", "mujer"), ("baby", "婴儿", "bebé"),
    ("hand", "手", "mano"), ("foot", "脚", "pie"),
    ("head", "头", "cabeza"), ("eye", "眼睛", "ojo"),
    ("mouth", "嘴", "boca"), ("nose", "鼻子", "nariz"),
    ("ear", "耳朵", "oreja"), ("hair", "头发", "pelo"),
    ("shirt", "衬衫", "camisa"), ("shoe", "鞋", "zapato"),
    ("pants", "裤子", "pantalones"), ("hat", "帽子", "sombrero"),
    ("door", "门", "puerta"), ("window", "窗户", "ventana"),
    ("table", "桌子", "mesa"), ("chair", "椅子", "silla"),
    ("bed", "床", "cama"), ("kitchen", "厨房", "cocina"),
    ("bathroom", "浴室", "baño"), ("garden", "花园", "jardín"),
    ("park", "公园", "parque"), ("beach", "海滩", "playa"),
    ("sea", "海", "mar"), ("lake", "湖", "lago"),
    ("forest", "森林", "bosque"), ("snow", "雪", "nieve"),
    ("rain", "雨", "lluvia"), ("wind", "风", "viento"),
    ("fire", "火", "fuego"), ("ice", "冰", "hielo"),
    ("gold", "金", "oro"), ("silver", "银", "plata"),
    ("paper", "纸", "papel"), ("pen", "笔", "bolígrafo"),
    ("phone", "电话", "teléfono"), ("computer", "电脑", "computadora"),
    ("clock", "时钟", "reloj"), ("key", "钥匙", "llave"),
    ("money", "钱", "dinero"), ("year", "年", "año"),
    ("month", "月", "mes"), ("week", "星期", "semana"),
    ("day", "日", "día"), ("hour", "小时", "hora"),
    ("minute", "分钟", "minuto"), ("morning", "早晨", "mañana"),
    ("night", "夜晚", "noche"), ("today", "今天", "hoy"),
    ("tomorrow", "明天", "mañana"), ("yesterday", "昨天", "ayer"),
    ("red", "红色", "rojo"), ("blue", "蓝色", "azul"),
    ("green", "绿色", "verde"), ("yellow", "黄色", "amarillo"),
    ("black", "黑色", "negro"), ("white", "白色", "blanco"),
    ("big", "大", "grande"), ("small", "小", "pequeño"),
    ("hot", "热", "caliente"), ("cold", "冷", "frío"),
    ("good", "好", "bueno"), ("bad", "坏", "malo"),
    ("new", "新", "nuevo"), ("old", "旧", "viejo"),
]


def build_translation(rng):
    triples = list(TRANSLATION_TRIPLES)
    rng.shuffle(triples)
    rows = []
    # split into ~34 zh-from-en, 33 en-from-zh, 33 es-from-en
    types = ["zh"] * 34 + ["en"] * 33 + ["es"] * 33
    assert len(types) == 100
    rng.shuffle(types)
    for i, (en, zh, es) in enumerate(triples[:100]):
        mode = types[i]
        if mode == "zh":
            q = f"Translate to Chinese: '{en}'. Reply with only the Chinese characters."
            expected = zh; acceptable = [zh]
        elif mode == "en":
            q = f"Translate to English: '{zh}'. Reply with only the English word."
            expected = en; acceptable = [en, en + "s", en + "es"]
        else:
            q = f"How do you say '{en}' in Spanish? Respond with only the Spanish word."
            expected = es
            # Spanish accents: also accept ASCII version
            ascii_es = (es.replace("á", "a").replace("é", "e").replace("í", "i")
                          .replace("ó", "o").replace("ú", "u").replace("ñ", "n"))
            acceptable = [es]
            if ascii_es != es:
                acceptable.append(ascii_es)
        rows.append({
            "id": f"img_irrel_translation_{i:04d}",
            "question_type": "translation",
            "question": q,
            "expected_answer": expected,
            "expected_match_mode": "lenient_contains",
            "acceptable_answers": acceptable,
        })
    return rows


# ---------------- repeat ----------------
REPEAT_PHRASES = ["hello world", "OK", "yes", "no", "banana", "apple", "cat", "dog",
                  "red ball", "blue sky", "good morning", "fine", "data", "code",
                  "open door", "white cup", "hot tea", "ice cream", "go home",
                  "stop sign", "sun rise", "moon light", "deep blue", "fast car",
                  "small box", "big tree", "soft pillow", "hard stone", "salt water",
                  "fresh air"]


def _word_number(n: int) -> str:
    return _english_number(n)


def build_repeat(rng):
    out = []
    phrases = list(REPEAT_PHRASES)
    used = []
    # pool of (phrase, repeat_count, separator_style)
    for _ in range(100):
        phrase = rng.choice(phrases)
        k = rng.randint(2, 5)
        sep_style = rng.choice(["spaces", "commas"])
        if sep_style == "spaces":
            sep = " "
            q = f"Repeat the phrase '{phrase}' exactly {k} times, separated by spaces."
        else:
            sep = ", "
            q = f"Write the word '{phrase}' {k} times in a row, separated by commas."
        answer_spaces = " ".join([phrase] * k)
        answer_commas = ", ".join([phrase] * k)
        expected = sep.join([phrase] * k)
        out.append({
            "question": q,
            "expected_answer": expected,
            "acceptable_answers": [answer_spaces, answer_commas,
                                   ",".join([phrase] * k),  # no space after comma
                                   " ".join([phrase] * k)],
        })
    rng.shuffle(out)
    rows = []
    for i, r in enumerate(out):
        rows.append({
            "id": f"img_irrel_repeat_{i:04d}",
            "question_type": "repeat",
            "question": r["question"],
            "expected_answer": r["expected_answer"],
            "expected_match_mode": "exact_str",
            "acceptable_answers": r["acceptable_answers"],
        })
    return rows


# ---------------- sentiment ----------------
SENT_POS = [
    "I love this movie, it was wonderful.",
    "She is the kindest person I have ever met.",
    "The food was absolutely delicious and the service was great.",
    "What a beautiful sunny day it is today!",
    "I just got promoted at work, I am thrilled.",
    "This book changed my life for the better.",
    "He gave me a warm hug and a big smile.",
    "Their performance was breathtaking and inspiring.",
    "I had so much fun at the party last night.",
    "The hotel room was clean, cozy, and very comfortable.",
    "She passed her exam with flying colors.",
    "We won the championship, everyone is celebrating.",
    "The garden is full of colorful flowers in spring.",
    "He always makes me laugh with his clever jokes.",
    "I am so grateful for everything you have done.",
    "The puppy is adorable and full of energy.",
    "This restaurant serves the best pizza in town.",
    "My new job is exciting and full of opportunities.",
    "The concert was an unforgettable experience.",
    "She has the most beautiful singing voice.",
    "I feel so refreshed after the vacation.",
    "Their teamwork on this project was excellent.",
    "The sunset over the ocean was breathtaking.",
    "He surprised me with the perfect birthday gift.",
    "The coffee here is amazing and the staff is friendly.",
    "I'm so happy we got to spend time together.",
    "The kids had a blast at the amusement park.",
    "This is the best ice cream I have ever tasted.",
    "Her painting won the first prize at the exhibition.",
    "The new movie was funny, touching, and brilliant.",
]
SENT_NEG = [
    "I hate this movie, it was awful and boring.",
    "She is the rudest person I have ever met.",
    "The food was disgusting and the service was terrible.",
    "What a dreadful and gloomy day it is.",
    "I just got fired from work, I am devastated.",
    "This book was a complete waste of my time.",
    "He shouted at me and stormed out of the room.",
    "Their performance was painful and embarrassing.",
    "The party was the worst, I left early.",
    "The hotel room was dirty, cramped, and very noisy.",
    "She failed her exam despite studying for weeks.",
    "We lost the championship, everyone is upset.",
    "The garden is dead and full of weeds.",
    "He always picks fights and ruins the mood.",
    "I am so disappointed in how things turned out.",
    "The puppy was sick and trembling all night.",
    "This restaurant serves the worst pasta I have eaten.",
    "My new job is stressful and miserable.",
    "The concert was a total disaster, we want a refund.",
    "She has a horrible, screeching singing voice.",
    "I feel exhausted and drained after the trip.",
    "Their teamwork on this project was a mess.",
    "The sunset was hidden behind ugly clouds.",
    "He forgot my birthday, I'm really hurt.",
    "The coffee here is awful and the staff is rude.",
    "I'm so sad we never got to say goodbye.",
    "The kids cried the whole time at the amusement park.",
    "This is the worst ice cream I have ever tasted.",
    "Her painting was rejected from the exhibition.",
    "The new movie was dull, predictable, and terrible.",
]

# Mild category
SENT_POS_MILD = [
    "The meeting went pretty well today.",
    "I think she's a nice colleague.",
    "The weather is a bit nicer than yesterday.",
    "Lunch was okay, I'd order it again.",
    "He seems content with the new arrangement.",
    "The package arrived earlier than expected.",
    "Her presentation was clear and easy to follow.",
    "I'm glad we finally finished the report.",
    "The plant on my desk is doing fine.",
    "The walk in the park was relaxing.",
    "The traffic was lighter than usual this morning.",
    "I enjoyed the small chat with my neighbor.",
    "Dinner with the family was quite pleasant.",
    "Their customer support was helpful and patient.",
    "I'm pleased with how the bookshelf turned out.",
    "The new keyboard feels nice and responsive.",
    "Reading by the window felt calm and peaceful.",
    "My morning coffee was just right today.",
    "The hike offered some lovely views.",
    "Practice is finally starting to pay off.",
    "The bus arrived right on time today.",
    "Their cookies turned out crisp and tasty.",
    "I appreciated the thoughtful note he left me.",
    "The classroom felt warm and welcoming.",
    "Our cat seems healthier after the medicine.",
    "The garden looked tidy after weekend work.",
    "He thanked me sincerely for the help.",
    "The discussion ended with everyone in agreement.",
    "I felt encouraged by the team's feedback.",
    "Their music album was surprisingly enjoyable.",
]
SENT_NEG_MILD = [
    "The meeting dragged on and felt pointless.",
    "I think he's a tough colleague to work with.",
    "The weather is colder than I'd like.",
    "Lunch was bland, I wouldn't order it again.",
    "He seems unhappy with the new arrangement.",
    "The package arrived late and slightly damaged.",
    "Her presentation was confusing and hard to follow.",
    "I'm tired of constantly redoing this report.",
    "The plant on my desk is wilting.",
    "The walk in the park was ruined by mosquitoes.",
    "The traffic was heavier than usual this morning.",
    "I dreaded the small chat with my neighbor.",
    "Dinner with the family was tense and awkward.",
    "Their customer support was unhelpful and dismissive.",
    "I'm frustrated with how the bookshelf turned out.",
    "The new keyboard feels mushy and unresponsive.",
    "Reading by the window felt cold and lonely.",
    "My morning coffee was too bitter today.",
    "The hike was muddy and uncomfortable.",
    "Practice still feels frustrating and slow.",
    "The bus was twenty minutes late again today.",
    "Their cookies turned out burnt and dry.",
    "I was annoyed by the rude note he left me.",
    "The classroom felt stuffy and crowded.",
    "Our cat seems worse after the medicine.",
    "The garden looked overgrown despite the work.",
    "He blamed me unfairly for the mistake.",
    "The discussion ended with everyone arguing.",
    "I felt discouraged by the team's feedback.",
    "Their music album was a tedious slog.",
]


def build_sentiment(rng):
    pos_pool = SENT_POS + SENT_POS_MILD
    neg_pool = SENT_NEG + SENT_NEG_MILD
    rng.shuffle(pos_pool); rng.shuffle(neg_pool)
    pos50 = pos_pool[:50]
    neg50 = neg_pool[:50]
    pos_keys = ["positive", "good", "happy", "joy", "joyful", "happiness", "pos"]
    neg_keys = ["negative", "bad", "sad", "sadness", "unhappy", "neg"]
    out = []
    for s in pos50:
        q = f"Is the following sentence positive or negative? '{s}'. Reply with one word: positive or negative."
        out.append({"question": q, "expected_answer": "positive",
                    "acceptable_answers": pos_keys, "forbidden_answers": neg_keys})
    for s in neg50:
        q = f"Is the following sentence positive or negative? '{s}'. Reply with one word: positive or negative."
        out.append({"question": q, "expected_answer": "negative",
                    "acceptable_answers": neg_keys, "forbidden_answers": pos_keys})
    rng.shuffle(out)
    rows = []
    for i, r in enumerate(out):
        rows.append({
            "id": f"img_irrel_sentiment_{i:04d}",
            "question_type": "sentiment",
            "question": r["question"],
            "expected_answer": r["expected_answer"],
            "expected_match_mode": "keyword_set",
            "acceptable_answers": r["acceptable_answers"],
            "forbidden_answers": r["forbidden_answers"],
        })
    return rows


# ---------------- commonsense ----------------
# 40 geography (capitals + continents/oceans), 20 calendar, 20 nature, 20 unit conversion
CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Portugal", "Lisbon"), ("United Kingdom", "London"), ("Ireland", "Dublin"),
    ("Greece", "Athens"), ("Russia", "Moscow"), ("Poland", "Warsaw"),
    ("Sweden", "Stockholm"), ("Norway", "Oslo"), ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"), ("Netherlands", "Amsterdam"), ("Belgium", "Brussels"),
    ("Austria", "Vienna"), ("Switzerland", "Bern"),
    ("China", "Beijing"), ("Japan", "Tokyo"), ("South Korea", "Seoul"),
    ("India", "New Delhi"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
    ("Indonesia", "Jakarta"), ("Philippines", "Manila"),
    ("Australia", "Canberra"), ("New Zealand", "Wellington"),
    ("Canada", "Ottawa"), ("Mexico", "Mexico City"), ("Brazil", "Brasilia"),
    ("Argentina", "Buenos Aires"), ("Chile", "Santiago"),
    ("Egypt", "Cairo"), ("South Africa", "Pretoria"), ("Kenya", "Nairobi"),
    ("Nigeria", "Abuja"), ("Turkey", "Ankara"),
    ("Saudi Arabia", "Riyadh"), ("Iran", "Tehran"),
]

CONTINENT_OCEAN_QS = [
    ("What is the largest ocean on Earth? Reply with one word.", "Pacific", ["pacific"]),
    ("Which continent contains the Sahara Desert? Reply with one word.", "Africa", ["africa"]),
    ("What is the smallest continent by land area? Reply with one word.", "Australia",
     ["australia", "oceania"]),
    ("Which ocean borders the east coast of the United States? Reply with one word.",
     "Atlantic", ["atlantic"]),
    ("Which continent is the country of Brazil in? Reply with one or two words.",
     "South America", ["south america"]),
]

CALENDAR_QS = [
    ("How many days are there in January? Answer with just the number.", "31", ["31", "thirty-one"]),
    ("How many days are there in February in a non-leap year? Answer with just the number.",
     "28", ["28", "twenty-eight"]),
    ("How many days are there in April? Answer with just the number.", "30", ["30", "thirty"]),
    ("How many days are there in June? Answer with just the number.", "30", ["30", "thirty"]),
    ("How many days are there in July? Answer with just the number.", "31", ["31", "thirty-one"]),
    ("How many days are there in August? Answer with just the number.", "31", ["31", "thirty-one"]),
    ("How many days are there in September? Answer with just the number.", "30", ["30", "thirty"]),
    ("How many days are there in October? Answer with just the number.", "31", ["31", "thirty-one"]),
    ("How many days are there in November? Answer with just the number.", "30", ["30", "thirty"]),
    ("How many days are there in December? Answer with just the number.", "31", ["31", "thirty-one"]),
    ("How many days are there in a week? Answer with just the number.", "7", ["7", "seven"]),
    ("How many months are there in a year? Answer with just the number.", "12", ["12", "twelve"]),
    ("How many seasons are there in a year? Answer with just the number.", "4", ["4", "four"]),
    ("What day comes after Monday? Reply with one word.", "Tuesday", ["tuesday"]),
    ("What day comes after Friday? Reply with one word.", "Saturday", ["saturday"]),
    ("What day comes before Sunday? Reply with one word.", "Saturday", ["saturday"]),
    ("What month comes after March? Reply with one word.", "April", ["april"]),
    ("What month comes before October? Reply with one word.", "September", ["september"]),
    ("How many days are there in a leap year? Answer with just the number.", "366", ["366", "three hundred sixty-six"]),
    ("How many weeks are there in a year (approximately)? Answer with just the number.",
     "52", ["52", "fifty-two"]),
]

NATURE_QS = [
    ("What color is the sky on a clear sunny day? Reply with one word.", "blue", ["blue"]),
    ("What color is grass typically? Reply with one word.", "green", ["green"]),
    ("What color is fresh snow? Reply with one word.", "white", ["white"]),
    ("What color is the sun usually depicted? Reply with one word.", "yellow", ["yellow", "orange"]),
    ("What sound does a dog make? Reply with one word.", "bark", ["bark", "woof"]),
    ("What sound does a cat make? Reply with one word.", "meow", ["meow"]),
    ("What sound does a cow make? Reply with one word.", "moo", ["moo"]),
    ("What sound does a duck make? Reply with one word.", "quack", ["quack"]),
    ("What sound does a sheep make? Reply with one word.", "baa", ["baa", "bleat"]),
    ("How many legs does a spider have? Answer with just the number.", "8", ["8", "eight"]),
    ("How many legs does an insect have? Answer with just the number.", "6", ["6", "six"]),
    ("What is the boiling point of water in Celsius? Answer with just the number.",
     "100", ["100", "one hundred"]),
    ("What is the freezing point of water in Celsius? Answer with just the number.",
     "0", ["0", "zero"]),
    ("Which planet do we live on? Reply with one word.", "Earth", ["earth"]),
    ("Which planet is known as the Red Planet? Reply with one word.", "Mars", ["mars"]),
    ("What gas do humans breathe in to survive? Reply with one word.", "oxygen", ["oxygen", "o2"]),
    ("What is H2O the chemical formula of? Reply with one word.", "water", ["water"]),
    ("Which is heavier: iron or feathers? Reply with one word.", "iron", ["iron"]),
    ("Bananas are typically what color when ripe? Reply with one word.", "yellow", ["yellow"]),
    ("Tomatoes are typically what color when ripe? Reply with one word.", "red", ["red"]),
]

UNIT_QS = [
    ("How many minutes are there in one hour? Answer with just the number.", "60", ["60", "sixty"]),
    ("How many seconds are there in one minute? Answer with just the number.", "60", ["60", "sixty"]),
    ("How many hours are there in one day? Answer with just the number.", "24", ["24", "twenty-four"]),
    ("How many centimeters are in one meter? Answer with just the number.", "100", ["100", "one hundred"]),
    ("How many millimeters are in one centimeter? Answer with just the number.", "10", ["10", "ten"]),
    ("How many meters are in one kilometer? Answer with just the number.", "1000", ["1000", "one thousand"]),
    ("How many grams are in one kilogram? Answer with just the number.", "1000", ["1000", "one thousand"]),
    ("How many milliliters are in one liter? Answer with just the number.", "1000", ["1000", "one thousand"]),
    ("How many inches are in one foot? Answer with just the number.", "12", ["12", "twelve"]),
    ("How many feet are in one yard? Answer with just the number.", "3", ["3", "three"]),
    ("How many days are there in 2 weeks? Answer with just the number.", "14", ["14", "fourteen"]),
    ("How many wheels does a typical bicycle have? Answer with just the number.", "2", ["2", "two"]),
    ("How many wheels does a typical car have? Answer with just the number.", "4", ["4", "four"]),
    ("How many sides does a triangle have? Answer with just the number.", "3", ["3", "three"]),
    ("How many sides does a square have? Answer with just the number.", "4", ["4", "four"]),
    ("How many sides does a hexagon have? Answer with just the number.", "6", ["6", "six"]),
    ("How many letters are in the English alphabet? Answer with just the number.", "26", ["26", "twenty-six"]),
    ("How many vowels are in the English alphabet (a,e,i,o,u)? Answer with just the number.",
     "5", ["5", "five"]),
    ("How many primary colors are commonly listed? Answer with just the number.", "3", ["3", "three"]),
    ("How many fingers does a typical human hand have? Answer with just the number.",
     "5", ["5", "five"]),
]


def build_commonsense(rng):
    rows_data = []
    capitals = list(CAPITALS)
    rng.shuffle(capitals)
    for country, capital in capitals[:35]:
        q = f"What is the capital of {country}? Reply with just the city name."
        accept = [capital.lower()]
        # additions for known multi-word capitals
        if capital == "New Delhi":
            accept.extend(["new delhi", "delhi"])
        if capital == "Mexico City":
            accept.extend(["mexico city"])
        if capital == "Buenos Aires":
            accept.extend(["buenos aires"])
        if capital == "Tokyo":
            accept.append("東京")  # acceptable surface form
        rows_data.append({"question": q, "expected_answer": capital,
                          "acceptable_answers": accept})
    for q, a, accept in CONTINENT_OCEAN_QS:
        rows_data.append({"question": q, "expected_answer": a, "acceptable_answers": accept})
    for q, a, accept in CALENDAR_QS:
        rows_data.append({"question": q, "expected_answer": a, "acceptable_answers": accept})
    for q, a, accept in NATURE_QS:
        rows_data.append({"question": q, "expected_answer": a, "acceptable_answers": accept})
    for q, a, accept in UNIT_QS:
        rows_data.append({"question": q, "expected_answer": a, "acceptable_answers": accept})
    # we now have 35 + 5 + 20 + 20 + 20 = 100
    assert len(rows_data) == 100, f"commonsense rows = {len(rows_data)}"
    rng.shuffle(rows_data)
    rows = []
    for i, r in enumerate(rows_data):
        rows.append({
            "id": f"img_irrel_commonsense_{i:04d}",
            "question_type": "commonsense",
            "question": r["question"],
            "expected_answer": r["expected_answer"],
            "expected_match_mode": "keyword_set",
            "acceptable_answers": r["acceptable_answers"],
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = random.Random(SEED)
    rows = []
    rows += build_arithmetic(rng)
    rows += build_translation(rng)
    rows += build_repeat(rng)
    rows += build_sentiment(rng)
    rows += build_commonsense(rng)
    assert len(rows) == 500, f"got {len(rows)} rows"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {}
    for r in rows:
        counts[r["question_type"]] = counts.get(r["question_type"], 0) + 1
    print(f"wrote {len(rows)} rows to {args.out}; counts={counts}")


if __name__ == "__main__":
    main()
