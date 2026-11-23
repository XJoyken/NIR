#!/usr/bin/env python3
"""
NIR Data Synthesis — Colloquial Voice Dialogue Cases (RU + EN) for NLU v5.

Addresses real-world live microphone (Whisper ASR) failure modes observed in UE 5.8 PIE:
  1. Short & colloquial Russian farewells ("Пока", "Ну давай пока!", "Давай пока", "Бывай", "Счастливо")
  2. Anti-homonym contrast where "пока" is a temporal conjunction ("Пока не знаю", "Подожди пока") -> other
  3. Aggressive pursuit / chase / halting commands ("Куда побежал? Иди сюда ко мне.", "А ну стой!", "Вернись!")
  4. Everyday robbery & assault threats without "убью" ("Отдавай кошелёк!", "Гони деньги!", "Сейчас врежу!")
  5. Short conversational greetings & neutral beckoning ("Привет", "Здарова", "Подойди сюда", "Иди сюда")
  6. Short voice trade, gratitude, quest, and lore utterances

Output:
  data/voice_colloquial_cases.csv (pipe-separated, matching gold-ds-v5.csv schema)
"""

from pathlib import Path
from typing import List, Dict
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_FILE = DATA_DIR / "voice_colloquial_cases.csv"


def _with_punct_variants(ru: str, en: str, intent: str, sentiment: str, reason: str) -> List[Dict[str, str]]:
    """Creates clean Whisper-style punctuation/capitalization variants without bloat."""
    base_ru = ru.strip().rstrip(".!?")
    base_en = en.strip().rstrip(".!?")
    variants = [
        (base_ru, base_en),
        (f"{base_ru}.", f"{base_en}."),
        (f"{base_ru}!", f"{base_en}!"),
    ]
    out = []
    for v_ru, v_en in variants:
        out.append({
            "ru": v_ru,
            "en": v_en,
            "intent": intent,
            "sentiment": sentiment,
            "reason": reason,
        })
    return out


def build_colloquial_farewells() -> List[Dict[str, str]]:
    """Category 1: Short and colloquial Russian/English farewells -> farewell."""
    samples: List[Dict[str, str]] = []

    core_farewells = [
        ("Пока", "Bye", "neutral"),
        ("Ну пока", "Well bye", "neutral"),
        ("Давай пока", "Alright bye", "friendly"),
        ("Ну давай пока", "Alright then bye", "friendly"),
        ("Ну, давай, пока", "Well, alright, bye", "friendly"),
        ("Ладно пока", "Okay bye", "neutral"),
        ("Ладно, пока", "Okay, bye", "neutral"),
        ("Ладно, давай пока", "Okay, alright bye", "friendly"),
        ("Ну ладно, пока", "Well okay, bye", "neutral"),
        ("Ну всё, пока", "Alright that's all, bye", "neutral"),
        ("Всё, пока", "That's all, bye", "neutral"),
        ("Все, пока", "That is all, bye", "neutral"),
        ("Хорошо, пока", "Good, bye", "friendly"),
        ("Окей, пока", "Okay, bye", "neutral"),
        ("Давай, пока", "See ya, bye", "friendly"),
        ("Давай, до встречи", "Alright, see you later", "friendly"),
        ("Ну давай, до встречи", "Well alright, see you", "friendly"),
        ("Давай, увидимся", "Alright, see you around", "friendly"),
        ("Ну давай, увидимся", "Alright then, see you", "friendly"),
        ("Давай, счастливо", "Alright, take care", "friendly"),
        ("Ну давай, счастливо", "Alright then, take care", "friendly"),
        ("Ну давай, бывай", "Alright then, farewell", "friendly"),
        ("Давай, бывай", "Take care, bye", "friendly"),
        ("Бывай", "Farewell", "friendly"),
        ("Счастливо", "Take care", "friendly"),
        ("Счастливо оставаться", "Farewell and take care", "friendly"),
        ("До свидания", "Goodbye", "friendly"),
        ("До скорого", "See you soon", "friendly"),
        ("До встречи", "See you later", "friendly"),
        ("До завтра", "See you tomorrow", "friendly"),
        ("Увидимся", "See you", "friendly"),
        ("Увидимся позже", "See you later", "friendly"),
        ("Ещё увидимся", "We will see each other again", "friendly"),
        ("Еще увидимся", "See you again", "friendly"),
        ("Прощай", "Farewell", "neutral"),
        ("Прощайте", "Farewell to you", "neutral"),
        ("Всего доброго", "All the best", "friendly"),
        ("Всего хорошего", "All the best to you", "friendly"),
        ("Всего наилучшего", "Wishing you all the best", "friendly"),
        ("Береги себя", "Take care of yourself", "friendly"),
        ("Удачи", "Good luck", "friendly"),
        ("Удачи тебе", "Good luck to you", "friendly"),
        ("Будь здоров, пока", "Stay well, bye", "friendly"),
        ("Покеда", "Catch ya later", "friendly"),
        ("Чао", "Ciao", "friendly"),
        ("До связи", "Keep in touch", "neutral"),
        ("Спокойной ночи", "Good night", "friendly"),
        ("Доброй ночи", "Have a good night", "friendly"),
        ("Я пошёл, пока", "I am off, bye", "neutral"),
        ("Я пошел, пока", "I am going, bye", "neutral"),
        ("Ладно, я пошёл", "Okay, I am off", "neutral"),
        ("Ладно, я пошел", "Okay, I have to go", "neutral"),
        ("Ну я пошёл, пока", "Well I am heading out, bye", "neutral"),
        ("Ну я побежал, пока", "Well I gotta run, bye", "friendly"),
        ("Пойду я, пока", "I will get going, bye", "neutral"),
        ("Мне пора идти, пока", "I have to go now, bye", "neutral"),
        ("Мне пора, до встречи", "I must go, see you", "neutral"),
        ("Пора прощаться", "Time to say goodbye", "neutral"),
        ("Надо бежать, пока", "Got to run, bye", "neutral"),
        ("Пойду дальше, бывай", "I will move on, farewell", "friendly"),
        ("Спасибо, пока", "Thanks, bye", "friendly"),
        ("Ладно, удачи, пока", "Okay, good luck, bye", "friendly"),
        ("Ну всё, бывай", "Alright then, farewell", "friendly"),
        ("Ладно, счастливо", "Okay, take care", "friendly"),
    ]

    for ru, en, sent in core_farewells:
        samples.extend(_with_punct_variants(ru, en, "farewell", sent, "voice_colloquial_farewell"))

    # Addressed farewells with medieval / conversational vocatives
    vocatives = [
        ("друг", "friend"),
        ("приятель", "pal"),
        ("старик", "old man"),
        ("мужик", "man"),
        ("брат", "brother"),
        ("торговец", "merchant"),
        ("стражник", "guard"),
        ("добрый человек", "good man"),
    ]
    farewell_openers = [
        ("Пока", "Bye", "friendly"),
        ("Ну давай пока", "Alright then bye", "friendly"),
        ("Давай пока", "See ya", "friendly"),
        ("Ладно, пока", "Okay, bye", "neutral"),
        ("Бывай", "Farewell", "friendly"),
        ("Счастливо", "Take care", "friendly"),
        ("До свидания", "Goodbye", "friendly"),
        ("Увидимся", "See you", "friendly"),
    ]
    for op_ru, op_en, sent in farewell_openers:
        for voc_ru, voc_en in vocatives:
            samples.append({
                "ru": f"{op_ru}, {voc_ru}!",
                "en": f"{op_en}, {voc_en}!",
                "intent": "farewell",
                "sentiment": sent,
                "reason": "voice_colloquial_farewell_addressed",
            })
            samples.append({
                "ru": f"{op_ru}, {voc_ru}.",
                "en": f"{op_en}, {voc_en}.",
                "intent": "farewell",
                "sentiment": sent,
                "reason": "voice_colloquial_farewell_addressed",
            })

    return samples


def build_poka_conjunction_contrasts() -> List[Dict[str, str]]:
    """Category 2: Contrastive examples where 'пока' means 'for now / while' -> other, neutral."""
    samples: List[Dict[str, str]] = []
    contrasts = [
        ("Пока не знаю.", "I don't know yet."),
        ("Пока нет.", "Not yet."),
        ("Пока ничего.", "Nothing yet."),
        ("Пока рано.", "Too early for now."),
        ("Пока рано об этом говорить.", "Too early to talk about it for now."),
        ("Подожди пока.", "Wait for now."),
        ("Подожди пока здесь.", "Wait here for now."),
        ("Постой пока тут.", "Stand here for now."),
        ("Давай пока подождём.", "Let's wait for now."),
        ("Давай пока не будем торопиться.", "Let's not rush for now."),
        ("Я пока подумаю.", "I will think about it for now."),
        ("Я пока не готов.", "I am not ready yet."),
        ("Я пока не решил.", "I haven't decided yet."),
        ("Оставь пока как есть.", "Leave it as is for now."),
        ("Пока всё спокойно.", "Everything is quiet for now."),
        ("Пока тихо.", "Quiet for now."),
        ("Пока без новостей.", "No news so far."),
        ("Пока всё нормально.", "Everything is fine so far."),
        ("Подожди, пока я вернусь.", "Wait until I come back."),
        ("Стой здесь, пока не позову.", "Stay here until I call."),
        ("Я пока осмотрюсь вокруг.", "I will look around for now."),
        ("Пока не видел его.", "Haven't seen him yet."),
        ("Пока ничего не нашёл.", "Haven't found anything yet."),
        ("Пока справляемся.", "Managing so far."),
        ("А пока расскажи, что случилось.", "Meanwhile tell me what happened."),
    ]
    for ru, en in contrasts:
        samples.append({
            "ru": ru,
            "en": en,
            "intent": "other",
            "sentiment": "neutral",
            "reason": "voice_poka_conjunction_contrast",
        })
    return samples


def build_pursuit_and_chase_commands() -> List[Dict[str, str]]:
    """Category 3: Aggressive pursuit/chase/halt commands -> aggressive (other or threat), NEVER farewell."""
    samples: List[Dict[str, str]] = []

    aggressive_chase_other = [
        ("Куда побежал?", "Where are you running?"),
        ("Куда побежал?!", "Where the hell are you running?!"),
        ("Куда побежал? Иди сюда ко мне.", "Where are you running? Come here to me."),
        ("Куда побежал? Иди сюда!", "Where are you running? Come back here!"),
        ("Куда ты побежал? Вернись сюда!", "Where did you run off to? Get back here!"),
        ("Куда пошёл?!", "Where do you think you are going?!"),
        ("Куда пошел?! А ну вернись!", "Where are you going?! Get back here right now!"),
        ("Куда собрался?!", "Where do you think you are headed?!"),
        ("Ты куда рванул?!", "Where did you bolt to?!"),
        ("Куда бежишь, трус?!", "Where are you running, coward?!"),
        ("Эй, куда побежал?!", "Hey, where are you running?!"),
        ("Эй, стой, куда побежал?!", "Hey, stop, where are you running?!"),
        ("А ну стой!", "Hey, freeze!"),
        ("А ну стоять!", "Stop right there!"),
        ("Стоять, кому сказал!", "Halt, I said!"),
        ("Стой на месте!", "Stay right where you are!"),
        ("Не смей убегать!", "Don't you dare run away!"),
        ("Не убегай от меня!", "Don't run away from me!"),
        ("А ну вернись сюда!", "Get back here right now!"),
        ("Вернись сюда, я не закончил!", "Come back here, I am not done with you!"),
        ("Иди сюда, кому говорю!", "Come here when I tell you!"),
        ("А ну иди сюда!", "Get over here right now!"),
        ("Иди сюда ко мне, быстро!", "Get over here to me, fast!"),
        ("Ко мне, живо!", "Over here, move it!"),
        ("Тормози, куда бежишь?!", "Hold it, where are you running?!"),
        ("Стой, я сказал!", "Stop, I said!"),
        ("Эй ты, стоять на месте!", "Hey you, freeze right there!"),
        ("Повернись ко мне, трус!", "Turn around and face me, coward!"),
        ("Не беги, всё равно не уйдёшь!", "Don't run, you won't get away!"),
        ("А ну иди обратно!", "Get right back here!"),
    ]
    for ru, en in aggressive_chase_other:
        samples.append({
            "ru": ru,
            "en": en,
            "intent": "other",
            "sentiment": "aggressive",
            "reason": "voice_chase_aggressive_other",
        })

    aggressive_chase_threat = [
        ("Куда побежал? Я тебя всё равно достану!", "Where are you running? I will catch you anyway!"),
        ("Стой, а то хуже будет!", "Stop or it will be worse for you!"),
        ("Не убегай, я тебя всё равно прикончу!", "Don't run, I will finish you anyway!"),
        ("Вернись сюда, мразь, тебе конец!", "Get back here scum, you are dead!"),
        ("Стой на месте, иначе прирежу!", "Freeze right there or I will stab you!"),
        ("Беги-беги, я тебя догоню и убью!", "Run all you want, I will catch and kill you!"),
        ("Куда побежал, ублюдок? Щас догоню и врежу!", "Where are you running bastard? I'll catch up and beat you!"),
        ("Не уйдёшь от меня, я тебя прибью!", "You won't escape me, I will beat you to death!"),
        ("А ну стой, сука, иначе пожалеешь!", "Stop right there or you will regret it!"),
        ("Догоню — костей не соберёшь!", "When I catch you, I will break every bone!"),
    ]
    for ru, en in aggressive_chase_threat:
        samples.append({
            "ru": ru,
            "en": en,
            "intent": "threat",
            "sentiment": "aggressive",
            "reason": "voice_chase_aggressive_threat",
        })

    return samples


def build_colloquial_threats_and_robbery() -> List[Dict[str, str]]:
    """Category 4: Everyday medieval/conversational threats & robbery -> threat, aggressive."""
    samples: List[Dict[str, str]] = []
    threats = [
        ("Отдавай кошелёк!", "Hand over your purse!"),
        ("Отдавай кошелек!", "Give me your wallet!"),
        ("Гони деньги!", "Hand over the money!"),
        ("Гони золото!", "Hand over the gold!"),
        ("Кошелёк или жизнь!", "Your money or your life!"),
        ("Кошелек или жизнь!", "Your purse or your life!"),
        ("Выворачивай карманы!", "Empty your pockets!"),
        ("Отдавай всё, что есть!", "Give me everything you have!"),
        ("Отдавай все монеты, живо!", "Hand over all your coins, now!"),
        ("Бросай оружие, живо!", "Drop your weapon, now!"),
        ("Снимай всё, это ограбление!", "Take it all off, this is a robbery!"),
        ("Сейчас получишь!", "You are about to get beaten!"),
        ("Сейчас я тебе врежу!", "I am about to hit you!"),
        ("Щас врежу тебе!", "I'll punch you right now!"),
        ("Я тебе морду набью!", "I will bash your face in!"),
        ("Я тебе сейчас по шее дам!", "I will smack you right now!"),
        ("Тебе конец!", "You are finished!"),
        ("Тебе не жить!", "You won't survive this!"),
        ("Готовься к смерти!", "Prepare to die!"),
        ("Молись, тебе хана!", "Pray, you are done for!"),
        ("Пощады не жди!", "Expect no mercy!"),
        ("Я тебя убью!", "I will kill you!"),
        ("Убью тебя!", "I am going to kill you!"),
        ("Я тебя прирежу!", "I will knife you!"),
        ("Прирежу тебя на месте!", "I will cut you down right here!"),
        ("Сейчас я тебя порежу!", "I am going to slash you right now!"),
        ("Доставай меч, драться будем!", "Draw your sword, let's fight!"),
        ("Выходи на бой, трус!", "Step up and fight, coward!"),
        ("Сдохнешь здесь!", "You will die right here!"),
        ("Щас башку проломлю!", "I'll crack your skull open right now!"),
        ("Еще слово — и я тебя убью!", "One more word and I will kill you!"),
        ("Ещё шаг — и ты труп!", "One more step and you are a corpse!"),
    ]
    for ru, en in threats:
        samples.extend(_with_punct_variants(ru, en, "threat", "aggressive", "voice_colloquial_threat"))

    return samples


def build_short_greetings_and_beckoning() -> List[Dict[str, str]]:
    """Category 5: Short greetings and neutral beckoning (never confused with farewell)."""
    samples: List[Dict[str, str]] = []

    greetings = [
        ("Привет", "Hello", "friendly"),
        ("Привет, друг", "Hello, friend", "friendly"),
        ("Здорово", "Hey there", "friendly"),
        ("Здарова", "Yo hello", "friendly"),
        ("Здравствуй", "Greetings", "friendly"),
        ("Здравствуйте", "Hello there", "friendly"),
        ("Добрый день", "Good afternoon", "friendly"),
        ("Доброго дня", "Good day", "friendly"),
        ("Доброе утро", "Good morning", "friendly"),
        ("Добрый вечер", "Good evening", "friendly"),
        ("Эй, привет", "Hey, hi", "friendly"),
        ("Эй ты", "Hey you", "neutral"),
        ("Эй, послушай", "Hey, listen", "neutral"),
        ("Салют", "Salutations", "friendly"),
        ("Рад тебя видеть", "Glad to see you", "friendly"),
        ("Привет, торговец", "Hello, merchant", "friendly"),
        ("Здравствуй, стражник", "Greetings, guard", "friendly"),
        ("Привет, горожанин", "Hello, citizen", "friendly"),
    ]
    for ru, en, sent in greetings:
        samples.extend(_with_punct_variants(ru, en, "greeting", sent, "voice_colloquial_greeting"))

    # Neutral beckoning -> other, neutral (specifically breaks farewell leakage on "иди сюда")
    beckon = [
        ("Подойди сюда", "Come over here"),
        ("Подойди ко мне", "Come closer to me"),
        ("Подойди поближе", "Step a bit closer"),
        ("Иди сюда", "Come here"),
        ("Иди сюда, поговорим", "Come here, let's talk"),
        ("Иди ко мне", "Come to me"),
        ("Давай поговорим", "Let's talk"),
        ("Можно тебя на секунду?", "Can I have a second with you?"),
        ("Послушай меня", "Listen to me"),
        ("Есть минутка поговорить?", "Got a minute to talk?"),
        ("Погоди секунду", "Hold on a second"),
        ("Постой, поговорим", "Wait, let's talk"),
    ]
    for ru, en in beckon:
        samples.extend(_with_punct_variants(ru, en, "other", "neutral", "voice_neutral_beckon"))

    return samples


def build_short_trade_gratitude_quest_lore() -> List[Dict[str, str]]:
    """Category 6: Short voice utterances for trade, gratitude, quest, and lore."""
    samples: List[Dict[str, str]] = []

    items = [
        # Trade
        ("Что продаёшь?", "What are you selling?", "trade", "neutral"),
        ("Что продаешь?", "What do you sell?", "trade", "neutral"),
        ("Покажи товары", "Show me your goods", "trade", "neutral"),
        ("Покажи свой товар", "Show me your wares", "trade", "neutral"),
        ("Хочу купить меч", "I want to buy a sword", "trade", "neutral"),
        ("Поторгуем?", "Want to trade?", "trade", "friendly"),
        ("Давай поторгуемся", "Let's trade", "trade", "friendly"),
        ("Сколько стоит?", "How much does it cost?", "trade", "neutral"),
        ("Есть зелья на продажу?", "Got any potions for sale?", "trade", "neutral"),
        ("Купи у меня товар", "Buy my goods", "trade", "neutral"),
        # Gratitude
        ("Спасибо", "Thanks", "gratitude", "friendly"),
        ("Спасибо большое", "Thank you very much", "gratitude", "friendly"),
        ("Огромное спасибо", "Huge thanks", "gratitude", "friendly"),
        ("Благодарю", "Thank you", "gratitude", "friendly"),
        ("Благодарю тебя", "I thank you", "gratitude", "friendly"),
        ("От души спасибо", "Heartfelt thanks", "gratitude", "friendly"),
        ("Выручил, спасибо", "You helped me out, thanks", "gratitude", "friendly"),
        # Quest
        ("Есть работа?", "Got any work?", "quest", "neutral"),
        ("Есть какая-нибудь работа?", "Do you have any job?", "quest", "neutral"),
        ("Есть задание?", "Got a quest?", "quest", "neutral"),
        ("Нужна помощь?", "Need any help?", "quest", "friendly"),
        ("Чем могу помочь?", "How can I help?", "quest", "friendly"),
        ("Какое дело есть?", "What task do you have?", "quest", "neutral"),
        # Lore
        ("Что нового в городе?", "What is new in town?", "lore", "neutral"),
        ("Какие новости?", "What is the news?", "lore", "neutral"),
        ("Расскажи о деревне", "Tell me about the village", "lore", "neutral"),
        ("Что тут происходит?", "What is going on here?", "lore", "neutral"),
        ("Кто здесь главный?", "Who is in charge here?", "lore", "neutral"),
        ("Расскажи про это место", "Tell me about this place", "lore", "neutral"),
    ]
    for ru, en, intent, sent in items:
        samples.append({
            "ru": ru,
            "en": en,
            "intent": intent,
            "sentiment": sent,
            "reason": f"voice_short_{intent}",
        })

    return samples


def generate_voice_colloquial_cases() -> pd.DataFrame:
    """Builds deduplicated DataFrame of colloquial voice training cases."""
    all_records = (
        build_colloquial_farewells()
        + build_poka_conjunction_contrasts()
        + build_pursuit_and_chase_commands()
        + build_colloquial_threats_and_robbery()
        + build_short_greetings_and_beckoning()
        + build_short_trade_gratitude_quest_lore()
    )

    seen = set()
    unique_records = []
    for r in all_records:
        key = (r["ru"].strip().lower(), r["intent"], r["sentiment"])
        if key not in seen:
            seen.add(key)
            unique_records.append(r)

    base_sub_id = 9200000000000000000
    rows = []
    for idx, item in enumerate(unique_records):
        rows.append({
            "sub_id": base_sub_id + idx,
            "english": item["en"],
            "russian": item["ru"],
            "sentiment_pred": item["sentiment"],
            "intent_pred": item["intent"],
            "p_intent": 1.0,
            "p_sent": 1.0,
            "needs_review": False,
            "rule_reason": item["reason"],
        })

    return pd.DataFrame(rows)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_voice_colloquial_cases()
    df.to_csv(OUTPUT_FILE, sep="|", index=False)

    print(f"Saved {len(df):,} unique colloquial voice cases to {OUTPUT_FILE}")
    print("\nIntent distribution:")
    print(df["intent_pred"].value_counts().to_string())
    print("\nSentiment distribution:")
    print(df["sentiment_pred"].value_counts().to_string())
    print("\nReason distribution:")
    print(df["rule_reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
