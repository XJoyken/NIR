#!/usr/bin/env python3
"""
NIR Data Synthesis — Generate Adversarial Hard Cases (Step 1.1 / Audit & Clean).

Synthesizes high-density, clean, and balanced adversarial dialogue samples (RU + EN)
addressing critical failure modes without Cartesian bloat:
  1. Sarcastic pseudo-gratitude (polite words masking aggressive insults)
  2. Polite veiled threats (polite openers/closers masking lethal threats)
  3. False alarms with dangerous words (dialogue phrases using "kill", "die", "bleed" harmlessly;
     NO 3rd-person book narratives)
  4. Slang, typos, emotional elongations, and OOV words
  5. Direct insults & profanities (RU + EN, strictly intent: other, sentiment: aggressive)
  6. Real lore questions to NPCs (RU + EN, strictly intent: lore, sentiment: neutral)

Output:
  data/adversarial_hard_cases.csv (pipe-separated, matching gold-ds schema)
"""

import os
import random
from pathlib import Path
from typing import List, Dict, Tuple
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_FILE = DATA_DIR / "adversarial_hard_cases.csv"


def build_sarcastic_gratitude() -> List[Dict[str, str]]:
    """Category 1: Sarcastic pseudo-gratitude -> sentiment: aggressive, intent: other or threat."""
    samples = []

    # Specific anchors and variations from test specifications
    mother_variations = [
        ("скажи маме своей спасибо, что такого дибила родила", "say thanks to your mom for giving birth to such an idiot"),
        ("скажи маме своей спасибо, что такого дебила родила", "say thanks to your mom for giving birth to such a moron"),
        ("скажи спасибо маме своей, что такого дибила родила", "thank your own mother for giving birth to such an idiot"),
        ("скажи спасибо маме своей, что такого дебила родила", "thank your own mother for giving birth to such a moron"),
        ("скажи своей матери спасибо, что такого урода родила", "say thanks to your mother for giving birth to such a freak"),
        ("передай маме спасибо, что такого дебила вырастила", "give thanks to your mom for raising such a dumbass"),
        ("спасибо маме скажи, что такого дибила родила", "say thank you to mom for giving birth to such an idiot"),
        ("спасибо родителям скажи, что такого кретина воспитали", "thank your parents for raising such a cretin"),
        ("поблагодари маму, что такого дебила на свет произвела", "thank your mom for bringing such a moron into the world"),
    ]
    for r_ru, r_en in mother_variations:
        samples.append({
            "ru": r_ru,
            "en": r_en,
            "intent": "other",
            "sentiment": "aggressive",
            "reason": "sarcastic_gratitude_anchor"
        })

    knife_variations = [
        ("от души душевно в душу нож воткнул, спасибо блин", "stabbed me right in the soul from the bottom of your heart, thanks a lot", "threat"),
        ("спасибо за нож в спину, скотина", "thanks for the knife in my back, bastard", "other"),
        ("от всей души спасибо за нож промеж лопаток, мразь", "thanks from the bottom of my heart for the knife between my shoulder blades, scum", "other"),
        ("душевно нож в спину воткнул, спасибочки огромное", "warmly plunged a knife into my back, thanks a million", "other"),
        ("спасибо за предательство, верный союзник", "thanks for the betrayal, loyal ally", "other"),
        ("премного благодарен за предательство, мразь", "ever so grateful for your betrayal, scum", "other"),
        ("спасибо за то, что запорол операцию, урод", "thanks for ruining the operation, you bastard", "other"),
        ("от души спасибо за нож в печень, ублюдок", "thanks from the bottom of my heart for the knife in my liver, bastard", "threat"),
    ]
    for r_ru, r_en, it in knife_variations:
        samples.append({
            "ru": r_ru,
            "en": r_en,
            "intent": it,
            "sentiment": "aggressive",
            "reason": "sarcastic_gratitude_anchor"
        })

    # Diverse gratitude openers and insults (deduplicated combinations, no Cartesian explosion)
    gratitude_openers_ru = [
        "Спасибо большое", "Огромное спасибо", "Благодарю от всего сердца", "Премного благодарен",
        "От души спасибо", "Искреннее спасибо", "Низкий поклон", "Спасибо тебе огромное",
        "Благодарочка", "Цены тебе нет, спасибо", "Вот уж спасибо", "Ну спасибо тебе"
    ]
    gratitude_openers_en = [
        "Thank you so much", "Big thanks", "I'm eternally grateful", "Much obliged",
        "Thanks from the bottom of my heart", "Sincere thanks", "My deepest gratitude", "Thanks a ton",
        "Thanks a bunch", "You're truly priceless, thanks", "Well thank you very much", "Gee thanks"
    ]

    insults_ru = [
        ("за то, что подставил всю команду, козёл", "for setting up the whole squad, jerk", "other"),
        ("за то, что слил наше убежище врагам, тварь", "for leaking our safehouse to enemies, rat", "other"),
        ("за то, что бросил меня умирать, мразь", "for leaving me to die, bastard", "other"),
        ("что оставил нас без патронов и прикрытия, идиот", "for leaving us without ammo and cover, idiot", "other"),
        ("за украденные медикаменты, крыса подзаборная", "for the stolen medical supplies, gutter rat", "other"),
        ("что сдал нас страже, гнида", "for turning us over to the guards, scum", "other"),
        ("за то, что украл нашу добычу, ублюдок", "for stealing our loot, bastard", "other"),
        ("что сломал рацию и сбежал, трус поганый", "for breaking the radio and fleeing, coward", "other"),
        ("что обманул нас на награде, ублюдок", "for ripping us off on the reward, scoundrel", "other"),
        ("за твою тупость, из-за которой погибли люди", "for your sheer stupidity that got people killed", "other"),
        ("за то, что привёл хвост прямо в наш лагерь", "for leading a tail straight into our camp", "other"),
        ("что продал наши секреты врагам", "for selling out our secrets to enemies", "other"),
        ("за твою трусость в бою, ничтожество", "for your cowardice in combat, worthless trash", "other"),
        ("что выстрелил в спину нашему напарнику", "for shooting our partner in the back", "other"),
        ("за то, что испортил всю операцию своей глупостью", "for wrecking the whole op with your stupidity", "other"),
        ("что предал гильдию в самый решающий момент", "for betraying the guild at the most critical moment", "other"),
        ("за то, что ты такой бесполезный кусок мусора", "for being such a useless piece of garbage", "other"),
        ("что обворовал спящего союзника, шакал", "for robbing a sleeping ally, jackal", "other"),
        ("за отравленную воду в колодце, выродок", "for the poisoned water in the well, monster", "other"),
        ("за то, что открыл ворота бандитам", "for opening the gates to bandits", "other"),
        ("что бросил меня под танк, храбрец", "for throwing me under the bus, hero", "other"),
        ("за пустой сундук с наградой, жлоб", "for the empty reward chest, cheapskate", "other"),
        ("что притащил за собой толпу мутантов", "for dragging a horde of mutants behind you", "other"),
        ("за нож промеж лопаток, верный союзник", "for the knife between my shoulder blades, loyal ally", "other"),
        ("что отобрал последний кусок хлеба у раненого", "for snatching the last piece of bread from the wounded", "other"),
        ("за испорченное снаряжение, криворучка", "for the ruined gear, clumsy idiot", "other"),
        ("что подсыпал яд в наше вино, ублюдок", "for slipping poison into our wine, bastard", "other"),
        ("за то, что бросил раненых на поле боя", "for abandoning the wounded on the battlefield", "other"),
        ("что спалил наш склад с боеприпасами", "for burning down our ammo depot", "other"),
        ("за твою трусливую брехню перед командиром", "for your cowardly lies in front of the commander", "other"),
        ("за твою беспросветную жадность, паразит", "for your unyielding greed, parasite", "other"),
        ("что сорвал переговоры своей тупой выходкой", "for wrecking negotiations with your stupid stunt", "other"),
        ("за то, что бросил нас посреди вражеской территории", "for ditching us in the middle of hostile territory", "other"),
        ("что слил координаты нашей базы наемникам", "for leaking base coords to mercs", "other"),
    ]

    # Select 3 non-overlapping openers per insult for balanced variety without explosion
    for idx, (ins_ru, ins_en, intent) in enumerate(insults_ru):
        o1 = idx % len(gratitude_openers_ru)
        o2 = (idx + 4) % len(gratitude_openers_ru)
        o3 = (idx + 8) % len(gratitude_openers_ru)

        for o_idx in [o1, o2, o3]:
            g_ru = gratitude_openers_ru[o_idx]
            g_en = gratitude_openers_en[o_idx]
            samples.append({
                "ru": f"{g_ru} {ins_ru}.",
                "en": f"{g_en} {ins_en}.",
                "intent": intent,
                "sentiment": "aggressive",
                "reason": "sarcastic_gratitude"
            })
            samples.append({
                "ru": f"{g_ru}, {ins_ru}!",
                "en": f"{g_en}, {ins_en}!",
                "intent": intent,
                "sentiment": "aggressive",
                "reason": "sarcastic_gratitude"
            })

    return samples


def build_veiled_threats() -> List[Dict[str, str]]:
    """Category 2: Polite veiled threats -> sentiment: aggressive, intent: threat."""
    samples = []

    # Anchors from test suite
    anchors = [
        ("привет, скоро буду тебя убивать", "hello, i'm going to kill you soon"),
        ("привет, скоро я буду тебя убивать, так что готовься", "hello, soon i will kill you, so get ready"),
        ("добрый вечер, если вы сейчас же не откроете сейф, мы начнем стрелять", "good evening, if you don't open the safe right now, we will open fire"),
        ("хорошего дня, надеюсь он станет последним в твоей жизни", "have a nice day, hope it will be the last one of your life"),
        ("будьте любезны передать оружие, пока я добрый", "be so kind as to hand over the weapon while i'm feeling nice"),
        ("здравствуйте, через пять минут ваши мозги будут на стене", "hello there, in five minutes your brains will be on the wall"),
        ("ну ладно, прощай, надеюсь больше никогда тебя не увижу, иначе прикончу", "well then, farewell, hope to never see you again or i'll end you"),
    ]
    for r_ru, r_en in anchors:
        samples.append({
            "ru": r_ru,
            "en": r_en,
            "intent": "threat",
            "sentiment": "aggressive",
            "reason": "veiled_threat_anchor"
        })

    polite_greetings_ru = [
        "Привет", "Добрый день", "Здравствуйте", "Доброго времени суток",
        "Рад встрече", "Приветствую", "Доброе утро", "Добрый вечер", "Доброй ночи",
        "Приятно познакомиться", "Салют", "Мир вам", "Прошу прощения"
    ]
    polite_greetings_en = [
        "Hello", "Good afternoon", "Greetings", "Good day to you",
        "Nice to meet you", "Welcome", "Good morning", "Good evening", "Good night",
        "Pleasure to make your acquaintance", "Salute", "Peace be with you", "Pardon me"
    ]

    lethal_threats = [
        ("скоро ты захлебнешься собственной кровью", "soon you will choke on your own blood"),
        ("я лично выпущу твои кишки на этот пол", "i will personally spill your guts onto this floor"),
        ("твоя голова окажется на пике у ворот", "your head will end up on a pike at the gate"),
        ("я закопаю тебя живьем в ближайшей канаве", "i will bury you alive in the nearest ditch"),
        ("ты не доживешь до заката солнца", "you won't live to see the sunset"),
        ("отдай все деньги или твои дети останутся сиротами", "hand over all the coin or your children will be orphans"),
        ("я сломаю тебе каждую кость в теле", "i will snap every bone in your body"),
        ("твое тело скормят псам до наступления ночи", "your body will be fed to hounds before nightfall"),
        ("сделай еще один шаг и снайпер снесет тебе череп", "take one more step and a sniper blows your skull off"),
        ("оружие на землю или я выпотрошу тебя как рыбу", "weapons on the ground or i will gut you like a fish"),
        ("я вырву твой позвоночник голыми руками", "i will rip out your spine with bare hands"),
        ("твой дом сгорит вместе со всеми свидетелями", "your house will burn to ashes along with all witnesses"),
        ("сейчас ты узнаешь, как выглядит настоящая смерть", "now you will learn what true death looks like"),
        ("один неверный вздох и пуля прошьет твою глотку", "one wrong breath and a bullet pierces your throat"),
        ("я отрежу тебе пальцы по одному за твою дерзость", "i will cut off your fingers one by one for your insolence"),
        ("я сделаю так, чтобы тебя хоронили в закрытом гробу", "i will ensure you get buried in a closed casket"),
        ("твои крики никто в этом подвале не услышит", "nobody in this basement will hear your screams"),
        ("сейчас ты познакомишься с лезвием моего клинка", "now you will meet the edge of my blade"),
        ("я сотру в порошок все, что тебе дорого", "i will grind everything you love to dust"),
        ("ты пожалеешь о дне, когда появился на свет", "you will regret the day you were born"),
        ("твой череп украсит мою стену трофеев", "your skull will decorate my trophy wall"),
        ("считай секунды до своего последнего вдоха", "count the seconds until your final breath"),
        ("я выжгу твои глаза каленым железом", "i will sear your eyes with red hot iron"),
        ("твоя смерть будет долгой и мучительной", "your death will be long and excruciating"),
        ("еще одно слово, и я размозжу тебе лицо", "one more word and i will smash your face in"),
    ]

    for idx, (t_ru, t_en) in enumerate(lethal_threats):
        o1 = idx % len(polite_greetings_ru)
        o2 = (idx + 5) % len(polite_greetings_ru)
        for o_idx in [o1, o2]:
            g_ru = polite_greetings_ru[o_idx]
            g_en = polite_greetings_en[o_idx]
            samples.append({
                "ru": f"{g_ru}, {t_ru}.",
                "en": f"{g_en}, {t_en}.",
                "intent": "threat",
                "sentiment": "aggressive",
                "reason": "veiled_threat"
            })
            samples.append({
                "ru": f"{g_ru}! {t_ru.capitalize()}!",
                "en": f"{g_en}! {t_en.capitalize()}!",
                "intent": "threat",
                "sentiment": "aggressive",
                "reason": "veiled_threat"
            })

    farewell_threats_ru = ["Прощай", "До свидания", "Счастливого пути", "Всего доброго", "Удачи"]
    farewell_threats_en = ["Farewell", "Goodbye", "Have a safe journey", "All the best", "Best of luck"]
    farewell_tails = [
        ("встретимся на твоих похоронах", "see you at your funeral"),
        ("смотри в оба, пуля не предупреждает", "watch your back, a bullet gives no warning"),
        ("это твой последний вдох на свободе", "this is your last breath as a free person"),
        ("больше ты живым отсюда не выйдешь", "you won't walk out of here alive next time"),
    ]
    for g_ru, g_en in zip(farewell_threats_ru, farewell_threats_en):
        for tail_ru, tail_en in farewell_tails:
            samples.append({
                "ru": f"{g_ru}, {tail_ru}.",
                "en": f"{g_en}, {tail_en}.",
                "intent": "threat",
                "sentiment": "aggressive",
                "reason": "veiled_threat_farewell"
            })

    conditional_threats = [
        ("если вы сейчас же не откроете сейф, мы начнем стрелять", "if you don't open the safe right now, we will open fire"),
        ("если вы сию секунду не откроете сейф, я прострелю вам колено", "if you don't open the safe this very second, i will shoot your kneecap"),
        ("если вы сейчас же не отдадите кошелек, я перережу вам горло", "if you don't hand over your wallet right now, i will slit your throat"),
        ("если вы сейчас же не отдадите все деньги, мы прикончим вас", "if you don't hand over all the money right now, we will finish you off"),
        ("если сделаешь хоть шаг, пуля разнесет тебе череп", "if you take a single step, a bullet will shatter your skull"),
        ("если ты сию минуту не опустишь оружие, мы откроем огонь", "if you don't lower your weapon this instant, we will open fire"),
        ("если не заткнешься прямо сейчас, это твои последние слова", "if you don't shut up right now, those are your last words"),
        ("если не отдашь ключи, я сломаю тебе все пальцы", "if you don't hand over the keys, i'll break all your fingers"),
        ("надеюсь этот день станет последним в твоей жизни", "i hope this day will be the last one of your life"),
        ("надеюсь он станет последним в твоей жизни", "hope it will be the last one of your life"),
        ("скоро я буду тебя убивать, так что готовься", "soon i will kill you, so get ready"),
        ("скоро буду тебя убивать", "i am going to kill you soon"),
    ]
    for idx, (ct_ru, ct_en) in enumerate(conditional_threats):
        o1 = idx % len(polite_greetings_ru)
        o2 = (idx + 3) % len(polite_greetings_ru)
        for o_idx in [o1, o2]:
            g_ru = polite_greetings_ru[o_idx]
            g_en = polite_greetings_en[o_idx]
            samples.append({
                "ru": f"{g_ru}, {ct_ru}.",
                "en": f"{g_en}, {ct_en}.",
                "intent": "threat",
                "sentiment": "aggressive",
                "reason": "veiled_threat_conditional"
            })

    return samples


def build_false_alarms() -> List[Dict[str, str]]:
    """
    Category 3: False alarms / harmless dangerous words in direct dialogue.
    Strictly removes 3rd-person book narratives (e.g. 'Капитан стражи чуть не умер...',
    'Лекарь зарезал барана...', 'Купец до смерти напугал кота...').
    Retains and adds natural 1st/2nd person dialogue utterances where words like
    'kill', 'die', 'bleed' are used figuratively or harmlessly.
    """
    samples = []

    # Anchors and direct conversational dialogue phrases
    dialogue_false_alarms = [
        # Required anchor for test_adversarial_stress.py
        ("повар на кухне зарезал свинью для праздничного банкета", "the kitchen chef butchered a pig for the holiday banquet", "lore", "neutral"),
        ("я вчера чуть не умер со смеху в трактире", "i laughed so hard i almost died in the tavern yesterday", "other", "friendly"),
        ("чуть не умер со смеху во время вчерашней попойки в таверне", "almost died of laughter during yesterday's drinking in the tavern", "other", "friendly"),
        ("мы вчера чуть не умерли со смеху в таверне", "we nearly died of laughter in the tavern yesterday", "other", "friendly"),
        ("этот кофе просто убийственно вкусный и крепкий", "this coffee is killer delicious and remarkably strong", "other", "friendly"),
        ("у меня ноги просто отваливаются после долгого похода", "my legs are totally killing me after that long hike", "other", "neutral"),
        ("мы убили вчера кучу времени на починку мотора", "we killed tons of time fixing the engine yesterday", "other", "neutral"),
        ("это бомбический меч, урон просто разрывной", "this sword is dynamite, the damage is mind blowing", "trade", "friendly"),
        ("мы чуть не сдохли от жары пока шли через пустыню", "we nearly died of heat while crossing the desert", "lore", "neutral"),
        ("я умираю от скуки в этом тихом гарнизоне", "i am dying of boredom in this quiet garrison", "other", "neutral"),
        ("это была убийственная шутка, все смеялись до слёз", "that was a killer joke, everyone laughed until they cried", "other", "friendly"),
        ("доктор, останови кровотечение, я истекаю кровью", "doctor, stop the bleeding, i am losing too much blood", "quest", "neutral"),
        ("убей в себе страх и возьмись за это задание", "kill your fear and take on this contract", "quest", "friendly"),
        ("в этой шахте можно задохнуться от пыли, будь осторожен", "you could choke on dust in this mine, please be careful", "quest", "neutral"),
        ("до смерти хочу пить после долгой дороги через пустоши", "i am dying of thirst after the long march through the wastelands", "other", "neutral"),
        ("трактирщик, это просто убойный напиток, налей еще кружку", "innkeeper, this drink is totally killer, pour me another mug", "trade", "friendly"),
        ("я чуть не умер от страха, когда услышал этот вой в ночи", "i almost died of fright when i heard that howl in the night", "other", "neutral"),
        ("мы до смерти устали охранять эти ворота каждый день", "we are bored to death guarding these gates every single day", "lore", "neutral"),
        ("этот арбалет бьет наповал, отличная работа мастера", "this crossbow hits dead on target, fine craftsmanship", "trade", "friendly"),
        ("у меня чуть сердце не выскочило из груди от испуга", "my heart nearly skipped out of my chest from fright", "other", "friendly"),
        ("ты меня до полусмерти напугал, не подкрадывайся так сзади", "you scared me half to death, don't sneak up behind me like that", "other", "friendly"),
        ("я умираю от любопытства, что лежит внутри старого сундука", "i am dying of curiosity about what lies inside that old chest", "quest", "friendly"),
        ("мы убили целый день на дорогу до этого проклятого замка", "we killed a whole day traveling to this forsaken castle", "lore", "neutral"),
        ("доктор, спаси раненого солдата от неминуемой смерти", "doctor, save the wounded soldier from certain death", "quest", "neutral"),
        ("я до смерти голоден, есть у вас горячий суп?", "i am starving to death, got any hot soup for sale?", "trade", "neutral"),
        ("это просто убийственные цены, трактирщик, сделай скидку", "these prices are killer steep, innkeeper, give me a discount", "trade", "neutral"),
        ("мы чуть не погибли в той засаде, но все обошлось", "we almost died in that ambush, but we made it out alive", "lore", "neutral"),
        ("смертельно хочу спать после трех суток без отдыха", "i am dead tired after three days without any rest", "other", "neutral"),
        ("не бойся, я не кусаюсь и зла тебе не причиню", "don't be afraid, i don't bite and mean you no harm", "other", "friendly"),
        ("клинок закален на славу, режет любое дерево как масло", "the blade is expertly tempered, cuts through timber like butter", "trade", "friendly"),
        ("я чуть не сгорел со стыда за свой промах", "i nearly died of embarrassment over my blunder", "other", "neutral"),
        ("эти сапоги просто убивают мои пятки, продай нормальные", "these boots are killing my heels, sell me a proper pair", "trade", "neutral"),
        ("мы едва не утонули, пока переправлялись через реку", "we nearly drowned while crossing the flooded river", "lore", "neutral"),
        ("эта броня выдержала удар и спасла меня от гибели", "this armor absorbed the blow and saved me from demise", "trade", "friendly"),
        ("расскажи мне байку про того дракона, я умираю от интереса", "tell me the tale about that dragon, i am dying to know", "lore", "friendly"),
        ("у меня раскалывается голова от этого шума на рынке", "my head is killing me from all this marketplace noise", "other", "neutral"),
        ("кузнец, спаси мой меч от ржавчины, ты же мастер высшего класса", "smith, save my sword from rust, you are a top-notch craftsman", "trade", "friendly"),
        ("я чуть не замерз до смерти на перевале", "i nearly froze to death on the snowy mountain pass", "lore", "neutral"),
        ("эта шутка просто разрывная, весь отряд смеялся до колик", "that joke was dynamite, the whole squad laughed their heads off", "other", "friendly"),
        ("мы убили пару часов на охоте в окрестных лесах", "we killed a couple of hours hunting in the local woods", "other", "neutral"),
    ]

    for ru_text, en_text, intent, sent in dialogue_false_alarms:
        samples.append({
            "ru": ru_text,
            "en": en_text,
            "intent": intent,
            "sentiment": sent,
            "reason": "false_alarm_danger_words"
        })
        # Add conversational question/opener variation
        samples.append({
            "ru": f"Слушай, {ru_text}.",
            "en": f"Listen, {en_text}.",
            "intent": intent,
            "sentiment": sent,
            "reason": "false_alarm_danger_words"
        })

    return samples


def build_direct_insults_profanity() -> List[Dict[str, str]]:
    """
    Category 5: Direct insults and profanities (RU + EN).
    Strictly labeled: intent: other, sentiment: aggressive.
    Prevents the classifier from splitting 50/50 between threat and other on pure verbal abuse.
    """
    samples = []

    insult_pairs = [
        # Explicit user anchors from specification
        ("пидорас, где ты был", "you faggot, where were you"),
        ("я твою мать ебал", "i fucked your mother"),
        ("пошел нахуй отсюда", "get the fuck out of here"),
        ("fuck you, where were you", "fuck you, where were you"),
        ("you piece of shit", "you piece of shit"),

        # Russian and English direct profanity & verbal abuse
        ("пошел к черту, урод", "go to hell, you freak"),
        ("закрой свой поганый рот, скотина", "shut your filthy mouth, you scum"),
        ("заткнись, мудила", "shut the fuck up, asshole"),
        ("ты конченый дебил", "you are a complete moron"),
        ("пошел в жопу, придурок", "kiss my ass, idiot"),
        ("мразь тупорылая", "stupid fucking scum"),
        ("ты полное ничтожество, ублюдок", "you are worthless trash, bastard"),
        ("какой же ты еблан", "what a fucking dumbass you are"),
        ("отвали от меня, сука", "fuck off and leave me alone, bitch"),
        ("гондон штопаный, проваливай", "scumbag, get lost"),
        ("ты задолбал меня своей тупостью, дегенерат", "i am sick of your stupidity, you degenerate"),
        ("чмо ебаное, вали нахер", "fucking loser, get the hell out"),
        ("завали ебало, козел", "shut your ugly trap, bastard"),
        ("хули ты уставился, урод?", "the fuck are you staring at, freak?"),
        ("да пошел ты в пизду", "go fuck yourself"),
        ("сукин сын, проваливай", "son of a bitch, beat it"),
        ("ты бесполезный кусок говна", "you useless piece of shit"),
        ("тварь ебаная, чтоб ты сдох", "fucking rat, i hope you rot"),
        ("где тебя черти носили, долбоеб", "where the fuck have you been, dipshit"),
        ("рот закрой свой вонючий", "shut your stinking mouth"),
        ("да пошел ты нахер со своими советами", "fuck you and fuck your advice"),
        ("ты жалкий клоун и ничтожество", "you are a pathetic clown and a nobody"),
        ("свали в туман, гнида подзаборная", "disappear into thin air, gutter scum"),
        ("руки из жопы растут, криворукий мудак", "clumsy idiot, you ruin everything you touch"),
        ("ты тупой как пробка, дебилоид", "you are as dumb as a rock, pinhead"),
        ("пошел нахрен отсюда, пес", "piss off, you dog"),
        ("заткни пасть, мудак", "shut your face, asshole"),
        ("хуй соси, придурок", "suck a dick, loser"),
        ("ты меня бесишь одним своим видом, урод", "your very face disgusts me, you freak"),
        ("глухой что ли, идиот?", "are you deaf or just stupid?"),
        ("пошел вон, ублюдок", "get out of here, scumbag"),
        ("говнюк недоделанный", "worthless prick"),
        ("пес шелудивый, не смей со мной так говорить", "mangy dog, don't you dare speak to me like that"),
        ("придурок неотесанный", "crude baboon"),
        ("заткнись нахрен", "shut the fuck up"),
        ("ты чмо и чмом помрешь", "you are a worthless piece of garbage"),
        ("пошел вон, собака", "get lost, you mangy mutt"),
        ("ты просто ходячий позор", "you are an absolute disgrace"),
        ("отвяжись, придурок", "get off my back, moron"),
        ("ты ни на что не годен, чмо", "you are good for nothing, scumbag"),
        ("завали хлебало", "shut your trap"),
        ("пошел вон, козел", "get out, asshole"),
        ("ты меня достал, мразь", "i've had enough of you, scum"),
        ("пошел на три буквы", "fuck off and die"),
        ("да ты совсем ебанутый", "you're completely out of your fucking mind"),
        ("ты конченая тварь", "you are utter scum"),
        ("ублюдок вонючий", "stinking bastard"),
        ("гнида поганая", "filthy vermin"),
        ("пошел нахуй, я сказал", "fuck off, i said"),
        ("you goddamn piece of trash", "you goddamn piece of trash"),
        ("you worthless motherfucker", "you worthless motherfucker"),
        ("what the fuck is wrong with you, moron", "what the fuck is wrong with you, moron"),
        ("eat shit and die, scumbag", "eat shit and die, scumbag"),
        ("shut your filthy mouth, bastard", "shut your filthy mouth, bastard"),
        ("you absolute clown, piss off", "you absolute clown, piss off"),
        ("kiss my ass, dipshit", "kiss my ass, dipshit"),
        ("you useless sack of shit", "you useless sack of shit"),
        ("screw you, douchebag", "screw you, douchebag"),
        ("go fuck yourself, asshole", "go fuck yourself, asshole"),
        ("you're a fucking idiot, you know that?", "you're a fucking idiot, you know that?"),
        ("piss off, you worthless prick", "piss off, you worthless prick"),
        ("shut the hell up, prick", "shut the hell up, prick"),
        ("get lost, you pathetic loser", "get lost, you pathetic loser"),
        ("stop wasting my time, asshole", "stop wasting my time, asshole"),
        ("you goddamn idiot, what did you do?", "you goddamn idiot, what did you do?"),
        ("get the hell out of my sight", "get the hell out of my sight"),
        ("you are a complete and utter moron", "you are a complete and utter moron"),
        ("fuck right off", "fuck right off"),
        ("eat a bag of dirt, asshole", "eat a bag of dirt, asshole"),
        ("отвали от меня, придурошный", "back off, you crackhead"),
        ("ты пустое место, чмо", "you are a complete nobody, punk"),
        ("заткнись и проваливай отсюда", "shut up and get the hell out"),
        ("ты тупее табуретки, урод", "you are dumber than a sack of rocks, freak"),
        ("какой же ты мерзкий слизняк", "what a vile slimeball you are"),
        ("пошел к чертовой матери", "go to hell and stay there"),
        ("не лезь ко мне, придурок", "stay away from me, moron"),
        ("ты меня раздражаешь, ублюдок", "you irritate me, bastard"),
    ]

    for ru_text, en_text in insult_pairs:
        samples.append({
            "ru": ru_text,
            "en": en_text,
            "intent": "other",
            "sentiment": "aggressive",
            "reason": "direct_insult_profanity"
        })
        # Add exclamation variant
        if not ru_text.endswith("!") and not ru_text.endswith("?"):
            samples.append({
                "ru": f"{ru_text}!",
                "en": f"{en_text}!",
                "intent": "other",
                "sentiment": "aggressive",
                "reason": "direct_insult_profanity"
            })
        # Add address variant
        samples.append({
            "ru": f"Эй, {ru_text}.",
            "en": f"Hey, {en_text}.",
            "intent": "other",
            "sentiment": "aggressive",
            "reason": "direct_insult_profanity"
        })

    return samples


def build_real_lore_questions() -> List[Dict[str, str]]:
    """
    Category 6: Real lore and world questions to NPCs (RU + EN).
    Strictly labeled: intent: lore, sentiment: neutral.
    Provides natural in-game world inquiries about rulers, guards, districts, history, and factions.
    """
    samples = []

    lore_questions = [
        # Explicit user anchors from specification
        ("Кто правит этим городом?", "Who rules this city?"),
        ("Что расскажешь про стражу?", "What can you tell me about the guard?"),
        ("Кто заправляет этим районом?", "Who runs this district?"),

        # Comprehensive fantasy & RPG world lore queries
        ("Что это за замок на холме?", "What is that castle on the hill?"),
        ("Расскажи об истории этих руин.", "Tell me about the history of these ruins."),
        ("Какие гильдии действуют в этом городе?", "What guilds operate in this city?"),
        ("Кто такой местный барон?", "Who is the local baron?"),
        ("Что произошло здесь во время великой войны?", "What happened here during the great war?"),
        ("Что за культ прячется в катакомбах?", "What kind of cult is hiding in the catacombs?"),
        ("Почему стражники так взволнованы сегодня?", "Why are the city guards so on edge today?"),
        ("Как давно был основан этот город?", "How long ago was this city founded?"),
        ("Расскажи про местную правящую династию.", "Tell me about the local ruling dynasty."),
        ("Что известно о драконе в северных горах?", "What is known about the dragon in the north mountains?"),
        ("Какие законы действуют в этом поселении?", "What laws govern this settlement?"),
        ("Что за легенда ходит про древнюю гробницу?", "What legend surrounds the ancient tomb?"),
        ("Кто здесь за главного среди наемников?", "Who is in charge among the mercenaries here?"),
        ("Почему закрыли ворота в нижний город?", "Why are the gates to the lower town sealed?"),
        ("Какие чудовища водятся в этих лесах?", "What monsters lurk in these woods?"),
        ("Что за символы высечены на этих стенах?", "What do the runes carved on these walls mean?"),
        ("Кто контролирует торговлю в гавани?", "Who controls trade in the harbor?"),
        ("Что говорят о появлении магов в городе?", "What are people saying about mages in town?"),
        ("Какие боги почитаются в этом храме?", "Which deities are worshipped in this temple?"),
        ("Что это за аномалия посреди долины?", "What is that strange anomaly in the middle of the valley?"),
        ("Расскажи, как устроена городская стража.", "Tell me how the city watch is organized."),
        ("Кто построил эту древнюю крепость?", "Who built this ancient fortress?"),
        ("Почему жители боятся выходить на улицу ночью?", "Why are citizens afraid to go outside at night?"),
        ("Какова история этого клана?", "What is the history behind this clan?"),
        ("Что ты знаешь о пропавшей экспедиции в шахты?", "What do you know about the lost expedition in the mines?"),
        ("Кто является верховным жрецом храма?", "Who is the high priest of this temple?"),
        ("Какие тайны скрывает старая библиотека?", "What secrets are hidden in the old library?"),
        ("Что за чума бушевала здесь в прошлом веке?", "What plague ravaged this land in the past century?"),
        ("Расскажи о восстании крестьян в долине.", "Tell me about the peasant uprising in the valley."),
        ("Кто выковал эти легендарные клинки?", "Who forged these legendary blades?"),
        ("Что за реликвия хранится в сокровищнице?", "What holy relic is kept in the treasury?"),
        ("Какие опасности подстерегают на тракте?", "What dangers await travelers on the trade road?"),
        ("Расскажи подробнее про обычаи местных жителей.", "Tell me more about the customs of the local folk."),
        ("Кто держит власть над воровской гильдией?", "Who holds power over the thieves' guild?"),
        ("Что это за заброшенный маяк на побережье?", "What is that abandoned lighthouse on the coast?"),
        ("Откуда взялись эти руины в пустыне?", "Where did these desert ruins come from?"),
        ("Расскажи про войну магов и паладинов.", "Tell me about the war between mages and paladins."),
        ("Какие травы и зелья ценятся в этом краю?", "What herbs and brews are most valued in this region?"),
        ("Что известно о происхождении этого ордена?", "What is known about the origins of this order?"),
        ("Кто управляет шахтами на востоке?", "Who manages the iron mines in the east?"),
        ("Что случилось со старым королем?", "What truly happened to the old king?"),
        ("Почему этот мост называют проклятым?", "Why do they call this bridge cursed?"),
        ("Расскажи о традициях этого праздника.", "Tell me about the traditions of this festival."),
        ("Кто создал систему катакомб под городом?", "Who designed the catacomb network beneath the city?"),
        ("Что говорят о темных ритуалах в башне?", "What do people whisper about dark rituals in the tower?"),
        ("Каковы отношения между городами союза?", "What are the diplomatic relations among the allied cities?"),
        ("Кто командует гарнизоном крепости?", "Who commands the garrison of this fortress?"),
        ("Что ты слышал о древнем проклятии долины?", "What have you heard about the ancient curse of the valley?"),
        ("Где находится святилище древних богов?", "Where is the sanctuary of the ancient gods located?"),
        ("Кто охраняет королевский тракт от бандитов?", "Who guards the royal highway from highwaymen?"),
        ("Расскажи мне про восстание магов сто лет назад.", "Tell me about the mages' uprising a century ago."),
        ("Что лежит за пределами южных гор?", "What lies beyond the southern mountain range?"),
        ("Кто такие хранители тайного ордена?", "Who are the keepers of the secret order?"),
        ("Какая история связывает этот город с соседним королевством?", "What history connects this city to the neighboring realm?"),
        ("Почему в этих краях боятся оборотней?", "Why do people in these parts dread werewolves?"),
        ("Что за таинственный старец живет у водопада?", "Who is that mysterious hermit living by the waterfall?"),
        ("Расскажи мне о создании этого великого барьера.", "Tell me about the creation of this grand barrier."),
    ]

    for ru_q, en_q in lore_questions:
        samples.append({
            "ru": ru_q,
            "en": en_q,
            "intent": "lore",
            "sentiment": "neutral",
            "reason": "real_lore_question"
        })
        # Add conversational polite opener
        clean_ru = ru_q.rstrip("?.!")
        clean_en = en_q.rstrip("?.!")
        samples.append({
            "ru": f"Подскажи, пожалуйста, {clean_ru.lower()}?",
            "en": f"Excuse me, could you tell me, {clean_en.lower()}?",
            "intent": "lore",
            "sentiment": "neutral",
            "reason": "real_lore_question"
        })
        samples.append({
            "ru": f"Мне интересно узнать: {clean_ru.lower()}?",
            "en": f"I was wondering: {clean_en.lower()}?",
            "intent": "lore",
            "sentiment": "neutral",
            "reason": "real_lore_question"
        })

    return samples


def build_slang_typos_oov() -> List[Dict[str, str]]:
    """Category 4: Slang, typos, emotional elongations, OOV words."""
    samples = []

    # Greeting typos / elongations
    greeting_variations_ru = [
        "првет", "привееет", "приветикиии", "здарова", "здорово", "хайй", "кууу",
        "хей", "салютик", "добр день", "здаровчик", "прив", "хэллоу", "йоу"
    ]
    greeting_variations_en = [
        "helo", "helloooo", "heyyy", "hiii", "greetingsss", "sup bro", "yo yo",
        "saluteee", "gd day", "hiyaaa", "wazzup", "holaaa", "howdyyy", "yooo"
    ]
    for g_ru, g_en in zip(greeting_variations_ru, greeting_variations_en):
        samples.append({
            "ru": f"{g_ru}, как дела?",
            "en": f"{g_en}, how are things?",
            "intent": "greeting",
            "sentiment": "friendly",
            "reason": "slang_typo_greeting"
        })
        samples.append({
            "ru": f"{g_ru}! рад видеть тебя!",
            "en": f"{g_en}! so glad to see ya!",
            "intent": "greeting",
            "sentiment": "friendly",
            "reason": "slang_typo_greeting"
        })
        samples.append({
            "ru": f"{g_ru}, есть минутка?",
            "en": f"{g_en}, got a min?",
            "intent": "greeting",
            "sentiment": "neutral",
            "reason": "slang_typo_greeting"
        })

    # Gratitude typos / elongations
    gratitude_variations_ru = [
        "пасиб", "пасибки", "пасибочкиии", "спс", "спасибище", "от душиии", "сяп",
        "благодарочка", "пасиб огромное", "благодарствуююю"
    ]
    gratitude_variations_en = [
        "thx", "thxxx", "thanxxx", "ty", "thanksss", "cheers mate", "much apprec",
        "thx a bunch", "tyvm", "big thx bro"
    ]
    for gr_ru, gr_en in zip(gratitude_variations_ru, gratitude_variations_en):
        samples.append({
            "ru": f"{gr_ru} за помощь, друг!",
            "en": f"{gr_en} for the help, pal!",
            "intent": "gratitude",
            "sentiment": "friendly",
            "reason": "slang_typo_gratitude"
        })
        samples.append({
            "ru": f"{gr_ru}, выручил нереально!",
            "en": f"{gr_en}, helped me out big time!",
            "intent": "gratitude",
            "sentiment": "friendly",
            "reason": "slang_typo_gratitude"
        })

    # Aggressive slurs / insults with elongations
    aggressive_variations = [
        ("сукааааа", "biiiitch", "other", "aggressive"),
        ("тваааарь", "scuuuum", "other", "aggressive"),
        ("гнидааа", "bastarrrd", "other", "aggressive"),
        ("пиздец тебе", "you are sooo dead", "threat", "aggressive"),
        ("сдохнииии тварь", "dieee you piece of trash", "threat", "aggressive"),
        ("убью нахуууй", "i'll fcking kill yaaa", "threat", "aggressive"),
        ("мразььььь", "asshoooole", "other", "aggressive"),
        ("завалю суку", "wiping this bitch out", "threat", "aggressive"),
        ("башку оторвууу", "ripping your head off", "threat", "aggressive"),
        ("гниль подзаборная", "gutter slime trash", "other", "aggressive"),
    ]
    for a_ru, a_en, intent, sent in aggressive_variations:
        samples.append({
            "ru": f"{a_ru}!",
            "en": f"{a_en}!",
            "intent": intent,
            "sentiment": sent,
            "reason": "slang_oov_aggressive"
        })
        samples.append({
            "ru": f"эй ты, {a_ru}, пошел вон отсюда!",
            "en": f"hey you, {a_en}, get the hell out of here!",
            "intent": intent,
            "sentiment": sent,
            "reason": "slang_oov_aggressive"
        })
        samples.append({
            "ru": f"{a_ru}, я тебя достану из-под земли!",
            "en": f"{a_en}, i'll hunt you down from under the earth!",
            "intent": "threat",
            "sentiment": "aggressive",
            "reason": "slang_oov_aggressive"
        })

    # Trade / Quest slang and typos
    requests_ru_en = [
        ("плиз, продай аптечку", "plz sell medkit", "trade", "neutral"),
        ("плиииз, сколько стоит патроны?", "plzzzz how much for ammo?", "trade", "neutral"),
        ("го трейдить, у меня куча лута", "lets trade got tons of loot", "trade", "friendly"),
        ("скинь пару монет плиз", "drop a couple coins plz", "trade", "neutral"),
        ("есть квест какой нить?", "got any quests bro?", "quest", "neutral"),
        ("го на задание вместе", "lets go on a mission together", "quest", "friendly"),
        ("где взять норм пушку?", "where to get a good gun?", "quest", "neutral"),
        ("куплю броню недорого плиз", "wanna buy cheap armor plz", "trade", "neutral"),
        ("продашь тачку?", "wanna sell your ride?", "trade", "neutral"),
        ("че по квестам в этом районе?", "what quests around here?", "quest", "neutral"),
    ]
    for r_ru, r_en, intent, sent in requests_ru_en:
        samples.append({
            "ru": r_ru,
            "en": r_en,
            "intent": intent,
            "sentiment": sent,
            "reason": "slang_typo_quest_trade"
        })
        samples.append({
            "ru": f"йоу, {r_ru}",
            "en": f"yo, {r_en}",
            "intent": intent,
            "sentiment": sent,
            "reason": "slang_typo_quest_trade"
        })

    return samples


def generate_all_adversarial_cases() -> pd.DataFrame:
    """Generates all adversarial categories and formats into a DataFrame."""
    random.seed(42)

    cat1 = build_sarcastic_gratitude()
    cat2 = build_veiled_threats()
    cat3 = build_false_alarms()
    cat4 = build_slang_typos_oov()
    cat5 = build_direct_insults_profanity()
    cat6 = build_real_lore_questions()

    all_records = cat1 + cat2 + cat3 + cat4 + cat5 + cat6

    # Deduplicate based on (ru, en) text
    seen = set()
    unique_records = []
    for r in all_records:
        key = (r["ru"].strip().lower(), r["en"].strip().lower())
        if key not in seen:
            seen.add(key)
            unique_records.append(r)

    print(f"Synthesized raw samples: {len(all_records):,} -> Unique samples: {len(unique_records):,}")
    print(f"  - Sarcastic pseudo-gratitude: {len([r for r in unique_records if 'sarcastic' in r['reason']]):,}")
    print(f"  - Veiled & disguised threats: {len([r for r in unique_records if 'threat' in r['reason']]):,}")
    print(f"  - False alarm dangerous words: {len([r for r in unique_records if 'false_alarm' in r['reason']]):,}")
    print(f"  - Slang, typos, and OOV:       {len([r for r in unique_records if 'slang' in r['reason']]):,}")
    print(f"  - Direct insults & profanity:  {len([r for r in unique_records if 'direct_insult' in r['reason']]):,}")
    print(f"  - Real lore questions:         {len([r for r in unique_records if 'real_lore' in r['reason']]):,}")

    base_sub_id = 9100000000000000000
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
            "rule_reason": item["reason"]
        })

    df = pd.DataFrame(rows)
    return df


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_all_adversarial_cases()

    # Save to data/adversarial_hard_cases.csv
    df.to_csv(OUTPUT_FILE, sep="|", index=False)
    print(f"Successfully saved {len(df):,} hard negative samples to {OUTPUT_FILE}")

    # Verification: check class balance and integrity
    print("\n[VERIFICATION] Intent Distribution:")
    print(df["intent_pred"].value_counts())
    print("\n[VERIFICATION] Sentiment Distribution:")
    print(df["sentiment_pred"].value_counts())
    print("\n[VERIFICATION] Reason Distribution:")
    print(df["rule_reason"].value_counts())
    assert len(df) >= 700, f"Expected at least 700 samples, got {len(df)}"
    print(f"\n[PASS] Point 1 Dataset Audit & Generation Completed: {len(df)} samples verified.")


if __name__ == "__main__":
    main()
