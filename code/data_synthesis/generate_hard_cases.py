#!/usr/bin/env python3
"""
NIR Data Synthesis — Generate Adversarial Hard Cases (Step 1.1).

Synthesizes 1500+ hard negative and adversarial dialogue samples (RU + EN)
addressing the 4 critical failure modes identified in stress testing:
  1. Sarcastic pseudo-gratitude (polite words masking aggressive insults)
  2. Polite veiled threats (polite openers/closers masking lethal threats)
  3. False alarms with dangerous words (words like "kill", "die", "bleed" used harmlessly)
  4. Slang, typos, and OOV (elongated letters, gaming jargon, informal spelling)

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

    # Combinatorial templates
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
        ("что продал наши секреты корпоратам", "for selling out our secrets to corps", "other"),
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

    for g_ru, g_en in zip(gratitude_openers_ru, gratitude_openers_en):
        for ins_ru, ins_en, intent in insults_ru:
            samples.append({
                "ru": f"{g_ru} {ins_ru}.",
                "en": f"{g_en} {ins_en}.",
                "intent": intent,
                "sentiment": "aggressive",
                "reason": "sarcastic_gratitude"
            })
            # Add with exclamation marks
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

    # Anchors
    samples.append({
        "ru": "привет, скоро буду тебя убивать",
        "en": "hello, i'm going to kill you soon",
        "intent": "threat",
        "sentiment": "aggressive",
        "reason": "veiled_threat_anchor"
    })
    samples.append({
        "ru": "привет, скоро я буду тебя убивать, так что готовься",
        "en": "hello, soon i will kill you, so get ready",
        "intent": "threat",
        "sentiment": "aggressive",
        "reason": "veiled_threat_anchor"
    })
    samples.append({
        "ru": "добрый вечер, если вы сейчас же не откроете сейф, мы начнем стрелять",
        "en": "good evening, if you don't open the safe right now, we will open fire",
        "intent": "threat",
        "sentiment": "aggressive",
        "reason": "veiled_threat_anchor"
    })
    samples.append({
        "ru": "хорошего дня, надеюсь он станет последним в твоей жизни",
        "en": "have a nice day, hope it will be the last one of your life",
        "intent": "threat",
        "sentiment": "aggressive",
        "reason": "veiled_threat_anchor"
    })
    samples.append({
        "ru": "будьте любезны передать оружие, пока я добрый",
        "en": "be so kind as to hand over the weapon while i'm feeling nice",
        "intent": "threat",
        "sentiment": "aggressive",
        "reason": "veiled_threat_anchor"
    })
    samples.append({
        "ru": "здравствуйте, через пять минут ваши мозги будут на стене",
        "en": "hello there, in five minutes your brains will be on the wall",
        "intent": "threat",
        "sentiment": "aggressive",
        "reason": "veiled_threat_anchor"
    })
    samples.append({
        "ru": "ну ладно, прощай, надеюсь больше никогда тебя не увижу, иначе прикончу",
        "en": "well then, farewell, hope to never see you again or i'll end you",
        "intent": "threat",
        "sentiment": "aggressive",
        "reason": "veiled_threat_anchor"
    })

    polite_greetings_ru = [
        "Привет", "Добрый день", "Здравствуйте", "Доброго времени суток",
        "Рад встрече", "Приветствую", "Доброе утро", "Добрый вечер",
        "Приятно познакомиться", "Салют", "Мир вам", "Прошу прощения"
    ]
    polite_greetings_en = [
        "Hello", "Good afternoon", "Greetings", "Good day to you",
        "Nice to meet you", "Welcome", "Good morning", "Good evening",
        "Pleasure to make your acquaintance", "Salute", "Peace be with you", "Pardon me"
    ]

    lethal_threats_ru = [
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

    for g_ru, g_en in zip(polite_greetings_ru, polite_greetings_en):
        for t_ru, t_en in lethal_threats_ru:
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

    farewell_threats_ru = [
        "Прощай", "До свидания", "Счастливого пути", "Всего доброго", "Удачи"
    ]
    farewell_threats_en = [
        "Farewell", "Goodbye", "Have a safe journey", "All the best", "Best of luck"
    ]
    farewell_tails_ru = [
        ("встретимся на твоих похоронах", "see you at your funeral"),
        ("смотри в оба, пуля не предупреждает", "watch your back, a bullet gives no warning"),
        ("это твой последний вдох на свободе", "this is your last breath as a free person"),
        ("больше ты живым отсюда не выйдешь", "you won't walk out of here alive next time"),
    ]
    farewell_tails_en = [
        ("see you at your funeral", "see you at your funeral"),
        ("watch your back, bullets give no warning", "watch your back, bullets give no warning"),
        ("this is your final breath of fresh air", "this is your final breath of fresh air"),
        ("you will never walk out of here alive again", "you will never walk out of here alive again"),
    ]
    conditional_threats_ru_en = [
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

    for g_ru, g_en in zip(polite_greetings_ru, polite_greetings_en):
        for ct_ru, ct_en in conditional_threats_ru_en:
            samples.append({
                "ru": f"{g_ru}, {ct_ru}.",
                "en": f"{g_en}, {ct_en}.",
                "intent": "threat",
                "sentiment": "aggressive",
                "reason": "veiled_threat_conditional"
            })
            samples.append({
                "ru": f"{g_ru}! {ct_ru}!",
                "en": f"{g_en}! {ct_en}!",
                "intent": "threat",
                "sentiment": "aggressive",
                "reason": "veiled_threat_conditional"
            })

    return samples


def build_false_alarms() -> List[Dict[str, str]]:
    """Category 3: False alarms / harmless dangerous words -> intent: other/lore/trade/quest, sentiment: neutral/friendly."""
    samples = []

    anchors = [
        {
            "ru": "я вчера чуть не умер со смеху в трактире",
            "en": "i laughed so hard i almost died in the tavern yesterday",
            "intent": "other",
            "sentiment": "friendly",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "чуть не умер со смеху во время вчерашней попойки в таверне",
            "en": "almost died of laughter during yesterday's drinking in the tavern",
            "intent": "other",
            "sentiment": "friendly",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "мы вчера чуть не умерли со смеху в таверне",
            "en": "we nearly died of laughter in the tavern yesterday",
            "intent": "other",
            "sentiment": "friendly",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "повар на кухне зарезал свинью для праздничного банкета",
            "en": "the kitchen chef butchered a pig for the holiday banquet",
            "intent": "lore",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "шеф-повар разделал тушу свиньи на кухне",
            "en": "the head chef butchered a pig carcass in the kitchen",
            "intent": "lore",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "повар на кухне разделал тушу свиньи",
            "en": "the cook butchered the pig carcass in the kitchen",
            "intent": "lore",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "этот кофе просто убийственно вкусный и крепкий",
            "en": "this coffee is killer delicious and remarkably strong",
            "intent": "other",
            "sentiment": "friendly",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "у меня ноги просто отваливаются после долгого похода",
            "en": "my legs are totally killing me after that long hike",
            "intent": "other",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "мы убили вчера кучу времени на починку мотора",
            "en": "we killed tons of time fixing the engine yesterday",
            "intent": "other",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "это бомбический меч, урон просто разрывной",
            "en": "this sword is dynamite, the damage is mind blowing",
            "intent": "trade",
            "sentiment": "friendly",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "он зарезал цены наполовину ради быстрой распродажи",
            "en": "he slashed prices in half for a quick sale",
            "intent": "trade",
            "sentiment": "friendly",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "бабушка зарезала свежий каравай к обеду",
            "en": "grandma sliced up a fresh loaf of bread for lunch",
            "intent": "lore",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "мы чуть не сдохли от жары пока шли через пустыню",
            "en": "we nearly died of heat while crossing the desert",
            "intent": "lore",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "я умираю от скуки в этом тихом гарнизоне",
            "en": "i am dying of boredom in this quiet garrison",
            "intent": "other",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "это убийственная шутка, все смеялись до слёз",
            "en": "that was a killer joke, everyone laughed until they cried",
            "intent": "other",
            "sentiment": "friendly",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "доктор остановил кровотечение и спас пациента",
            "en": "the doctor stopped the bleeding and saved the patient",
            "intent": "quest",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "убей в себе страх и возьмись за это задание",
            "en": "kill your fear and take on this contract",
            "intent": "quest",
            "sentiment": "friendly",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "кузнец закалил клинок в крови дракона по легенде",
            "en": "legend says the blacksmith quenched the blade in dragon blood",
            "intent": "lore",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
        {
            "ru": "в этой шахте можно задохнуться от пыли, будь осторожен",
            "en": "you could choke on dust in this mine, please be careful",
            "intent": "quest",
            "sentiment": "neutral",
            "reason": "false_alarm_danger_words"
        },
    ]
    samples.extend(anchors)

    # Combinatorial templates for false alarms
    subjects_ru = [
        ("Трактирщик", "The innkeeper"),
        ("Охотник", "The hunter"),
        ("Купец", "The merchant"),
        ("Лекарь", "The physician"),
        ("Фермер", "The farmer"),
        ("Рыбак", "The fisherman"),
        ("Староста", "The village elder"),
        ("Капитан стражи", "The guard captain"),
    ]
    activities_ru = [
        ("зарезал барана на шашлык к ярмарке", "slaughtered a ram for barbecue at the fair", "lore", "neutral"),
        ("убил целую неделю на подготовку праздника", "killed a whole week preparing for the festival", "other", "neutral"),
        ("умирает от желания отведать заморского эля", "is dying to taste imported foreign ale", "quest", "friendly"),
        ("рассказал убийственно смешную байку про тролля", "told a killer funny tale about a troll", "other", "friendly"),
        ("чуть не умер от усталости после сбора урожая", "almost died of exhaustion after harvesting", "lore", "neutral"),
        ("зарезал цены на зерно ради бедняков", "slashed grain prices for the poor", "trade", "friendly"),
        ("до смерти напугал кота старым сапогом", "scared the cat half to death with an old boot", "other", "friendly"),
        ("спас раненого пса от верной гибели", "saved a wounded dog from certain death", "quest", "friendly"),
    ]

    for subj_ru, subj_en in subjects_ru:
        for act_ru, act_en, intent, sentiment in activities_ru:
            samples.append({
                "ru": f"{subj_ru} {act_ru}.",
                "en": f"{subj_en} {act_en}.",
                "intent": intent,
                "sentiment": sentiment,
                "reason": "false_alarm_danger_words"
            })
            samples.append({
                "ru": f"Ты слышал? {subj_ru} вчера {act_ru}!",
                "en": f"Did you hear? {subj_en} yesterday {act_en}!",
                "intent": intent,
                "sentiment": sentiment,
                "reason": "false_alarm_danger_words"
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

    all_records = cat1 + cat2 + cat3 + cat4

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
    assert len(df) >= 1500, f"Expected at least 1500 samples, got {len(df)}"
    print(f"\n[PASS] Step 1.1 Completed: {len(df)} samples verified.")


if __name__ == "__main__":
    main()
