"""Скрипт майнинга высокоточных примеров редких классов из неразмеченного корпуса (305k).
Фильтрует кандидатов по уверенности модели (p_intent, needs_review == False),
исключает реплики NPC, обращённые к игроку (Henry, V, Thane, Dovahkiin, lad, youngster и др.),
отсекает рекламные зазывания торговцев, чистит разметку, исключает коллизии с trainval и test,
устраняет дубликаты и близкие реплики для семантического разнообразия,
проводит стратифицированное разбиение на 5 фолдов и сохраняет результат в mined_minority.csv.
"""
import argparse
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import INTENTS, SENTS, SEP, clean_text, read

BASE_DIR = Path(__file__).parent
NB_DIR = BASE_DIR.parent / "notebooks"
ROOT_DIR = BASE_DIR.parent.parent

# Регулярные выражения для фильтрации обращений к персонажу игрока (NPC speech -> drop)
# 1. В Cyberpunk 2077 игрока зовут V (Ви)
PAT_NPC_V_EN = re.compile(
    r"(?:\b|^)(?:hey|hello|hi|see\s+ya|bye|farewell|good\s+luck|listen|thanks|thank\s+you|look|c['’]mon|calm\s+down|morning|later)?\s*,?\s*\bV\b|[,\s]+\bV\b[,\.!\?]",
    re.IGNORECASE,
)
PAT_NPC_V_RU = re.compile(
    r"(?:\b|^)(?:эй|привет|здравствуй|до\s+встречи|пока|удачи|слушай|спасибо|благодарю|глянь|доброе\s+утро|добрый\s+день|добрый\s+вечер|доброго\s+дня|приветствую)?\s*,?\s*\bВи\b|[,\s]+\bВи\b[,\.!\?]",
    re.IGNORECASE,
)

# 2. В KCD игрока зовут Henry / Heinrich / Jindrich / Hal / Индро / Индржих
PAT_NPC_HENRY_EN = re.compile(
    r"(?:\b|^)(?:hey|hello|hi|good\s+day|farewell|listen|thanks|thank\s+you|look|morning|welcome|greetings)?\s*,?\s*\b(?:Henry|Heinrich|Hal|Jindrich)\b|[,\s]+\b(?:Henry|Heinrich|Hal|Jindrich)\b[,\.!\?]",
    re.IGNORECASE,
)
PAT_NPC_HENRY_RU = re.compile(
    r"(?:\b|^)(?:эй|привет|здравствуй|до\s+встречи|пока|слушай|спасибо|благодарю|глянь|доброе\s+утро|добрый\s+день|добрый\s+вечер|доброго\s+дня|приветствую)?\s*,?\s*\b(?:Генри|Индро|Индржих)\b|[,\s]+\b(?:Генри|Индро|Индржих)\b[,\.!\?]",
    re.IGNORECASE,
)

# Исключения: когда персонаж представляется сам ("I am Henry", "Меня зовут Ви")
PAT_INTRO_EN = re.compile(
    r"\b(?:i\s*am|i['’]m|my\s+name\s+is|they\s+call\s+me)\s+(?:Henry|Heinrich|Hal|V)\b",
    re.IGNORECASE,
)
PAT_INTRO_RU = re.compile(
    r"\b(?:я|меня\s+зовут|зови\s+меня|называют)\s+(?:Генри|Индро|Ви)\b",
    re.IGNORECASE,
)

# 3. Титулы персонажа игрока в Skyrim
PAT_TITLES_EN = re.compile(
    r"\b(?:my\s+Thane|Thane|Dragonborn|Dovahkiin|Listener|Arch-Mage|Harbinger)\b",
    re.IGNORECASE,
)
PAT_TITLES_RU = re.compile(
    r"\b(?:мой\s+тан|тан[ауеом]?|Довакин[ауеом]?|Драконорожденн\w+|Слышащ\w+|Архимаг\w*|Предвестник\w*)\b",
    re.IGNORECASE,
)

# 4. Патронизирующие обращения NPC к молодому протагонисту (KCD / RPG)
PAT_ELDER_EN = re.compile(
    r"\b(?:youngster|young\s+man|my\s+boy|hey\s+lad|greetings,\s+lad|good\s+to\s+see\s+you,\s+lad|it['’]s\s+good\s+to\s+see\s+you,\s+lad|lil['’]\s+princess)\b",
    re.IGNORECASE,
)
PAT_ELDER_RU = re.compile(
    r"\b(?:юноша|сынок|мальчик\s+мой|парень|принцесса)\b",
    re.IGNORECASE,
)

# 5. Реплики торговцев/NPC в механике торговли (рекламный питч продавца вместо выбора игрока)
PAT_MERCHANT_EN = re.compile(
    r"\b(?:my\s+wares|my\s+goods|my\s+shop|my\s+store|welcome\s+to\s+my\s+shop|take\s+a\s+look\s+at\s+my\s+wares|have\s+a\s+look\s+at\s+my\s+wares|fair\s+prices\s+for\s+all|you\s+ain['’]?t\s+got\s+it|if\s+you\s+want\s+a\s+lower\s+price|I\s+don['’]?t\s+haggle)\b",
    re.IGNORECASE,
)
PAT_MERCHANT_RU = re.compile(
    r"\b(?:мой\s+товар|мои\s+товары|моя\s+лавка|моем\s+магазине|взгляни\s+на\s+мои\s+товары|посмотри\s+на\s+мои\s+товары|я\s+не\s+торгуюсь)\b",
    re.IGNORECASE,
)

STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "and", "or", "is",
    "are", "was", "were", "i", "you", "he", "she", "it", "we", "they", "my",
    "your", "his", "her", "its", "our", "their", "that", "this", "do", "did",
    "does", "have", "has", "had", "what", "so", "then", "now", "there", "here",
    "well", "just", "be", "me", "him", "them", "us"
}


def normalize_str(s: pd.Series) -> pd.Series:
    """Унифицирует типографику и кавычки для надежного поиска дубликатов."""
    return (
        s.astype(str)
        .str.lower()
        .str.replace("’", "'", regex=False)
        .str.replace("‘", "'", regex=False)
        .str.replace("“", '"', regex=False)
        .str.replace("”", '"', regex=False)
        .str.replace("…", "...", regex=False)
        .str.strip()
    )


def filter_npc_player_vocatives(df: pd.DataFrame, intent_class: str) -> pd.DataFrame:
    """Удаляет строки, где к игроку обращаются по имени/титулу или продавец зазывает в лавку."""
    en = df["english"].fillna("")
    ru = df["russian"].fillna("")

    is_intro = en.str.contains(PAT_INTRO_EN, regex=True) | ru.str.contains(PAT_INTRO_RU, regex=True)
    m_v = (en.str.contains(PAT_NPC_V_EN, regex=True) | ru.str.contains(PAT_NPC_V_RU, regex=True)) & ~is_intro
    m_h = (en.str.contains(PAT_NPC_HENRY_EN, regex=True) | ru.str.contains(PAT_NPC_HENRY_RU, regex=True)) & ~is_intro
    m_t = en.str.contains(PAT_TITLES_EN, regex=True) | ru.str.contains(PAT_TITLES_RU, regex=True)
    m_e = en.str.contains(PAT_ELDER_EN, regex=True) | ru.str.contains(PAT_ELDER_RU, regex=True)

    bad = m_v | m_h | m_t | m_e
    if intent_class == "trade":
        m_m = en.str.contains(PAT_MERCHANT_EN, regex=True) | ru.str.contains(PAT_MERCHANT_RU, regex=True)
        bad = bad | m_m

    return df[~bad].copy()


def filter_valid_text(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет слишком короткие или чисто служебные фразы."""
    en_words = df["english"].str.split().str.len()
    ru_words = df["russian"].str.split().str.len()
    valid_len = (en_words >= 2) & (ru_words >= 2)
    return df[valid_len].copy()


def mine_rare_classes(
    unl_path: Path = BASE_DIR / "unl_pred.csv",
    classes: list[str] = None,
    n_per_class: int = 200,
    min_p_intent: float = 0.85,
    seed: int = 42,
) -> pd.DataFrame:
    if classes is None:
        classes = ["trade", "threat", "quest", "farewell", "greeting", "lore"]

    print(f"Загрузка предсказаний корпуса из {unl_path}...")
    unl = read(unl_path)
    clean_text(unl)

    # Загружаем существующие trainval и test для предотвращения текстовых коллизий
    tv_path = NB_DIR / "trainval.csv"
    test_path = BASE_DIR / "test_clean.csv"
    if not test_path.exists():
        test_path = NB_DIR / "test_holdout.csv"

    tv_df = clean_text(read(tv_path))
    test_df = clean_text(read(test_path))

    existing_en = set(normalize_str(tv_df["english"])).union(set(normalize_str(test_df["english"])))
    existing_ru = set(normalize_str(tv_df["russian"])).union(set(normalize_str(test_df["russian"])))
    print(f"Загружено эталонных текстов для проверки коллизий: {len(existing_en)} EN, {len(existing_ru)} RU")

    # Исходная фильтрация неразмеченных строк
    pool = unl[
        (~unl["needs_review"])
        & (unl["rule_reason"].fillna("") == "")
        & (unl["p_intent"].astype(float) >= min_p_intent)
        & (unl["intent_pred"].isin(classes))
    ].copy()
    pool["p_intent"] = pool["p_intent"].astype(float)
    pool["p_sent"] = pool["p_sent"].astype(float)

    print(f"Пул кандидатов (needs_review=False, p_intent>={min_p_intent}): {len(pool)} строк")
    pool = filter_valid_text(pool)

    # Исключение пересечений с trainval и holdout test по нормализованному тексту
    pool["norm_en"] = normalize_str(pool["english"])
    pool["norm_ru"] = normalize_str(pool["russian"])
    collision_mask = pool["norm_en"].isin(existing_en) | pool["norm_ru"].isin(existing_ru)
    if collision_mask.any():
        print(f"Исключено {collision_mask.sum()} строк, совпадающих по тексту с trainval или test holdout")
        pool = pool[~collision_mask].copy()

    selected_list = []
    for c in classes:
        sub = pool[pool["intent_pred"] == c].copy()
        sub = filter_npc_player_vocatives(sub, intent_class=c)
        # Сортировка СТРОГО по уверенности intent, чтобы отобрать чистейшие примеры механики
        sub = sub.sort_values(by="p_intent", ascending=False)
        sub = sub.drop_duplicates(subset=["norm_en"])

        # Фильтрация близких дубликатов (Jaccard по значимым словам) для максимизации семантического разнообразия
        kept = []
        kept_words = []
        for _, r in sub.iterrows():
            words = set(re.findall(r"[a-z]+", r["norm_en"])) - STOPWORDS
            if not words:
                words = set(re.findall(r"[a-z]+", r["norm_en"]))
            is_dup = False
            for kw in kept_words:
                inter = len(words & kw)
                union = len(words | kw)
                min_l = min(len(words), len(kw))
                if union > 0 and (inter / union >= 0.7 or (min_l >= 2 and inter / min_l >= 0.8)):
                    is_dup = True
                    break
            if not is_dup:
                kept.append(r)
                kept_words.append(words)
            if len(kept) == n_per_class:
                break

        chosen = pd.DataFrame(kept)
        avail = len(chosen)
        if avail < n_per_class:
            print(f"ВНИМАНИЕ: для класса '{c}' отобрано {avail} кандидатов (запрошено {n_per_class})")
        print(
            f"Класс '{c}': отобрано {len(chosen)} | "
            f"p_intent: {chosen.p_intent.min():.3f}..{chosen.p_intent.max():.3f} | "
            f"p_sent: {chosen.p_sent.min():.3f}..{chosen.p_sent.max():.3f}"
        )
        selected_list.append(chosen)

    mined = pd.concat(selected_list, ignore_index=True)

    # Проверка уникальности нормализованного english
    assert mined["norm_en"].is_unique, "Обнаружены дубликаты в отобранных фразах после нормализации"

    # Назначаем метки: intent майнится с высокой точностью;
    # sentiment оставляем пустым (""), чтобы sent_id = -100 защитил вспомогательную голову
    # sentiment от псевдоразметочного смещения (confirmation bias).
    mined["intent"] = mined["intent_pred"]
    mined["orig_intent"] = mined["intent"]
    mined["sentiment"] = ""
    mined["orig_sentiment"] = mined["sentiment_pred"]

    # Стратифицированное разбиение на 5 фолдов
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    mined["fold"] = -1
    for f, (_, va) in enumerate(skf.split(mined, mined["intent"])):
        mined.iloc[va, mined.columns.get_loc("fold")] = f

    print("\nРаспределение фолдов в отобранных данных:")
    print(pd.crosstab(mined["fold"], mined["intent"]))

    out_cols = [
        "sub_id",
        "english",
        "russian",
        "sentiment",
        "intent",
        "fold",
        "orig_intent",
        "orig_sentiment",
        "p_intent",
        "p_sent",
    ]
    return mined[out_cols]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unl_pred", default=str(BASE_DIR / "unl_pred.csv"))
    ap.add_argument("--out", default=str(BASE_DIR / "mined_minority.csv"))
    ap.add_argument("--classes", default="trade,threat,quest,farewell,greeting,lore")
    ap.add_argument("--n_per_class", type=int, default=200)
    ap.add_argument("--min_p_intent", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    classes_list = [c.strip() for c in args.classes.split(",") if c.strip()]
    df_mined = mine_rare_classes(
        unl_path=Path(args.unl_pred),
        classes=classes_list,
        n_per_class=args.n_per_class,
        min_p_intent=args.min_p_intent,
        seed=args.seed,
    )
    df_mined.to_csv(args.out, sep=SEP, index=False)
    print(f"\nУспешно сохранено {len(df_mined)} строк в {args.out}")
