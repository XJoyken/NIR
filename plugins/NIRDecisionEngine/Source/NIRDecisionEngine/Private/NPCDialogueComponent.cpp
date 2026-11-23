// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCDialogueComponent.h"
#include "NPCDecisionComponent.h"
#include "NIRDecisionEngineModule.h"

namespace
{
	static FNPCDialogueLine MakeLine(const TCHAR* InText, const TCHAR* Mood = TEXT("Neutral"), float Weight = 1.0f)
	{
		FNPCDialogueLine L;
		L.Text = FText::FromString(FString(InText));
		L.MoodTag = FName(Mood);
		L.Weight = Weight;
		L.DisplaySeconds = 0.0f;
		return L;
	}
}

UNPCDialogueComponent::UNPCDialogueComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	CharacterClass = ENPCCharacterClass::Civilian;
	DialogueData = nullptr;
	DecisionComponent = nullptr;
	bAutoSpeak = true;
	bUseBuiltInClassLines = true;
	Language = TEXT("ru");
	DisplayName = FText::FromString(TEXT("Горожанин"));
	NameplateColor = GetDefaultClassColor(ENPCCharacterClass::Civilian);
	MinSecondsBetweenLines = 1.0f;
	NoRepeatHistory = 3;
	bIsSpeaking = false;
}

void UNPCDialogueComponent::BeginPlay()
{
	Super::BeginPlay();

	if (DecisionComponent == nullptr && GetOwner() != nullptr)
	{
		DecisionComponent = GetOwner()->FindComponentByClass<UNPCDecisionComponent>();
	}

	if (DecisionComponent != nullptr)
	{
		SyncFromDecisionComponent(DecisionComponent);

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
		if (bAutoSpeak)
		{
			DecisionComponent->OnPlanGenerated.AddDynamic(this, &UNPCDialogueComponent::HandlePlanGenerated);
			DecisionComponent->OnActionExecuted.AddDynamic(this, &UNPCDialogueComponent::HandleActionExecuted);
			DecisionComponent->OnSpeechDropped.AddDynamic(this, &UNPCDialogueComponent::HandleSpeechDropped);
			DecisionComponent->OnPanicIgnoredSpeech.AddDynamic(this, &UNPCDialogueComponent::HandlePanicIgnoredSpeech);
			DecisionComponent->OnAskPlayerCloser.AddDynamic(this, &UNPCDialogueComponent::HandleAskPlayerCloser);
		}
#endif
	}
}

void UNPCDialogueComponent::SyncFromDecisionComponent(UNPCDecisionComponent* InDecision)
{
	if (!InDecision)
	{
		return;
	}
	DecisionComponent = InDecision;
	if (InDecision->ArchetypeData != nullptr)
	{
		ApplyArchetype(InDecision->ArchetypeData);
	}
	else
	{
		CharacterClass = InDecision->CharacterClass;
		Language = InDecision->PreferredLanguage.IsEmpty() ? TEXT("ru") : InDecision->PreferredLanguage;
		if (!InDecision->NPCName.IsEmpty())
		{
			DisplayName = FText::FromString(InDecision->NPCName);
		}
		else
		{
			DisplayName = FText::FromString(NIRTypeHelpers::CharacterClassToDisplayName(CharacterClass, Language));
		}
		NameplateColor = GetDefaultClassColor(CharacterClass);
	}
}

void UNPCDialogueComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);
	AdvanceClock(DeltaTime);
}

void UNPCDialogueComponent::AdvanceClock(float DeltaTime)
{
	if (DeltaTime <= 0.0f)
	{
		return;
	}

	ElapsedClockSec += DeltaTime;

	if (bIsSpeaking)
	{
		RemainingDisplaySec -= DeltaTime;
		if (RemainingDisplaySec <= 0.0f)
		{
			StopSpeaking();
		}
	}
}

void UNPCDialogueComponent::ApplyArchetype(UNPCArchetypeData* InArchetype)
{
	if (!InArchetype)
	{
		return;
	}

	CharacterClass = InArchetype->CharacterClass;
	if (!InArchetype->DefaultDisplayName.IsEmpty())
	{
		DisplayName = InArchetype->DefaultDisplayName;
	}
	else
	{
		DisplayName = FText::FromString(NIRTypeHelpers::CharacterClassToDisplayName(CharacterClass, Language));
	}
	NameplateColor = InArchetype->NameplateColor;
	if (InArchetype->DialogueData != nullptr)
	{
		DialogueData = InArchetype->DialogueData;
	}
}

FLinearColor UNPCDialogueComponent::GetDefaultClassColor(ENPCCharacterClass InClass)
{
	switch (InClass)
	{
	case ENPCCharacterClass::Guard:    return FLinearColor(0.35f, 0.72f, 1.00f, 1.0f); // Steel blue
	case ENPCCharacterClass::Merchant: return FLinearColor(1.00f, 0.82f, 0.25f, 1.0f); // Gold
	case ENPCCharacterClass::Bandit:   return FLinearColor(0.95f, 0.32f, 0.28f, 1.0f); // Crimson
	case ENPCCharacterClass::Boss:     return FLinearColor(0.85f, 0.35f, 0.95f, 1.0f); // Royal purple
	case ENPCCharacterClass::Civilian:
	default:                           return FLinearColor(0.92f, 0.92f, 0.88f, 1.0f); // Warm ivory
	}
}

float UNPCDialogueComponent::ComputeAutoDisplayDuration(const FString& TextStr)
{
	return FMath::Clamp(static_cast<float>(TextStr.Len()) * 0.06f, 2.2f, 7.0f);
}

int32 UNPCDialogueComponent::GetDefaultEventPriority(ENPCSpeechEvent Event)
{
	switch (Event)
	{
	case ENPCSpeechEvent::Flee_Start:
	case ENPCSpeechEvent::Flee_Refuse_Stop:
	case ENPCSpeechEvent::Threat_Reaction_Fear:
	case ENPCSpeechEvent::Threat_Reaction_Aggro:
	case ENPCSpeechEvent::Call_Backup:
		return 10;

	case ENPCSpeechEvent::Warn:
	case ENPCSpeechEvent::Weapon_Ready:
	case ENPCSpeechEvent::Player_Weapon_Drawn:
	case ENPCSpeechEvent::SafeZone_Reminder:
	case ENPCSpeechEvent::Insult_Reply:
		return 8;

	case ENPCSpeechEvent::Come_Closer:
		return 6;

	case ENPCSpeechEvent::Idle_Bark:
		return 1;

	default:
		return 5;
	}
}

bool UNPCDialogueComponent::MapPlanToSpeechEvent(const FNPCPlan& Plan, bool bHasGreetedBefore, ENPCSpeechEvent& OutEvent)
{
	if (Plan.bIsDrop)
	{
		OutEvent = ENPCSpeechEvent::Incomprehension;
		return true;
	}

	if (Plan.DetectedIntent == ENPCIntent::Threat)
	{
		// Threat lines are driven by the actual reaction action (FLEE vs READY_WEAPON vs WARN)
		for (const FNPCDecisionStep& Step : Plan.Steps)
		{
			if (Step.Action == ENPCActionType::FLEE)
			{
				OutEvent = ENPCSpeechEvent::Flee_Start;
				return true;
			}
			if (Step.Action == ENPCActionType::SURRENDER_COWER)
			{
				OutEvent = ENPCSpeechEvent::Threat_Reaction_Fear;
				return true;
			}
			if (Step.Action == ENPCActionType::READY_WEAPON || Step.Action == ENPCActionType::ATTACK_PRIMARY)
			{
				OutEvent = ENPCSpeechEvent::Threat_Reaction_Aggro;
				return true;
			}
		}
		OutEvent = ENPCSpeechEvent::Warn;
		return true;
	}

	if (Plan.DetectedIntent == ENPCIntent::Other && Plan.DetectedSentiment == ENPCSentiment::Aggressive)
	{
		OutEvent = ENPCSpeechEvent::Insult_Reply;
		return true;
	}

	switch (Plan.DetectedIntent)
	{
	case ENPCIntent::Greeting:
		OutEvent = bHasGreetedBefore ? ENPCSpeechEvent::Greeting_Repeat : ENPCSpeechEvent::Greeting_First;
		return true;
	case ENPCIntent::Farewell:
		OutEvent = ENPCSpeechEvent::Farewell;
		return true;
	case ENPCIntent::Gratitude:
		OutEvent = ENPCSpeechEvent::Gratitude_Reply;
		return true;
	case ENPCIntent::Trade:
		OutEvent = ENPCSpeechEvent::Trade_Open;
		return true;
	case ENPCIntent::Quest:
		OutEvent = ENPCSpeechEvent::Quest_Offer;
		return true;
	case ENPCIntent::Lore:
		OutEvent = ENPCSpeechEvent::Lore_Answer;
		return true;
	default:
		return false;
	}
}

bool UNPCDialogueComponent::MapActionToSpeechEvent(ENPCActionType Action, bool bIsThreatContext, ENPCSpeechEvent& OutEvent)
{
	switch (Action)
	{
	case ENPCActionType::FLEE:
		OutEvent = ENPCSpeechEvent::Flee_Start;
		return true;
	case ENPCActionType::SURRENDER_COWER:
		OutEvent = ENPCSpeechEvent::Threat_Reaction_Fear;
		return true;
	case ENPCActionType::CALL_BACKUP:
		OutEvent = ENPCSpeechEvent::Call_Backup;
		return true;
	case ENPCActionType::READY_WEAPON:
		OutEvent = bIsThreatContext ? ENPCSpeechEvent::Threat_Reaction_Aggro : ENPCSpeechEvent::Weapon_Ready;
		return true;
	case ENPCActionType::SHEATHE_WEAPON:
		OutEvent = ENPCSpeechEvent::Weapon_Sheathe;
		return true;
	case ENPCActionType::WARN_THREATEN:
		OutEvent = ENPCSpeechEvent::Warn;
		return true;
	default:
		// Do NOT auto-bark generic "Договорились." / "Нет." on intermediate AGREE_NOD / REFUSE_DISMISS steps
		return false;
	}
}

bool UNPCDialogueComponent::FindDataAssetSet(ENPCSpeechEvent Event, FNPCDialogueSet& OutSet) const
{
	if (!DialogueData)
	{
		return false;
	}
	for (const FNPCDialogueSet& Set : DialogueData->Sets)
	{
		if (Set.Event == Event && Set.Lines.Num() > 0)
		{
			OutSet = Set;
			return true;
		}
	}
	return false;
}

bool UNPCDialogueComponent::GetBuiltInLinesForClass(ENPCCharacterClass InClass, ENPCSpeechEvent Event, TArray<FNPCDialogueLine>& OutLines) const
{
	OutLines.Empty();

	// Distinct medieval Russian speech banks per explicit ENPCCharacterClass
	switch (InClass)
	{
	case ENPCCharacterClass::Guard:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeLine(TEXT("Здравия, путник. Соблюдай порядок в городе."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Стой спокойно. Чем могу помочь, гражданин?"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("День добрый. Держи клинок в ножнах."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Greeting_Repeat:
			OutLines.Add(MakeLine(TEXT("Снова ты? Надеюсь, без неприятностей."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Я на посту. Говори коротко."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Farewell:
			OutLines.Add(MakeLine(TEXT("Ступай с миром, путник."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Держись подальше от беды."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Gratitude_Reply:
			OutLines.Add(MakeLine(TEXT("Это мой долг. Не за что."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Служба такая. Проходи."), TEXT("Friendly")));
			return true;
		case ENPCSpeechEvent::Trade_Open:
			OutLines.Add(MakeLine(TEXT("Я стражник, а не лавочник. Иди к торговцу."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Quest_Offer:
			OutLines.Add(MakeLine(TEXT("В окрестностях шалят разбойники. Руки нам пригодятся."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Если ищешь работу — доложи капитану у ворот."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Lore_Answer:
			OutLines.Add(MakeLine(TEXT("Внутри стен тихо, но за мостом нынче неспокойно."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Говорят, бандиты сбили шайку у старой башни."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Warn:
			OutLines.Add(MakeLine(TEXT("Последнее предупреждение! Угомонись!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ещё шаг — и пойдёшь в темницу!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Threat_Reaction_Aggro:
		case ENPCSpeechEvent::Weapon_Ready:
			OutLines.Add(MakeLine(TEXT("Именем закона — к оружию!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ты сам напросился, нарушитель!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Сталь обнажена! Сдавайся немедленно!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Стража! Нарушитель порядка! Сюда!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Тревога! Подкрепление к площади!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Insult_Reply:
			OutLines.Add(MakeLine(TEXT("Следи за языком, пока не оказался в колодках."), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::SafeZone_Reminder:
		case ENPCSpeechEvent::Player_Weapon_Drawn:
			OutLines.Add(MakeLine(TEXT("Убери меч! В безопасной зоне оружие запрещено!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Подойди поближе, гражданин, не кричи через всю площадь."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Сделай пару шагов ближе — тогда поговорим."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Говори внятно, гражданин, не трать моё время."), TEXT("Neutral")));
			return true;
		default:
			break;
		}
		break;

	case ENPCCharacterClass::Merchant:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeLine(TEXT("Добро пожаловать, путник! Лучший товар на площади!"), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Рад видеть покупателя! Что ищешь?"), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Заходи, не стесняйся — цены честные!"), TEXT("Friendly")));
			return true;
		case ENPCSpeechEvent::Greeting_Repeat:
			OutLines.Add(MakeLine(TEXT("А, снова ты! Решил-таки прикупить что-нибудь?"), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Мой прилавок всегда открыт для звонкой монеты."), TEXT("Trade")));
			return true;
		case ENPCSpeechEvent::Trade_Open:
			OutLines.Add(MakeLine(TEXT("Взгляни: стальные клинки, зелья и припасы в дорогу!"), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Отборный товар, сам проверял! Показывай золото."), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Для хорошего гостя найдётся и скидка."), TEXT("Trade")));
			return true;
		case ENPCSpeechEvent::Farewell:
			OutLines.Add(MakeLine(TEXT("Удачной дороги! Заглядывай ещё!"), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Береги кошелёк и возвращайся с добычей!"), TEXT("Trade")));
			return true;
		case ENPCSpeechEvent::Gratitude_Reply:
			OutLines.Add(MakeLine(TEXT("Всегда пожалуйста! Хорошая сделка радует обоих."), TEXT("Friendly")));
			return true;
		case ENPCSpeechEvent::Quest_Offer:
			OutLines.Add(MakeLine(TEXT("Мой обоз застрял на тракте — щедро заплачу за помощь!"), TEXT("Trade")));
			return true;
		case ENPCSpeechEvent::Lore_Answer:
			OutLines.Add(MakeLine(TEXT("Караваны говорят, в горах снова неспокойно."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Flee_Start:
		case ENPCSpeechEvent::Threat_Reaction_Fear:
			OutLines.Add(MakeLine(TEXT("Не трогай меня! Бери что хочешь, только не бей!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Помогите! Грабитель на площади!"), TEXT("Panic")));
			return true;
		case ENPCSpeechEvent::Flee_Refuse_Stop:
			OutLines.Add(MakeLine(TEXT("Нет! Держись от меня подальше!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Я тебе не верю! Стража!!"), TEXT("Panic")));
			return true;
		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Стража! На помощь! Грабят!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Стражники! Сюда, скорее!"), TEXT("Panic")));
			return true;
		case ENPCSpeechEvent::SafeZone_Reminder:
		case ENPCSpeechEvent::Player_Weapon_Drawn:
			OutLines.Add(MakeLine(TEXT("Эй, убери меч! У меня здесь мирная лавка!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Calm_Down_Cautious:
			OutLines.Add(MakeLine(TEXT("Фух… держи руки на виду, ладно?"), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Подходи к прилавку — издалека торговаться неудобно!"), TEXT("Trade")));
			OutLines.Add(MakeLine(TEXT("Подойди ближе, путник, тогда покажу товар!"), TEXT("Trade")));
			return true;
		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Не разбираю твоего бормотания — покупать будешь?"), TEXT("Neutral")));
			return true;
		default:
			break;
		}
		break;

	case ENPCCharacterClass::Bandit:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeLine(TEXT("Чего вылупился? Кошелёк не жмёт?"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Не туда забрёл, путник…"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Greeting_Repeat:
			OutLines.Add(MakeLine(TEXT("Опять ты тут крутишься? Вали отсюда!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Trade_Open:
			OutLines.Add(MakeLine(TEXT("Моя торговля простая: твоё золото — твоя жизнь."), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Warn:
			OutLines.Add(MakeLine(TEXT("Проваливай, пока рёбра целы!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Не испытывай моё терпение!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Threat_Reaction_Aggro:
		case ENPCSpeechEvent::Weapon_Ready:
			OutLines.Add(MakeLine(TEXT("Хех, давно клинок не гулял! Получай!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Ну держись, сейчас я с тебя шкуру спущу!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Эй, парни, сюда! Нашего бьют!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("Шайка, ко мне! Нарубим этого умника!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Flee_Start:
			OutLines.Add(MakeLine(TEXT("Чёрт, нас жмут! Отходим!"), TEXT("Panic")));
			return true;
		case ENPCSpeechEvent::Insult_Reply:
			OutLines.Add(MakeLine(TEXT("Повтори это моему клинку в лицо!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Чё орёшь издалека? Подойди ближе, если смелый."), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Че ты там промямлил? Язык проглотил?"), TEXT("Neutral")));
			return true;
		default:
			break;
		}
		break;

	case ENPCCharacterClass::Boss:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeLine(TEXT("Кто пустил сюда этого бродягу? Говори зачем пришёл."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("У тебя есть минута, чтобы заинтересовать меня."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Threat_Reaction_Aggro:
		case ENPCSpeechEvent::Weapon_Ready:
			OutLines.Add(MakeLine(TEXT("Ты осмелился угрожать МНЕ?! Глупец!"), TEXT("Threat")));
			OutLines.Add(MakeLine(TEXT("За такие слова здесь платят головой."), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Охрана! Уберите отсюда этого наглеца!"), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Warn:
			OutLines.Add(MakeLine(TEXT("Знай своё место, пока я добрый."), TEXT("Threat")));
			return true;
		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Я не перекрикиваюсь с бродягами. Подойди ближе."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Ты что-то невнятное прохрипел. Повтори нормально."), TEXT("Neutral")));
			return true;
		default:
			break;
		}
		break;

	case ENPCCharacterClass::Civilian:
	default:
		switch (Event)
		{
		case ENPCSpeechEvent::Greeting_First:
			OutLines.Add(MakeLine(TEXT("Добрый день, путник! Какими судьбами?"), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Приветствую! Хорошая сегодня погода."), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Здравствуй! Ты не из здешних мест?"), TEXT("Friendly")));
			return true;
		case ENPCSpeechEvent::Greeting_Repeat:
			OutLines.Add(MakeLine(TEXT("О, снова привет! Что-то ещё нужно?"), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Здравствуй ещё раз."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Farewell:
			OutLines.Add(MakeLine(TEXT("Счастливого пути!"), TEXT("Friendly")));
			OutLines.Add(MakeLine(TEXT("Береги себя на дорогах."), TEXT("Friendly")));
			return true;
		case ENPCSpeechEvent::Gratitude_Reply:
			OutLines.Add(MakeLine(TEXT("Да не за что, рад помочь!"), TEXT("Friendly")));
			return true;
		case ENPCSpeechEvent::Trade_Open:
			OutLines.Add(MakeLine(TEXT("У меня нет лавки — спроси у торговца на площади."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Quest_Offer:
			OutLines.Add(MakeLine(TEXT("Я простой житель, но стражники искали смельчаков."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Lore_Answer:
			OutLines.Add(MakeLine(TEXT("Говорят, ночью за воротами лучше не гулять."), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Наш город тихий, пока стража на чеку."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Flee_Start:
			OutLines.Add(MakeLine(TEXT("А-а-а! Бежим! Спасите!!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Не трогай меня! Помогите кто-нибудь!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Пощади! Я ухожу, не бей!"), TEXT("Panic")));
			return true;
		case ENPCSpeechEvent::Flee_Refuse_Stop:
			OutLines.Add(MakeLine(TEXT("Нет! Не подходи ко мне!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Отстань от меня! Я тебе не верю!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Не остановлюсь! Помогите!"), TEXT("Panic")));
			return true;
		case ENPCSpeechEvent::Threat_Reaction_Fear:
			OutLines.Add(MakeLine(TEXT("Пожалуйста, не причиняй мне вреда!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("У меня ничего нет, клянусь!"), TEXT("Panic")));
			return true;
		case ENPCSpeechEvent::Call_Backup:
			OutLines.Add(MakeLine(TEXT("Стража! На помощь! Сюда!"), TEXT("Panic")));
			OutLines.Add(MakeLine(TEXT("Кто-нибудь, позовите стражу!"), TEXT("Panic")));
			return true;
		case ENPCSpeechEvent::Calm_Down_Cautious:
			OutLines.Add(MakeLine(TEXT("Ладно… но не смей подходить ближе!"), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Player_Weapon_Drawn:
			OutLines.Add(MakeLine(TEXT("Ох! Убери меч, ты меня пугаешь!"), TEXT("Panic")));
			return true;
		case ENPCSpeechEvent::Insult_Reply:
			OutLines.Add(MakeLine(TEXT("Зачем так грубо? Я тебе ничего не сделал."), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Come_Closer:
			OutLines.Add(MakeLine(TEXT("Подойди поближе, тогда поговорим!"), TEXT("Neutral")));
			OutLines.Add(MakeLine(TEXT("Подойди ближе, издалека плохо слышно!"), TEXT("Neutral")));
			return true;
		case ENPCSpeechEvent::Incomprehension:
			OutLines.Add(MakeLine(TEXT("Я тебя не понял... Ты в порядке?"), TEXT("Neutral")));
			return true;
		default:
			break;
		}
		break;
	}

	// Shared fallback for remaining generic events
	switch (Event)
	{
	case ENPCSpeechEvent::Agree:
		OutLines.Add(MakeLine(TEXT("Договорились."), TEXT("Friendly")));
		return true;
	case ENPCSpeechEvent::Refuse:
		OutLines.Add(MakeLine(TEXT("Нет. Даже не проси."), TEXT("Neutral")));
		return true;
	case ENPCSpeechEvent::Warn:
		OutLines.Add(MakeLine(TEXT("Осторожнее со словами!"), TEXT("Threat")));
		return true;
	case ENPCSpeechEvent::Flee_Start:
		OutLines.Add(MakeLine(TEXT("Надо убираться отсюда!"), TEXT("Panic")));
		return true;
	case ENPCSpeechEvent::Flee_Refuse_Stop:
		OutLines.Add(MakeLine(TEXT("Отстань! Не подходи!"), TEXT("Panic")));
		return true;
	case ENPCSpeechEvent::Call_Backup:
		OutLines.Add(MakeLine(TEXT("Стража! Сюда!"), TEXT("Panic")));
		return true;
	case ENPCSpeechEvent::Calm_Down_Cautious:
		OutLines.Add(MakeLine(TEXT("Ладно… но держись на расстоянии."), TEXT("Neutral")));
		return true;
	case ENPCSpeechEvent::Weapon_Sheathe:
		OutLines.Add(MakeLine(TEXT("Надеюсь, мы друг друга поняли."), TEXT("Neutral")));
		return true;
	case ENPCSpeechEvent::Come_Closer:
		OutLines.Add(MakeLine(TEXT("Подойди ближе, тогда поговорим."), TEXT("Neutral")));
		return true;
	case ENPCSpeechEvent::Incomprehension:
		OutLines.Add(MakeLine(*UNPCDecisionComponent::GetIncomprehensionReplyByClass(InClass, Language), TEXT("Neutral")));
		return true;
	default:
		return false;
	}
}

bool UNPCDialogueComponent::PickLine(ENPCSpeechEvent Event, FNPCDialogueLine& OutLine, ENPCSentiment ToneContext)
{
	TArray<FNPCDialogueLine> Candidates;

	// 1. Prefer designer's UNPCDialogueData asset
	FNPCDialogueSet AssetSet;
	if (FindDataAssetSet(Event, AssetSet))
	{
		Candidates = AssetSet.Lines;
	}
	else if (bUseBuiltInClassLines)
	{
		GetBuiltInLinesForClass(CharacterClass, Event, Candidates);
	}

	// 2. Fallback inside DialogueData if still empty
	if (Candidates.Num() == 0 && DialogueData && DialogueData->Fallback.Num() > 0)
	{
		Candidates = DialogueData->Fallback;
	}

	if (Candidates.Num() == 0)
	{
		return false;
	}

	// 3. Tone filter (if any line explicitly specifies tone filtering)
	TArray<FNPCDialogueLine> ToneMatched;
	for (const FNPCDialogueLine& Line : Candidates)
	{
		if (!Line.bUseToneFilter || Line.PreferredTone == ToneContext)
		{
			ToneMatched.Add(Line);
		}
	}
	if (ToneMatched.Num() > 0)
	{
		Candidates = MoveTemp(ToneMatched);
	}

	// 4. Exclude recently spoken lines for this event (anti-repeat)
	const int32 EventKey = static_cast<int32>(Event);
	TArray<FNPCDialogueLine> Fresh;
	for (const FNPCDialogueLine& Line : Candidates)
	{
		const FString LineStr = Line.Text.ToString();
		bool bInHistory = false;
		for (int32 i = 0; i < HistoryEventKeys.Num(); ++i)
		{
			if (HistoryEventKeys[i] == EventKey && HistoryLineTexts[i] == LineStr)
			{
				bInHistory = true;
				break;
			}
		}
		if (!bInHistory)
		{
			Fresh.Add(Line);
		}
	}

	const TArray<FNPCDialogueLine>& Pool = (Fresh.Num() > 0) ? Fresh : Candidates;

	// 5. Weighted random selection
	float TotalWeight = 0.0f;
	for (const FNPCDialogueLine& L : Pool)
	{
		TotalWeight += FMath::Max(0.01f, L.Weight);
	}

	float Roll = FMath::FRand() * TotalWeight;
	int32 ChosenIdx = Pool.Num() - 1;
	for (int32 i = 0; i < Pool.Num(); ++i)
	{
		Roll -= FMath::Max(0.01f, Pool[i].Weight);
		if (Roll <= 0.0f)
		{
			ChosenIdx = i;
			break;
		}
	}

	OutLine = Pool[ChosenIdx];
	if (OutLine.DisplaySeconds <= 0.0f)
	{
		OutLine.DisplaySeconds = ComputeAutoDisplayDuration(OutLine.Text.ToString());
	}
	return true;
}

bool UNPCDialogueComponent::Say(ENPCSpeechEvent Event, ENPCSentiment ToneContext)
{
	const int32 EventKey = static_cast<int32>(Event);
	float EventCooldown = 1.5f;
	int32 EventPriority = GetDefaultEventPriority(Event);

	FNPCDialogueSet AssetSet;
	if (FindDataAssetSet(Event, AssetSet))
	{
		EventCooldown = AssetSet.CooldownSeconds;
		EventPriority = AssetSet.Priority;
	}

	// Priority & global anti-spam check
	const bool bCanInterrupt = (EventPriority > ActiveLinePriority);
	if (bIsSpeaking && !bCanInterrupt && (ElapsedClockSec - LastLineSpokenTimeSec) < MinSecondsBetweenLines)
	{
		return false;
	}

	// Per-event cooldown check (high-priority emergency events still respect short cooldown)
	for (int32 i = 0; i < EventCooldownKeys.Num(); ++i)
	{
		if (EventCooldownKeys[i] == EventKey)
		{
			if ((ElapsedClockSec - EventLastSpokenTimes[i]) < EventCooldown)
			{
				return false;
			}
			break;
		}
	}

	FNPCDialogueLine ChosenLine;
	if (!PickLine(Event, ChosenLine, ToneContext))
	{
		return false;
	}

	// Update history (keep at most NoRepeatHistory entries per event)
	if (NoRepeatHistory > 0)
	{
		int32 CountForEvent = 0;
		int32 FirstIdxForEvent = -1;
		for (int32 i = 0; i < HistoryEventKeys.Num(); ++i)
		{
			if (HistoryEventKeys[i] == EventKey)
			{
				if (FirstIdxForEvent < 0) FirstIdxForEvent = i;
				CountForEvent++;
			}
		}
		if (CountForEvent >= NoRepeatHistory && FirstIdxForEvent >= 0)
		{
			// Overwrite oldest entry for this event
			HistoryLineTexts[FirstIdxForEvent] = ChosenLine.Text.ToString();
		}
		else
		{
			HistoryEventKeys.Add(EventKey);
			HistoryLineTexts.Add(ChosenLine.Text.ToString());
		}
	}

	// Update cooldown timestamp
	bool bUpdatedCd = false;
	for (int32 i = 0; i < EventCooldownKeys.Num(); ++i)
	{
		if (EventCooldownKeys[i] == EventKey)
		{
			EventLastSpokenTimes[i] = ElapsedClockSec;
			bUpdatedCd = true;
			break;
		}
	}
	if (!bUpdatedCd)
	{
		EventCooldownKeys.Add(EventKey);
		EventLastSpokenTimes.Add(ElapsedClockSec);
	}

	CurrentLine = ChosenLine;
	bIsSpeaking = true;
	LastLineSpokenTimeSec = ElapsedClockSec;
	RemainingDisplaySec = ChosenLine.DisplaySeconds;
	ActiveLinePriority = EventPriority;

	if (Event == ENPCSpeechEvent::Greeting_First)
	{
		bHasGreetedPlayer = true;
	}

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("Dialogue [%s / Class=%d]: event=%d line='%s' (%.1fs)"),
		*DisplayName.ToString(), static_cast<int32>(CharacterClass), EventKey, *ChosenLine.Text.ToString(), RemainingDisplaySec);

	OnLineSpoken.Broadcast(CurrentLine, Event);
	return true;
}

void UNPCDialogueComponent::SayCustom(const FText& Text, float DurationSeconds, FName MoodTag)
{
	FNPCDialogueLine Line;
	Line.Text = Text;
	Line.MoodTag = MoodTag;
	Line.DisplaySeconds = (DurationSeconds > 0.0f) ? DurationSeconds : ComputeAutoDisplayDuration(Text.ToString());

	CurrentLine = Line;
	bIsSpeaking = true;
	LastLineSpokenTimeSec = ElapsedClockSec;
	RemainingDisplaySec = Line.DisplaySeconds;
	ActiveLinePriority = 6;

	OnLineSpoken.Broadcast(CurrentLine, ENPCSpeechEvent::Lore_Answer);
}

void UNPCDialogueComponent::StopSpeaking()
{
	if (!bIsSpeaking)
	{
		return;
	}
	bIsSpeaking = false;
	RemainingDisplaySec = 0.0f;
	ActiveLinePriority = 0;
	OnLineFinished.Broadcast();
}

void UNPCDialogueComponent::HandlePlanGenerated(const FNPCPlan& Plan)
{
	if (!bAutoSpeak)
	{
		return;
	}

	bSpokeForCurrentPlan = false;
	bLastPlanWasThreat = (Plan.DetectedIntent == ENPCIntent::Threat)
		|| (Plan.DetectedSentiment == ENPCSentiment::Aggressive);

	ENPCSpeechEvent Event;
	if (MapPlanToSpeechEvent(Plan, bHasGreetedPlayer, Event))
	{
		if (Say(Event, Plan.DetectedSentiment))
		{
			bSpokeForCurrentPlan = true;
		}
	}
}

void UNPCDialogueComponent::HandleActionExecuted(ENPCActionType Action)
{
	if (!bAutoSpeak || bSpokeForCurrentPlan)
	{
		return;
	}

	ENPCSpeechEvent Event;
	if (MapActionToSpeechEvent(Action, bLastPlanWasThreat, Event))
	{
		if (Say(Event, bLastPlanWasThreat ? ENPCSentiment::Aggressive : ENPCSentiment::Neutral))
		{
			bSpokeForCurrentPlan = true;
		}
	}
}

void UNPCDialogueComponent::HandleSpeechDropped(const FString& Utterance, const FString& Reason, const FString& IncomprehensionReply)
{
	if (!bAutoSpeak)
	{
		return;
	}

	if (!Say(ENPCSpeechEvent::Incomprehension, ENPCSentiment::Neutral) && !IncomprehensionReply.IsEmpty())
	{
		SayCustom(FText::FromString(IncomprehensionReply), 0.0f, FName(TEXT("Neutral")));
	}
}

void UNPCDialogueComponent::HandlePanicIgnoredSpeech(const FString& IgnoredUtterance)
{
	if (!bAutoSpeak)
	{
		return;
	}
	Say(ENPCSpeechEvent::Flee_Refuse_Stop, ENPCSentiment::Aggressive);
}

void UNPCDialogueComponent::HandleAskPlayerCloser(const FString& Utterance, float DistanceMeters)
{
	if (!bAutoSpeak)
	{
		return;
	}
	bSpokeForCurrentPlan = true;
	Say(ENPCSpeechEvent::Come_Closer, ENPCSentiment::Neutral);
}
