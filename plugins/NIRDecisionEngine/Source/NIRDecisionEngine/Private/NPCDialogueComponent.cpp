// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCDialogueComponent.h"
#include "NPCDecisionComponent.h"
#include "NIRDecisionEngineModule.h"

namespace
{
	static inline int32 MakeHistoryKey(ENPCSpeechEvent Event, ENPCSentiment ToneContext)
	{
		return static_cast<int32>(Event) * 4 + static_cast<int32>(ToneContext);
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
	bAutoMatchPlayerLanguage = true;
	DisplayName = FText::FromString(TEXT("Горожанин"));
	NameplateColor = GetDefaultClassColor(ENPCCharacterClass::Civilian);
	MinSecondsBetweenLines = 1.0f;
	NoRepeatHistory = 3;
	ShortAnswerWindowSeconds = 10.0f;
	bIsSpeaking = false;
	bAwaitingShortAnswer = false;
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
			DecisionComponent->OnPlayerWeaponDrawnNear.AddDynamic(this, &UNPCDialogueComponent::HandlePlayerWeaponDrawnNear);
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

	if (bAwaitingShortAnswer)
	{
		AwaitingShortAnswerRemainingSec -= DeltaTime;
		if (AwaitingShortAnswerRemainingSec <= 0.0f)
		{
			bAwaitingShortAnswer = false;
			AwaitingShortAnswerRemainingSec = 0.0f;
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
	if (InArchetype->Identity.HasAnyData())
	{
		Identity = InArchetype->Identity;
	}
}

FNPCIdentityProfile UNPCDialogueComponent::GetDefaultIdentityForClass(ENPCCharacterClass InClass)
{
	return GetDefaultIdentityForClassLocalized(InClass, TEXT("ru"));
}

FNPCIdentityProfile UNPCDialogueComponent::GetDefaultIdentityForClassLocalized(ENPCCharacterClass InClass, const FString& InLanguage)
{
	FNPCIdentityProfile Profile;
	const bool bIsEn = InLanguage.Equals(TEXT("en"), ESearchCase::IgnoreCase);

	if (bIsEn)
	{
		switch (InClass)
		{
		case ENPCCharacterClass::Guard:
			Profile.FirstName = FText::FromString(TEXT("Lydia"));
			Profile.RoleTitle = FText::FromString(TEXT("city watch guard"));
			Profile.Occupation = FText::FromString(TEXT("patrol the square and keep the peace"));
			break;

		case ENPCCharacterClass::Merchant:
			Profile.FirstName = FText::FromString(TEXT("Walter"));
			Profile.RoleTitle = FText::FromString(TEXT("local merchant"));
			Profile.Occupation = FText::FromString(TEXT("run a stall and trade wares on the square"));
			break;

		case ENPCCharacterClass::Bandit:
			Profile.FirstName = FText::FromString(TEXT("Scar"));
			Profile.RoleTitle = FText::FromString(TEXT("free highwayman"));
			Profile.Occupation = FText::FromString(TEXT("take what I want on the open road"));
			break;

		case ENPCCharacterClass::Boss:
			Profile.FirstName = FText::FromString(TEXT("Baron Wolf"));
			Profile.RoleTitle = FText::FromString(TEXT("lord of these streets"));
			Profile.Occupation = FText::FromString(TEXT("keep this whole district in my grip"));
			break;

		case ENPCCharacterClass::Civilian:
		default:
			Profile.FirstName = FText::FromString(TEXT("Thomas"));
			Profile.RoleTitle = FText::FromString(TEXT("ordinary townsfolk"));
			Profile.Occupation = FText::FromString(TEXT("live by the square and tend to my chores"));
			break;
		}
		return Profile;
	}

	switch (InClass)
	{
	case ENPCCharacterClass::Guard:
		Profile.FirstName = FText::FromString(TEXT("Лидия"));
		Profile.RoleTitle = FText::FromString(TEXT("стражник городской стражи"));
		Profile.Occupation = FText::FromString(TEXT("патрулирую площадь и слежу за порядком"));
		break;

	case ENPCCharacterClass::Merchant:
		Profile.FirstName = FText::FromString(TEXT("Вальтер"));
		Profile.RoleTitle = FText::FromString(TEXT("местный торговец"));
		Profile.Occupation = FText::FromString(TEXT("держу лавку и торгую на площади"));
		break;

	case ENPCCharacterClass::Bandit:
		Profile.FirstName = FText::FromString(TEXT("Шрам"));
		Profile.RoleTitle = FText::FromString(TEXT("вольный разбойник"));
		Profile.Occupation = FText::FromString(TEXT("беру своё на большой дороге"));
		break;

	case ENPCCharacterClass::Boss:
		Profile.FirstName = FText::FromString(TEXT("Барон Вольф"));
		Profile.RoleTitle = FText::FromString(TEXT("главарь здешних мест"));
		Profile.Occupation = FText::FromString(TEXT("держу в руках весь этот район"));
		break;

	case ENPCCharacterClass::Civilian:
	default:
		Profile.FirstName = FText::FromString(TEXT("Томас"));
		Profile.RoleTitle = FText::FromString(TEXT("обычный горожанин"));
		Profile.Occupation = FText::FromString(TEXT("живу здесь у площади и занимаюсь хозяйством"));
		break;
	}
	return Profile;
}

void UNPCDialogueComponent::UpdateLanguageFromUtterance(const FString& Utterance)
{
	if (!bAutoMatchPlayerLanguage || Utterance.IsEmpty())
	{
		return;
	}

	int32 Cyrillic = 0;
	int32 Latin = 0;
	for (int32 i = 0; i < Utterance.Len(); ++i)
	{
		const TCHAR Ch = Utterance[i];
		if (Ch >= 0x0400 && Ch <= 0x04FF)
		{
			Cyrillic++;
		}
		else if ((Ch >= TEXT('a') && Ch <= TEXT('z')) || (Ch >= TEXT('A') && Ch <= TEXT('Z')))
		{
			Latin++;
		}
	}

	FString TargetLang;
	if (Cyrillic == 0 && Latin > 0)
	{
		TargetLang = TEXT("en");
	}
	else if (Cyrillic > 0)
	{
		TargetLang = TEXT("ru");
	}
	else
	{
		return;
	}

	if (Language.Equals(TargetLang, ESearchCase::IgnoreCase))
	{
		return;
	}

	const FString OldGenericRu = NIRTypeHelpers::CharacterClassToDisplayName(CharacterClass, TEXT("ru"));
	const FString OldGenericEn = NIRTypeHelpers::CharacterClassToDisplayName(CharacterClass, TEXT("en"));
	const FString CurDisp = DisplayName.ToString().TrimStartAndEnd();
	if (CurDisp.IsEmpty() || CurDisp == OldGenericRu || CurDisp == OldGenericEn)
	{
		DisplayName = FText::FromString(NIRTypeHelpers::CharacterClassToDisplayName(CharacterClass, TargetLang));
	}

	Language = TargetLang;

	if (DecisionComponent != nullptr)
	{
		DecisionComponent->PreferredLanguage = TargetLang;
		if (DecisionComponent->NPCName.IsEmpty() || DecisionComponent->NPCName == OldGenericRu || DecisionComponent->NPCName == OldGenericEn)
		{
			DecisionComponent->NPCName = NIRTypeHelpers::CharacterClassToDisplayName(CharacterClass, TargetLang);
		}
	}
}

FString UNPCDialogueComponent::FormatIdentityTokens(const FString& TemplateText) const
{
	if (!TemplateText.Contains(TEXT("{")))
	{
		return TemplateText;
	}

	const FNPCIdentityProfile Defaults = GetDefaultIdentityForClassLocalized(CharacterClass, Language);

	FString NameVal = Identity.FirstName.ToString().TrimStartAndEnd();
	if (NameVal.IsEmpty())
	{
		const FString DispStr = DisplayName.ToString().TrimStartAndEnd();
		const FString GenericClassDispRu = NIRTypeHelpers::CharacterClassToDisplayName(CharacterClass, TEXT("ru"));
		const FString GenericClassDispEn = NIRTypeHelpers::CharacterClassToDisplayName(CharacterClass, TEXT("en"));
		if (!DispStr.IsEmpty() && DispStr != GenericClassDispRu && DispStr != GenericClassDispEn)
		{
			NameVal = DispStr;
		}
		else
		{
			NameVal = Defaults.FirstName.ToString();
		}
	}

	FString RoleVal = Identity.RoleTitle.ToString().TrimStartAndEnd();
	if (RoleVal.IsEmpty())
	{
		RoleVal = Defaults.RoleTitle.ToString();
	}

	FString JobVal = Identity.Occupation.ToString().TrimStartAndEnd();
	if (JobVal.IsEmpty())
	{
		JobVal = Defaults.Occupation.ToString();
	}

	FString BioVal = Identity.ShortBio.ToString().TrimStartAndEnd();

	FString Result = TemplateText;
	Result = Result.Replace(TEXT("{Name}"), *NameVal);
	Result = Result.Replace(TEXT("{Role}"), *RoleVal);
	Result = Result.Replace(TEXT("{Job}"), *JobVal);
	Result = Result.Replace(TEXT("{Bio}"), *BioVal);
	return Result;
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

	// Semantic sub-topic detection for peaceful utterances ("Кто ты?" -> Self_Introduction, "Алло!" -> Attention_Call)
	if (Plan.DetectedSentiment != ENPCSentiment::Aggressive && !Plan.SourceUtterance.IsEmpty())
	{
		if (NIRTypeHelpers::IsIdentityQuestionUtterance(Plan.SourceUtterance))
		{
			OutEvent = ENPCSpeechEvent::Self_Introduction;
			return true;
		}
		if ((Plan.DetectedIntent == ENPCIntent::Greeting || Plan.DetectedIntent == ENPCIntent::Other) &&
			NIRTypeHelpers::IsAttentionCallUtterance(Plan.SourceUtterance))
		{
			OutEvent = ENPCSpeechEvent::Attention_Call;
			return true;
		}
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
	case ENPCIntent::Other:
		OutEvent = ENPCSpeechEvent::General_Reply;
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

	// 3. Tone filter: strictly prefer exact tone-tagged lines first, then fall back to untagged generic lines
	TArray<FNPCDialogueLine> ExactTone;
	TArray<FNPCDialogueLine> Untagged;
	for (const FNPCDialogueLine& Line : Candidates)
	{
		if (Line.bUseToneFilter)
		{
			if (Line.PreferredTone == ToneContext)
			{
				ExactTone.Add(Line);
			}
		}
		else
		{
			Untagged.Add(Line);
		}
	}

	if (ExactTone.Num() > 0)
	{
		Candidates = MoveTemp(ExactTone);
	}
	else if (Untagged.Num() > 0)
	{
		Candidates = MoveTemp(Untagged);
	}

	// 4. Exclude recently spoken lines for this (Event, ToneContext) pair (true FIFO + no back-to-back repeat)
	const int32 HistKey = MakeHistoryKey(Event, ToneContext);
	FString MostRecentLine;
	for (int32 i = HistoryEventKeys.Num() - 1; i >= 0; --i)
	{
		if (HistoryEventKeys[i] == HistKey)
		{
			MostRecentLine = HistoryLineTexts[i];
			break;
		}
	}

	TArray<FNPCDialogueLine> Fresh;
	for (const FNPCDialogueLine& Line : Candidates)
	{
		const FString LineStr = FormatIdentityTokens(Line.Text.ToString());
		bool bInHistory = false;
		for (int32 i = 0; i < HistoryEventKeys.Num(); ++i)
		{
			if (HistoryEventKeys[i] == HistKey && HistoryLineTexts[i] == LineStr)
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

	// If all lines in the pool have been used recently, still exclude the immediately previous line to prevent back-to-back repeat!
	TArray<FNPCDialogueLine> NotImmediateRepeat;
	if (Fresh.Num() == 0 && Candidates.Num() > 1 && !MostRecentLine.IsEmpty())
	{
		for (const FNPCDialogueLine& Line : Candidates)
		{
			if (FormatIdentityTokens(Line.Text.ToString()) != MostRecentLine)
			{
				NotImmediateRepeat.Add(Line);
			}
		}
	}

	const TArray<FNPCDialogueLine>& Pool = (Fresh.Num() > 0)
		? Fresh
		: ((NotImmediateRepeat.Num() > 0) ? NotImmediateRepeat : Candidates);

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
	const FString FormattedText = FormatIdentityTokens(OutLine.Text.ToString());
	OutLine.Text = FText::FromString(FormattedText);
	if (OutLine.DisplaySeconds <= 0.0f)
	{
		OutLine.DisplaySeconds = ComputeAutoDisplayDuration(FormattedText);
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

	// Per-event cooldown check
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

	// Update FIFO anti-repeat history per (Event, ToneContext)
	if (NoRepeatHistory > 0)
	{
		const int32 HistKey = MakeHistoryKey(Event, ToneContext);
		int32 CountForKey = 0;
		int32 OldestIdxForKey = -1;
		for (int32 i = 0; i < HistoryEventKeys.Num(); ++i)
		{
			if (HistoryEventKeys[i] == HistKey)
			{
				if (OldestIdxForKey < 0)
				{
					OldestIdxForKey = i;
				}
				CountForKey++;
			}
		}
		if (CountForKey >= NoRepeatHistory && OldestIdxForKey >= 0)
		{
			HistoryEventKeys.RemoveAt(OldestIdxForKey);
			HistoryLineTexts.RemoveAt(OldestIdxForKey);
		}
		HistoryEventKeys.Add(HistKey);
		HistoryLineTexts.Add(ChosenLine.Text.ToString());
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

	// Track whether this spoken line is a closed question expecting a brief player answer ("Да" / "Нет" / "Проездом")
	if (ChosenLine.bExpectsShortAnswer && ShortAnswerWindowSeconds > 0.0f)
	{
		bAwaitingShortAnswer = true;
		AwaitingShortAnswerRemainingSec = ShortAnswerWindowSeconds;
	}
	else
	{
		bAwaitingShortAnswer = false;
		AwaitingShortAnswerRemainingSec = 0.0f;
	}

	if (Event == ENPCSpeechEvent::Greeting_First)
	{
		bHasGreetedPlayer = true;
	}

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("Dialogue [%s / Class=%d]: event=%d tone=%d qFlag=%s line='%s' (%.1fs)"),
		*DisplayName.ToString(), static_cast<int32>(CharacterClass), EventKey, static_cast<int32>(ToneContext),
		bAwaitingShortAnswer ? TEXT("YES") : TEXT("NO"), *ChosenLine.Text.ToString(), RemainingDisplaySec);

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
	bAwaitingShortAnswer = false;
	AwaitingShortAnswerRemainingSec = 0.0f;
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

bool UNPCDialogueComponent::TryHandlePendingShortAnswer(
	const FString& Utterance,
	ENPCIntent Intent,
	ENPCSentiment Sentiment,
	bool bIsDrop
)
{
	if (!bAwaitingShortAnswer || AwaitingShortAnswerRemainingSec <= 0.0f)
	{
		bAwaitingShortAnswer = false;
		AwaitingShortAnswerRemainingSec = 0.0f;
		return false;
	}

	// Consume the awaiting window on ANY incoming player utterance so explicit intents never get stuck
	bAwaitingShortAnswer = false;
	AwaitingShortAnswerRemainingSec = 0.0f;

	if (DecisionComponent != nullptr &&
		(DecisionComponent->EmotionalState == ENPCEmotionalState::Panicked ||
		 DecisionComponent->EmotionalState == ENPCEmotionalState::Hostile ||
		 DecisionComponent->EmotionalState == ENPCEmotionalState::Surrendered))
	{
		return false;
	}

	// Threats, insults, and aggressive replies always take priority over polite "Понятно."
	if (Sentiment == ENPCSentiment::Aggressive || UNPCDecisionComponent::HasDirectViolenceWords(Utterance))
	{
		return false;
	}

	if (!bIsDrop)
	{
		// Only acknowledge generic short replies (Other + non-aggressive, not identity/call-out)
		if (Intent != ENPCIntent::Other ||
			NIRTypeHelpers::IsIdentityQuestionUtterance(Utterance) ||
			NIRTypeHelpers::IsAttentionCallUtterance(Utterance))
		{
			return false;
		}
		return Say(ENPCSpeechEvent::Question_Acknowledge, Sentiment);
	}

	// Soft Tier-2 DROP rescue while a closed question is open (e.g. "Проездом.", "Никого.", "Да, я издалека."):
	// still require real words (must pass Tier 1 Pre-Gate!)
	FString PreGateReason;
	if (UNPCDecisionComponent::ValidateSpeechPreGate(Utterance, PreGateReason))
	{
		return false;
	}

	return Say(ENPCSpeechEvent::Question_Acknowledge, ENPCSentiment::Neutral);
}

void UNPCDialogueComponent::HandlePlanGenerated(const FNPCPlan& Plan)
{
	if (!bAutoSpeak)
	{
		return;
	}

	UpdateLanguageFromUtterance(Plan.SourceUtterance);

	bSpokeForCurrentPlan = false;
	bLastPlanWasThreat = (Plan.DetectedIntent == ENPCIntent::Threat)
		|| (Plan.DetectedSentiment == ENPCSentiment::Aggressive);

	// Check if player just gave a short answer to our previous closed question ("Ты не из здешних мест?" -> "Нет." -> "Ясно.")
	if (bAwaitingShortAnswer &&
		TryHandlePendingShortAnswer(Plan.SourceUtterance, Plan.DetectedIntent, Plan.DetectedSentiment, Plan.bIsDrop))
	{
		bSpokeForCurrentPlan = true;
		return;
	}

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

	UpdateLanguageFromUtterance(Utterance);

	// If NPC just asked a closed question ("Ты не из здешних мест?"), accept valid short replies like "Проездом." / "Just passing through."
	if (bAwaitingShortAnswer &&
		TryHandlePendingShortAnswer(Utterance, ENPCIntent::Other, ENPCSentiment::Neutral, /*bIsDrop=*/true))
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
	UpdateLanguageFromUtterance(IgnoredUtterance);
	bAwaitingShortAnswer = false;
	AwaitingShortAnswerRemainingSec = 0.0f;
	Say(ENPCSpeechEvent::Flee_Refuse_Stop, ENPCSentiment::Aggressive);
}

void UNPCDialogueComponent::HandleAskPlayerCloser(const FString& Utterance, float DistanceMeters)
{
	if (!bAutoSpeak)
	{
		return;
	}
	UpdateLanguageFromUtterance(Utterance);
	bAwaitingShortAnswer = false;
	AwaitingShortAnswerRemainingSec = 0.0f;
	bSpokeForCurrentPlan = true;
	Say(ENPCSpeechEvent::Come_Closer, ENPCSentiment::Neutral);
}

void UNPCDialogueComponent::HandlePlayerWeaponDrawnNear(bool bInSafeZone)
{
	if (!bAutoSpeak)
	{
		return;
	}
	bAwaitingShortAnswer = false;
	AwaitingShortAnswerRemainingSec = 0.0f;
	const ENPCSpeechEvent Evt = bInSafeZone
		? ENPCSpeechEvent::SafeZone_Reminder
		: ENPCSpeechEvent::Player_Weapon_Drawn;
	Say(Evt, ENPCSentiment::Aggressive);
}
