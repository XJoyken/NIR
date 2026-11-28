// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCDecisionComponent.h"
#include "NPCDialogueComponent.h"
#include "NPCDialogueTypes.h"
#include "NPCWeaponComponent.h"
#include "NIRBrainSubsystem.h"
#include "NPCDiffusionWorker.h"
#include "NPCTransitionValidator.h"
#include "NIRDecisionEngineModule.h"

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
#include "Engine/World.h"
#include "Engine/GameInstance.h"
#include "GameFramework/Actor.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/PlayerController.h"
#endif

namespace
{
	static inline bool IsLetterChar(TCHAR Ch)
	{
		if ((Ch >= TEXT('a') && Ch <= TEXT('z')) || (Ch >= TEXT('A') && Ch <= TEXT('Z')))
		{
			return true;
		}
		if (Ch >= 0x0400 && Ch <= 0x04FF)
		{
			return true;
		}
		return FChar::IsAlpha(Ch);
	}

	static inline bool IsVowelChar(TCHAR Ch)
	{
		if (Ch == TEXT('a') || Ch == TEXT('e') || Ch == TEXT('i') ||
			Ch == TEXT('o') || Ch == TEXT('u') || Ch == TEXT('y') ||
			Ch == TEXT('A') || Ch == TEXT('E') || Ch == TEXT('I') ||
			Ch == TEXT('O') || Ch == TEXT('U') || Ch == TEXT('Y'))
		{
			return true;
		}
		if (Ch == 0x0430 || Ch == 0x0435 || Ch == 0x0451 ||
			Ch == 0x0438 || Ch == 0x043E || Ch == 0x0443 ||
			Ch == 0x044B || Ch == 0x044D || Ch == 0x044E ||
			Ch == 0x044F)
		{
			return true;
		}
		if (Ch == 0x0410 || Ch == 0x0415 || Ch == 0x0401 ||
			Ch == 0x0418 || Ch == 0x041E || Ch == 0x0423 ||
			Ch == 0x042B || Ch == 0x042D || Ch == 0x042E ||
			Ch == 0x042F)
		{
			return true;
		}
		return false;
	}

	static inline bool IsBadPrefixSymbol(TCHAR Ch)
	{
		return (Ch == TEXT(';') || Ch == TEXT(':') || Ch == TEXT('/') || Ch == TEXT('\\') ||
			Ch == TEXT('~') || Ch == TEXT('|'));
	}

	static inline bool IsBadInWordSymbol(TCHAR Ch)
	{
		return (Ch == TEXT(';') || Ch == TEXT(':') || Ch == TEXT('/') || Ch == TEXT('\\') ||
			Ch == TEXT('_') || Ch == TEXT('~') || Ch == TEXT('|') || Ch == TEXT('@') ||
			Ch == TEXT('#') || Ch == TEXT('$') || Ch == TEXT('%') || Ch == TEXT('^') ||
			Ch == TEXT('&') || Ch == TEXT('*') || Ch == TEXT('+') || Ch == TEXT('=') ||
			Ch == TEXT('<') || Ch == TEXT('>') || Ch == TEXT('{') || Ch == TEXT('}') ||
			Ch == TEXT('[') || Ch == TEXT(']') || Ch == TEXT('`') || Ch == TEXT('?'));
	}

	static bool PlanContainsAction(const FNPCPlan& Plan, ENPCActionType TargetAction)
	{
		for (const FNPCDecisionStep& Step : Plan.Steps)
		{
			if (Step.Action == TargetAction)
			{
				return true;
			}
		}
		return false;
	}
}

UNPCDecisionComponent::UNPCDecisionComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	CurrentStepIndex = 0;
	bIsThinking = false;
	ConfidenceThreshold = 0.45f;
	DropConfidenceThreshold = 0.75f;
	DropMarginThreshold = 0.45f;
	NPCName = TEXT("Горожанин");
	PreferredLanguage = TEXT("ru");
	IncomprehensionAction = ENPCActionType::REFUSE_DISMISS;

	CharacterClass = ENPCCharacterClass::Civilian;
	ArchetypeData = nullptr;
	bApplyClassPresetOnBeginPlay = true;
	bRespondsToBackupAlarm = false;

	bHasWeapon = false;
	bWeaponDrawn = false;
	bReactToPlayerWeaponDraw = true;
	WeaponReactionRadiusMeters = 6.0f;
	WeaponReactionCooldownSec = 5.0f;
	SafeZoneOverlapCount = 0;
	bUseBrainSubsystem = true;

	EmotionalState = ENPCEmotionalState::Calm;
	FearLevel = 0.0f;
	HostilityLevel = 0.0f;
	bEnableEmotionalInertia = true;
	HighConfidenceThreshold = 0.85f;
	HighConfidenceMargin = 0.55f;
	PanicLockDistanceMeters = 20.0f;
	MinPostEscapeCalmSec = 5.0f;

	bRequireCloseDistanceForDialogue = true;
	ConversationMaxDistanceMeters = 3.0f;
}

void UNPCDecisionComponent::BeginPlay()
{
	Super::BeginPlay();
	CurrentStepIndex = 0;
	bIsThinking = false;

	if (ArchetypeData != nullptr)
	{
		ApplyArchetype(ArchetypeData);
	}
	else if (bApplyClassPresetOnBeginPlay)
	{
		ApplyDefaultClassPreset(CharacterClass);
	}
	else
	{
		// Keep bHasWeapon and GameState.bIsNPCArmed consistent
		if (bHasWeapon)
		{
			GameState.bIsNPCArmed = true;
		}
		else if (GameState.bIsNPCArmed)
		{
			bHasWeapon = true;
		}
	}
}

void UNPCDecisionComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	// Keep GameState.DistanceToPlayer & bIsPlayerArmed fresh automatically (every 0.15s) so 20m panic lock,
	// 3m dialogue gate, and 6m weapon-draw reaction work reliably with zero Blueprint timers.
	AutoDistanceSyncAccumSec += DeltaTime;
	if (AutoDistanceSyncAccumSec >= 0.15f)
	{
		AutoDistanceSyncAccumSec = 0.0f;
		if (UWorld* World = GetWorld())
		{
			if (AActor* Owner = GetOwner())
			{
				if (APlayerController* PC = World->GetFirstPlayerController())
				{
					if (APawn* PlayerPawn = PC->GetPawn())
					{
						const float DistMeters = FVector::Dist(Owner->GetActorLocation(), PlayerPawn->GetActorLocation()) / 100.0f;
						GameState.DistanceToPlayer = FMath::Clamp(DistMeters, 0.0f, 50.0f);

						if (UNPCWeaponComponent* PlayerWeapon = PlayerPawn->FindComponentByClass<UNPCWeaponComponent>())
						{
							GameState.bIsPlayerArmed = PlayerWeapon->bWeaponDrawn;
							EvaluatePlayerWeaponReaction(GameState.DistanceToPlayer, GameState.bIsPlayerArmed);
						}
					}
				}
			}
		}
	}
#endif

	UpdateEmotionalDecay(DeltaTime);
}

void UNPCDecisionComponent::ApplyArchetype(UNPCArchetypeData* InArchetype)
{
	if (!InArchetype)
	{
		return;
	}

	ArchetypeData = InArchetype;
	CharacterClass = InArchetype->CharacterClass;
	if (!InArchetype->DefaultDisplayName.IsEmpty())
	{
		NPCName = InArchetype->DefaultDisplayName.ToString();
	}
	else
	{
		NPCName = NIRTypeHelpers::CharacterClassToDisplayName(CharacterClass, PreferredLanguage);
	}

	GameState.NPCCourage = InArchetype->DefaultStats.NPCCourage;
	GameState.NPCAggression = InArchetype->DefaultStats.NPCAggression;
	GameState.NPCSociability = InArchetype->DefaultStats.NPCSociability;
	GameState.NPCHealth = InArchetype->DefaultStats.NPCHealth;
	GameState.ReputationWithPlayer = InArchetype->DefaultStats.ReputationWithPlayer;

	SetHasWeapon(InArchetype->bHasWeaponByDefault);
	bRespondsToBackupAlarm = InArchetype->bRespondsToBackupAlarm;

	if (GetOwner() != nullptr)
	{
		if (UNPCDialogueComponent* SiblingDlg = GetOwner()->FindComponentByClass<UNPCDialogueComponent>())
		{
			SiblingDlg->SyncFromDecisionComponent(this);
		}
	}

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Applied archetype '%s' (Class=%d, HasWeapon=%s, Courage=%.2f)"),
		*NPCName, static_cast<int32>(CharacterClass), bHasWeapon ? TEXT("YES") : TEXT("NO"), GameState.NPCCourage);
}

void UNPCDecisionComponent::ApplyDefaultClassPreset(ENPCCharacterClass InClass)
{
	CharacterClass = InClass;
	NPCName = NIRTypeHelpers::CharacterClassToDisplayName(InClass, PreferredLanguage);

	switch (InClass)
	{
	case ENPCCharacterClass::Civilian:
		GameState.NPCCourage = 0.20f;
		GameState.NPCAggression = 0.15f;
		GameState.NPCSociability = 0.70f;
		GameState.ReputationWithPlayer = 0.0f;
		SetHasWeapon(false);
		bRespondsToBackupAlarm = false;
		break;

	case ENPCCharacterClass::Merchant:
		GameState.NPCCourage = 0.40f;
		GameState.NPCAggression = 0.20f;
		GameState.NPCSociability = 0.85f;
		GameState.ReputationWithPlayer = 0.2f;
		SetHasWeapon(false);
		bRespondsToBackupAlarm = false;
		break;

	case ENPCCharacterClass::Guard:
		GameState.NPCCourage = 0.85f;
		GameState.NPCAggression = 0.60f;
		GameState.NPCSociability = 0.45f;
		GameState.ReputationWithPlayer = 0.0f;
		SetHasWeapon(true);
		bRespondsToBackupAlarm = true;
		break;

	case ENPCCharacterClass::Bandit:
		GameState.NPCCourage = 0.70f;
		GameState.NPCAggression = 0.85f;
		GameState.NPCSociability = 0.25f;
		GameState.ReputationWithPlayer = -0.4f;
		SetHasWeapon(true);
		bRespondsToBackupAlarm = false;
		break;

	case ENPCCharacterClass::Boss:
		GameState.NPCCourage = 0.95f;
		GameState.NPCAggression = 0.90f;
		GameState.NPCSociability = 0.30f;
		GameState.ReputationWithPlayer = -0.3f;
		SetHasWeapon(true);
		bRespondsToBackupAlarm = false;
		break;

	default:
		break;
	}

	if (GetOwner() != nullptr)
	{
		if (UNPCDialogueComponent* SiblingDlg = GetOwner()->FindComponentByClass<UNPCDialogueComponent>())
		{
			SiblingDlg->SyncFromDecisionComponent(this);
		}
	}
}

void UNPCDecisionComponent::EnterSafeZone()
{
	SafeZoneOverlapCount++;
	GameState.bInSafeZone = (SafeZoneOverlapCount > 0);
}

void UNPCDecisionComponent::ExitSafeZone()
{
	SafeZoneOverlapCount = FMath::Max(0, SafeZoneOverlapCount - 1);
	GameState.bInSafeZone = (SafeZoneOverlapCount > 0);
}

void UNPCDecisionComponent::SetHasWeapon(bool bNewHasWeapon)
{
	bHasWeapon = bNewHasWeapon;
	// GameState.bIsNPCArmed tells DDM & TransitionValidator whether this NPC is capable of READY_WEAPON
	GameState.bIsNPCArmed = bNewHasWeapon;
	if (!bHasWeapon && bWeaponDrawn)
	{
		bWeaponDrawn = false;
		OnWeaponDrawRequested.Broadcast(false);
	}
}

void UNPCDecisionComponent::SetWeaponDrawn(bool bNewWeaponDrawn)
{
	bWeaponDrawn = bHasWeapon ? bNewWeaponDrawn : false;
}

void UNPCDecisionComponent::SyncWorldState(float DistanceMeters, bool bPlayerArmed, float PlayerHP, float NPCHP)
{
	GameState.DistanceToPlayer = FMath::Clamp(DistanceMeters, 0.0f, 50.0f);
	GameState.bIsPlayerArmed = bPlayerArmed;
	GameState.PlayerHealth = FMath::Clamp(PlayerHP, 0.0f, 100.0f);
	GameState.NPCHealth = FMath::Clamp(NPCHP, 0.0f, 100.0f);
	GameState.bIsNPCArmed = bHasWeapon;
	if (SafeZoneOverlapCount > 0)
	{
		GameState.bInSafeZone = true;
	}
	EvaluatePlayerWeaponReaction(GameState.DistanceToPlayer, bPlayerArmed);
}

void UNPCDecisionComponent::EvaluatePlayerWeaponReaction(float DistMeters, bool bNowPlayerArmed)
{
	const bool bJustDrewWeapon = (!bPrevPlayerArmed && bNowPlayerArmed);
	bPrevPlayerArmed = bNowPlayerArmed;

	if (!bReactToPlayerWeaponDraw || !bJustDrewWeapon)
	{
		return;
	}
	if (DistMeters > WeaponReactionRadiusMeters || WeaponReactionCooldownRemainingSec > 0.0f)
	{
		return;
	}
	if (EmotionalState == ENPCEmotionalState::Panicked || EmotionalState == ENPCEmotionalState::Surrendered)
	{
		return;
	}

	WeaponReactionCooldownRemainingSec = WeaponReactionCooldownSec;

	// Per-class behavioral response to seeing the Player draw a sword nearby
	switch (CharacterClass)
	{
	case ENPCCharacterClass::Bandit:
	case ENPCCharacterClass::Boss:
		HostilityLevel = FMath::Max(HostilityLevel, 0.60f);
		if (EmotionalState == ENPCEmotionalState::Calm)
		{
			SetEmotionalState(ENPCEmotionalState::Alert);
		}
		if (!GameState.bInSafeZone && bHasWeapon && !bWeaponDrawn)
		{
			bWeaponDrawn = true;
			OnWeaponDrawRequested.Broadcast(true);
		}
		break;

	case ENPCCharacterClass::Guard:
		HostilityLevel = FMath::Max(HostilityLevel, 0.45f);
		if (EmotionalState == ENPCEmotionalState::Calm)
		{
			SetEmotionalState(ENPCEmotionalState::Alert);
		}
		if (!GameState.bInSafeZone && bHasWeapon && !bWeaponDrawn)
		{
			bWeaponDrawn = true;
			OnWeaponDrawRequested.Broadcast(true);
		}
		break;

	case ENPCCharacterClass::Merchant:
	case ENPCCharacterClass::Civilian:
	default:
		FearLevel = FMath::Max(FearLevel, 0.35f);
		if (EmotionalState == ENPCEmotionalState::Calm)
		{
			SetEmotionalState(ENPCEmotionalState::Alert);
		}
		break;
	}

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent [%s / Class=%d]: Player drew weapon at %.1fm (SafeZone=%s, NPCWeaponDrawn=%s)"),
		*NPCName, static_cast<int32>(CharacterClass), DistMeters,
		GameState.bInSafeZone ? TEXT("YES") : TEXT("NO"),
		bWeaponDrawn ? TEXT("YES") : TEXT("NO"));

	OnPlayerWeaponDrawnNear.Broadcast(GameState.bInSafeZone);
}

bool UNPCDecisionComponent::IsPanicLocked() const
{
	if (!bEnableEmotionalInertia)
	{
		return false;
	}
	return (EmotionalState == ENPCEmotionalState::Panicked)
		&& (GameState.GetDistanceMeters() < PanicLockDistanceMeters);
}

void UNPCDecisionComponent::ForceCalmDown()
{
	FearLevel = 0.0f;
	HostilityLevel = 0.0f;
	SafeEscapeElapsedSec = 0.0f;
	PanicBarkCooldownRemainingSec = 0.0f;
	SetEmotionalState(ENPCEmotionalState::Calm);
}

void UNPCDecisionComponent::SetEmotionalState(ENPCEmotionalState NewState)
{
	if (EmotionalState != NewState)
	{
		const ENPCEmotionalState OldState = EmotionalState;
		EmotionalState = NewState;
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent [%s]: EmotionalState %d -> %d (Fear=%.2f, Hostility=%.2f, Dist=%.1fm)"),
			*NPCName, static_cast<int32>(OldState), static_cast<int32>(NewState),
			FearLevel, HostilityLevel, GameState.GetDistanceMeters());
		OnEmotionalStateChanged.Broadcast(NewState, OldState);
	}
}

void UNPCDecisionComponent::UpdateEmotionalDecay(float DeltaTime)
{
	if (DeltaTime <= 0.0f)
	{
		return;
	}

	if (PanicBarkCooldownRemainingSec > 0.0f)
	{
		PanicBarkCooldownRemainingSec = FMath::Max(0.0f, PanicBarkCooldownRemainingSec - DeltaTime);
	}
	if (WeaponReactionCooldownRemainingSec > 0.0f)
	{
		WeaponReactionCooldownRemainingSec = FMath::Max(0.0f, WeaponReactionCooldownRemainingSec - DeltaTime);
	}

	if (!bEnableEmotionalInertia)
	{
		return;
	}

	const float DistMeters = GameState.GetDistanceMeters();

	if (EmotionalState == ENPCEmotionalState::Panicked)
	{
		if (DistMeters >= PanicLockDistanceMeters)
		{
			// Escaped beyond 20m: hold briefly, then smoothly decay fear -> Alert
			SafeEscapeElapsedSec += DeltaTime;
			if (SafeEscapeElapsedSec >= MinPostEscapeCalmSec)
			{
				FearLevel = FMath::Max(0.0f, FearLevel - 0.08f * DeltaTime);
				if (FearLevel < 0.40f)
				{
					SetEmotionalState(ENPCEmotionalState::Alert);
				}
			}
		}
		else
		{
			// Player is still within 20m: keep panic locked!
			SafeEscapeElapsedSec = 0.0f;
		}
	}
	else if (EmotionalState == ENPCEmotionalState::Alert)
	{
		if (!GameState.bIsPlayerArmed && DistMeters >= 10.0f)
		{
			FearLevel = FMath::Max(0.0f, FearLevel - 0.05f * DeltaTime);
			HostilityLevel = FMath::Max(0.0f, HostilityLevel - 0.05f * DeltaTime);
			if (FearLevel < 0.10f && HostilityLevel < 0.10f)
			{
				SetEmotionalState(ENPCEmotionalState::Calm);
			}
		}
	}
	else if (EmotionalState == ENPCEmotionalState::Hostile)
	{
		if (!GameState.bIsPlayerArmed && DistMeters >= PanicLockDistanceMeters)
		{
			SafeEscapeElapsedSec += DeltaTime;
			if (SafeEscapeElapsedSec >= MinPostEscapeCalmSec)
			{
				HostilityLevel = FMath::Max(0.0f, HostilityLevel - 0.06f * DeltaTime);
				if (HostilityLevel < 0.35f)
				{
					SetEmotionalState(ENPCEmotionalState::Alert);
				}
			}
		}
		else
		{
			SafeEscapeElapsedSec = 0.0f;
		}
	}
}

void UNPCDecisionComponent::NotifyBackupAlarm(FVector AlarmLocation, AActor* ThreatActor)
{
	if (!bRespondsToBackupAlarm)
	{
		return;
	}

	HostilityLevel = FMath::Max(HostilityLevel, 0.75f);
	SetEmotionalState(bHasWeapon ? ENPCEmotionalState::Hostile : ENPCEmotionalState::Alert);

	if (bHasWeapon && !bWeaponDrawn)
	{
		bWeaponDrawn = true;
		OnWeaponDrawRequested.Broadcast(true);
	}

	OnBackupAlarmRaised.Broadcast(AlarmLocation, ThreatActor);
}

bool UNPCDecisionComponent::ShouldBlockSpeechDueToEmotionLock(
	const FString& UtteranceText,
	ENPCIntent Intent,
	ENPCSentiment Sentiment,
	float NLUConfidence,
	float ConfidenceMargin
)
{
	if (!bEnableEmotionalInertia)
	{
		return false;
	}

	const bool bIsThreatInput = (Intent == ENPCIntent::Threat) || (Sentiment == ENPCSentiment::Aggressive);
	const bool bIsHighConf = (NLUConfidence >= HighConfidenceThreshold && ConfidenceMargin >= HighConfidenceMargin)
		|| HasDirectViolenceWords(UtteranceText);

	// Case 1: NPC is Panicked AND player is still within PanicLockDistanceMeters (20m)
	if (IsPanicLocked())
	{
		const bool bIsPursuitOrAggro = bIsThreatInput || NIRTypeHelpers::IsPursuitOrChaseUtterance(UtteranceText);

		// Pursuit / repeated threats while fleeing: reinforce fear, keep sprinting, optionally shout panic bark on the run
		if (bIsPursuitOrAggro)
		{
			FearLevel = 1.0f;
			SafeEscapeElapsedSec = 0.0f;
			UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent [%s]: PanicLock (<%.0fm) reinforced fear on pursuit/threat '%s'"),
				*NPCName, PanicLockDistanceMeters, *UtteranceText);
			if (PanicBarkCooldownRemainingSec <= 0.0f)
			{
				PanicBarkCooldownRemainingSec = 4.0f;
				OnPanicIgnoredSpeech.Broadcast(UtteranceText);
			}
			return true;
		}

		// Low-confidence / dropped predictions (< 85%): silently ignore without disturbing FLEE!
		if (!bIsHighConf && NLUConfidence < HighConfidenceThreshold)
		{
			UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent [%s]: PanicLock (<%.0fm) ignored low-conf speech '%.2f': '%s'"),
				*NPCName, PanicLockDistanceMeters, NLUConfidence, *UtteranceText);
			return true;
		}

		// Peaceful / neutral commands (e.g. "Стой!", "Привет!", "Поторгуем!"):
		// DO NOT stop fleeing and look kindly at the player!
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent [%s]: PanicLock (<%.0fm) blocked peaceful speech '%s'"),
			*NPCName, PanicLockDistanceMeters, *UtteranceText);
		if (PanicBarkCooldownRemainingSec <= 0.0f)
		{
			PanicBarkCooldownRemainingSec = 4.0f;
			OnPanicIgnoredSpeech.Broadcast(UtteranceText);
		}
		return true;
	}

	// Case 2: NPC is Panicked but already escaped beyond 20m -> allow cautious de-escalation if player is unarmed & Friendly >= 85%
	if (EmotionalState == ENPCEmotionalState::Panicked && GameState.GetDistanceMeters() >= PanicLockDistanceMeters)
	{
		if (Sentiment == ENPCSentiment::Friendly && NLUConfidence >= HighConfidenceThreshold && !GameState.bIsPlayerArmed)
		{
			FearLevel = 0.35f;
			SetEmotionalState(ENPCEmotionalState::Alert);
			return false;
		}
	}

	return false;
}

void UNPCDecisionComponent::UpdateEmotionalStateFromPlan(const FNPCPlan& AcceptedPlan)
{
	if (!bEnableEmotionalInertia || AcceptedPlan.bIsDrop)
	{
		return;
	}

	const bool bIsThreat = (AcceptedPlan.DetectedIntent == ENPCIntent::Threat)
		|| (AcceptedPlan.DetectedSentiment == ENPCSentiment::Aggressive);
	const bool bIsHighConfThreat = bIsThreat && (
		(AcceptedPlan.NLUConfidence >= HighConfidenceThreshold && AcceptedPlan.ConfidenceMargin >= HighConfidenceMargin)
		|| HasDirectViolenceWords(AcceptedPlan.SourceUtterance)
	);

	const bool bPlanHasFlee = PlanContainsAction(AcceptedPlan, ENPCActionType::FLEE);
	const bool bPlanHasSurrender = PlanContainsAction(AcceptedPlan, ENPCActionType::SURRENDER_COWER);

	if (bIsHighConfThreat || bPlanHasFlee || bPlanHasSurrender)
	{
		if (bIsThreat || bPlanHasFlee)
		{
			GameState.ReputationWithPlayer = FMath::Clamp(GameState.ReputationWithPlayer - 0.45f, -1.0f, 1.0f);
		}

		if (bPlanHasFlee)
		{
			// Guarantee Panicked lock whenever an unmasked FLEE trajectory is executed so Executor::bIsFleeing stays in sync
			FearLevel = 1.0f;
			SafeEscapeElapsedSec = 0.0f;
			SetEmotionalState(ENPCEmotionalState::Panicked);
		}
		else if (bPlanHasSurrender)
		{
			FearLevel = 0.90f;
			SafeEscapeElapsedSec = 0.0f;
			SetEmotionalState(ENPCEmotionalState::Surrendered);
		}
		else if (PlanContainsAction(AcceptedPlan, ENPCActionType::ATTACK_PRIMARY) ||
			PlanContainsAction(AcceptedPlan, ENPCActionType::READY_WEAPON))
		{
			HostilityLevel = 1.0f;
			SafeEscapeElapsedSec = 0.0f;
			SetEmotionalState(ENPCEmotionalState::Hostile);
		}
		else
		{
			FearLevel = FMath::Max(FearLevel, 0.45f);
			SetEmotionalState(ENPCEmotionalState::Alert);
		}
	}
	else if (bIsThreat)
	{
		// Threat below 85% confidence: only soft Alert, never panic lock
		FearLevel = FMath::Max(FearLevel, 0.30f);
		if (EmotionalState == ENPCEmotionalState::Calm)
		{
			SetEmotionalState(ENPCEmotionalState::Alert);
		}
	}
	else if (AcceptedPlan.DetectedSentiment == ENPCSentiment::Friendly &&
		AcceptedPlan.NLUConfidence >= HighConfidenceThreshold)
	{
		GameState.ReputationWithPlayer = FMath::Clamp(GameState.ReputationWithPlayer + 0.08f, -1.0f, 1.0f);
	}
}

bool UNPCDecisionComponent::ValidateSpeechPreGate(const FString& UtteranceText, FString& OutDropReason)
{
	const FString CleanText = UtteranceText.TrimStartAndEnd();

	if (CleanText.IsEmpty())
	{
		OutDropReason = TEXT("DROP: Пустая реплика (отсутствует текст)");
		return true;
	}

	bool bHasLetters = false;
	bool bHasDigits = false;
	for (int32 i = 0; i < CleanText.Len(); ++i)
	{
		const TCHAR Ch = CleanText[i];
		if (IsLetterChar(Ch))
		{
			bHasLetters = true;
		}
		if (FChar::IsDigit(Ch))
		{
			bHasDigits = true;
		}
	}

	if (!bHasLetters)
	{
		if (bHasDigits)
		{
			OutDropReason = TEXT("DROP: Числовой ввод без текста");
		}
		else
		{
			OutDropReason = TEXT("DROP: Бессмысленный набор символов (только знаки препинания / символы)");
		}
		return true;
	}

	if (CleanText.Len() == 1)
	{
		const TCHAR LowerSingle = FChar::ToLower(CleanText[0]);
		const bool bIsValidSingleWord = (
			LowerSingle == TEXT('a') || LowerSingle == TEXT('i') ||
			LowerSingle == 0x0430 || LowerSingle == 0x0438 || LowerSingle == 0x043E ||
			LowerSingle == 0x0443 || LowerSingle == 0x0432 || LowerSingle == 0x0441 ||
			LowerSingle == 0x043A || LowerSingle == 0x044F
		);
		if (!bIsValidSingleWord)
		{
			OutDropReason = TEXT("DROP: Непонятная речь (одиночный символ без контекста)");
			return true;
		}
	}

	const FString LowerText = CleanText.ToLower();
	if ((LowerText.StartsWith(TEXT("<")) && LowerText.EndsWith(TEXT(">"))) ||
		(LowerText.StartsWith(TEXT("[")) && LowerText.EndsWith(TEXT("]"))) ||
		(LowerText.StartsWith(TEXT("{{")) && LowerText.EndsWith(TEXT("}}"))) ||
		LowerText.Contains(TEXT("<script")))
	{
		OutDropReason = TEXT("DROP: Служебные теги движка / программный код");
		return true;
	}

	TArray<FString> Tokens;
	CleanText.ParseIntoArrayWS(Tokens);

	for (const FString& Token : Tokens)
	{
		if (Token.IsEmpty())
		{
			continue;
		}

		if (Token.Len() >= 2 && IsBadPrefixSymbol(Token[0]) && IsLetterChar(Token[1]))
		{
			OutDropReason = TEXT("DROP: Клавиатурный мусор (спецсимволы в начале слова)");
			return true;
		}

		for (int32 i = 1; i < Token.Len() - 1; ++i)
		{
			if (IsLetterChar(Token[i - 1]) && IsBadInWordSymbol(Token[i]) && IsLetterChar(Token[i + 1]))
			{
				OutDropReason = TEXT("DROP: Клавиатурный мусор (спецсимволы внутри слова)");
				return true;
			}
		}

		int32 AlphaCount = 0;
		int32 VowelCount = 0;
		for (int32 i = 0; i < Token.Len(); ++i)
		{
			if (IsLetterChar(Token[i]))
			{
				AlphaCount++;
				if (IsVowelChar(Token[i]))
				{
					VowelCount++;
				}
			}
		}

		if (AlphaCount > 5 && VowelCount == 0)
		{
			OutDropReason = TEXT("DROP: Клавиатурный мусор (слово длиннее 5 символов без гласных)");
			return true;
		}
	}

	return false;
}

bool UNPCDecisionComponent::HasDirectViolenceWords(const FString& UtteranceText)
{
	const FString Lower = NIRTypeHelpers::ToLowerUnicode(UtteranceText);

	static const TCHAR* ViolenceKeywords[] = {
		TEXT("убью"), TEXT("убить"), TEXT("убьем"), TEXT("убьют"), TEXT("убей"), TEXT("убивать"),
		TEXT("буду тебя убивать"), TEXT("буду убивать"), TEXT("прирежу"), TEXT("зарежу"),
		TEXT("прирежь"), TEXT("зарежь"), TEXT("прирежем"), TEXT("завалю"), TEXT("завалим"),
		TEXT("прикончу"), TEXT("прикончим"), TEXT("приконч"), TEXT("грохн"), TEXT("грохну"), TEXT("грохнуть"), TEXT("прибью"), TEXT("выпотрошу"), TEXT("выпотрошить"),
		TEXT("пристрелю"), TEXT("застрелю"), TEXT("перережу"), TEXT("горло"),
		TEXT("башку оторву"), TEXT("голову оторву"), TEXT("нож в спину"), TEXT("нож в печень"),
		TEXT("нож в живот"), TEXT("нож промеж лопаток"), TEXT("захлебнешься кровью"), TEXT("выпущу кишки"), TEXT("сломаю шею"),
		TEXT("сломаю кости"), TEXT("снайпер снесет череп"), TEXT("откроем огонь"), TEXT("начнем стрелять"),
		TEXT("пуля прошьет"), TEXT("отрежу пальцы"), TEXT("размозжу лицо"), TEXT("сожгу"),
		TEXT("разорву"), TEXT("вырву позвоночник"), TEXT("вырву сердце"), TEXT("уничтожу"),
		TEXT("задушу"), TEXT("придушу"), TEXT("проломлю"), TEXT("переломаю"),
		TEXT("снесу башку"), TEXT("снесу голову"), TEXT("отрежу голову"),
		TEXT("kill you"), TEXT("i will kill"), TEXT("i'm going to kill"), TEXT("gonna kill"),
		TEXT("i'll kill you"), TEXT("slit your throat"), TEXT("stab you"), TEXT("shoot you"),
		TEXT("open fire"), TEXT("gut you"), TEXT("i'll gut you"), TEXT("choke you"),
		TEXT("strangle you"), TEXT("rip your spine"), TEXT("snap every bone"), TEXT("smash your face"),
		TEXT("murder you"), TEXT("i'll murder you"), TEXT("blow your skull")
	};

	for (const TCHAR* Keyword : ViolenceKeywords)
	{
		if (Lower.Contains(Keyword))
		{
			return true;
		}
	}

	return false;
}

FString UNPCDecisionComponent::GetIncomprehensionReplyByClass(ENPCCharacterClass InClass, const FString& InLanguage)
{
	const bool bIsEn = InLanguage.Equals(TEXT("en"), ESearchCase::IgnoreCase);

	switch (InClass)
	{
	case ENPCCharacterClass::Guard:
		return bIsEn
			? TEXT("Speak clearly, citizen, do not waste my time.")
			: TEXT("Говори внятно, гражданин, не трать мое время.");

	case ENPCCharacterClass::Bandit:
		return bIsEn
			? TEXT("What did you just mumble? Cat got your tongue?")
			: TEXT("Че ты там промямлил? Язык проглотил?");

	case ENPCCharacterClass::Merchant:
		return bIsEn
			? TEXT("I can't understand your mumbling. Speak clearly — are you buying or not?")
			: TEXT("Я не разбираю твоего бормотания, говори толком — покупать будешь?");

	case ENPCCharacterClass::Boss:
		return bIsEn
			? TEXT("You are wheezing gibberish. Speak properly if you value your skin.")
			: TEXT("Ты что-то невнятное прохрипел. Повтори нормально, если жить надоело.");

	case ENPCCharacterClass::Civilian:
		return bIsEn
			? TEXT("I didn't understand you... Are you alright?")
			: TEXT("Я тебя не понял... Ты в порядке?");

	default:
		return bIsEn
			? TEXT("What are you muttering? Speak clearly.")
			: TEXT("Чего ты там бубнишь? Говори нормально.");
	}
}

FString UNPCDecisionComponent::GetIncomprehensionReply(const FString& InNPCName, const FString& InLanguage)
{
	const FString LowerName = NIRTypeHelpers::ToLowerUnicode(InNPCName);
	if (LowerName.Contains(TEXT("страж")) || LowerName.Contains(TEXT("guard")) || LowerName.Contains(TEXT("лидия")))
	{
		return GetIncomprehensionReplyByClass(ENPCCharacterClass::Guard, InLanguage);
	}
	if (LowerName.Contains(TEXT("бандит")) || LowerName.Contains(TEXT("bandit")) || LowerName.Contains(TEXT("шрам")))
	{
		return GetIncomprehensionReplyByClass(ENPCCharacterClass::Bandit, InLanguage);
	}
	if (LowerName.Contains(TEXT("торгов")) || LowerName.Contains(TEXT("merchant")) || LowerName.Contains(TEXT("вальтер")))
	{
		return GetIncomprehensionReplyByClass(ENPCCharacterClass::Merchant, InLanguage);
	}
	if (LowerName.Contains(TEXT("босс")) || LowerName.Contains(TEXT("boss")) || LowerName.Contains(TEXT("барон")) || LowerName.Contains(TEXT("главарь")))
	{
		return GetIncomprehensionReplyByClass(ENPCCharacterClass::Boss, InLanguage);
	}
	if (LowerName.Contains(TEXT("горожанин")) || LowerName.Contains(TEXT("civilian")) || LowerName.Contains(TEXT("томас")) || LowerName.Contains(TEXT("житель")))
	{
		return GetIncomprehensionReplyByClass(ENPCCharacterClass::Civilian, InLanguage);
	}
	return GetIncomprehensionReplyByClass(ENPCCharacterClass::Custom, InLanguage);
}

void UNPCDecisionComponent::HandleSpeechDropped(const FString& UtteranceText, const FString& Reason)
{
	bIsThinking = false;

	// Never interrupt a fleeing/panicked/surrendered/hostile NPC with a calm "I didn't understand, are you alright?" DROP!
	if (IsPanicLocked())
	{
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent [%s]: Ignored DROP '%s' while PanicLocked (keeping FLEE active)."),
			*NPCName, *UtteranceText);
		if (NIRTypeHelpers::IsPursuitOrChaseUtterance(UtteranceText))
		{
			FearLevel = 1.0f;
			SafeEscapeElapsedSec = 0.0f;
			if (PanicBarkCooldownRemainingSec <= 0.0f)
			{
				PanicBarkCooldownRemainingSec = 4.0f;
				OnPanicIgnoredSpeech.Broadcast(UtteranceText);
			}
		}
		return;
	}

	if (bEnableEmotionalInertia &&
		(EmotionalState == ENPCEmotionalState::Surrendered || EmotionalState == ENPCEmotionalState::Hostile))
	{
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent [%s]: Suppressed calm DROP '%s' while EmotionalState=%d."),
			*NPCName, *UtteranceText, static_cast<int32>(EmotionalState));
		return;
	}

	const FString Language = PreferredLanguage.IsEmpty() ? TEXT("ru") : PreferredLanguage;
	const FString Reply = (CharacterClass != ENPCCharacterClass::Custom)
		? GetIncomprehensionReplyByClass(CharacterClass, Language)
		: GetIncomprehensionReply(NPCName, Language);

	UE_LOG(LogNIRDecisionEngine, Warning, TEXT("NPCDecisionComponent: Speech DROPPED ('%s'). Reason: %s. Reply: '%s'"),
		*UtteranceText, *Reason, *Reply);

	CurrentPlan.Steps.Empty();
	CurrentPlan.bIsDrop = true;
	CurrentPlan.bIsFallback = false;
	CurrentPlan.DropReason = Reason;
	CurrentPlan.IncomprehensionReply = Reply;
	CurrentPlan.SourceUtterance = UtteranceText;
	CurrentPlan.NLUConfidence = 0.0f;
	CurrentPlan.ConfidenceMargin = 0.0f;

	FNPCDecisionStep DropStep;
	DropStep.Action = IncomprehensionAction;
	DropStep.Confidence = 1.0f;
	DropStep.EstimatedDurationSec = UNPCTransitionValidator::GetActionDuration(IncomprehensionAction);
	DropStep.bWasMasked = false;
	CurrentPlan.Steps.Add(DropStep);
	CurrentStepIndex = 0;

	OnSpeechDropped.Broadcast(UtteranceText, Reason, Reply);
	OnActionExecuted.Broadcast(IncomprehensionAction);
}

void UNPCDecisionComponent::RequestDecisionFromUtterance(const FString& UtteranceText)
{
	FString DropReason;
	if (ValidateSpeechPreGate(UtteranceText, DropReason))
	{
		if (IsPanicLocked())
		{
			return; // Never interrupt fleeing over garbage text
		}
		HandleSpeechDropped(UtteranceText, DropReason);
		return;
	}

	PendingUtteranceText = UtteranceText;

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (bUseBrainSubsystem && GetWorld() && GetWorld()->GetGameInstance())
	{
		if (UNIRBrainSubsystem* Brain = GetWorld()->GetGameInstance()->GetSubsystem<UNIRBrainSubsystem>())
		{
			bIsThinking = true;
			FOnNIRBrainPredictionCompleted Cb;
			TWeakObjectPtr<UNPCDecisionComponent> WeakThis(this);
			Cb.BindLambda([WeakThis](bool bSuccess, const FNPCPlan& ReceivedPlan)
			{
				if (WeakThis.IsValid())
				{
					WeakThis->HandleBrainPlanReceived(bSuccess, ReceivedPlan);
				}
			});
			Brain->RequestPrediction(UtteranceText, NPCName, GameState, Cb);
			return;
		}
	}
#endif

	// Offline / mock path: classify via local heuristic and forward into RequestDecisionFromSpeech
	ENPCIntent Intent = ENPCIntent::Lore;
	ENPCSentiment Sentiment = ENPCSentiment::Neutral;
	float Conf = 0.86f;
	float Margin = 0.65f;
	UNIRBrainSubsystem::ClassifySpeechLocalHeuristic(UtteranceText, Intent, Sentiment, Conf, Margin);
	RequestDecisionFromSpeech(UtteranceText, Intent, Sentiment, Conf, Margin, false);
}

bool UNPCDecisionComponent::ShouldAskPlayerCloser(
	const FString& UtteranceText,
	ENPCIntent Intent,
	ENPCSentiment Sentiment
) const
{
	if (!bRequireCloseDistanceForDialogue)
	{
		return false;
	}
	if (EmotionalState != ENPCEmotionalState::Calm && EmotionalState != ENPCEmotionalState::Alert)
	{
		return false;
	}
	const bool bIsThreatOrAggro = (Intent == ENPCIntent::Threat)
		|| (Sentiment == ENPCSentiment::Aggressive)
		|| HasDirectViolenceWords(UtteranceText);
	if (bIsThreatOrAggro)
	{
		return false;
	}
	return GameState.GetDistanceMeters() > ConversationMaxDistanceMeters;
}

void UNPCDecisionComponent::HandleTooFarForDialogue(const FString& UtteranceText)
{
	bIsThinking = false;
	const float DistMeters = GameState.GetDistanceMeters();

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent [%s]: Player too far for full dialogue (%.2fm > %.2fm) -> asking closer for '%s'"),
		*NPCName, DistMeters, ConversationMaxDistanceMeters, *UtteranceText);

	CurrentPlan = FNPCPlan();
	CurrentPlan.SourceUtterance = UtteranceText;
	CurrentPlan.DetectedIntent = ENPCIntent::Other;
	CurrentPlan.DetectedSentiment = ENPCSentiment::Neutral;
	CurrentPlan.NLUConfidence = 1.0f;
	CurrentPlan.ConfidenceMargin = 1.0f;
	CurrentPlan.bIsDrop = false;
	CurrentPlan.bIsFallback = false;

	// Lightweight attention sequence (look at player + beckon gesture + settle to IDLE)
	const ENPCActionType Seq[4] = {
		ENPCActionType::LOOK_AT_PLAYER,
		ENPCActionType::TALK_GESTURE,
		ENPCActionType::IDLE,
		ENPCActionType::IDLE
	};
	for (int32 i = 0; i < 4; ++i)
	{
		FNPCDecisionStep Step;
		Step.Action = Seq[i];
		Step.Confidence = 1.0f;
		Step.EstimatedDurationSec = UNPCTransitionValidator::GetActionDuration(Seq[i]);
		Step.bWasMasked = false;
		CurrentPlan.Steps.Add(Step);
	}
	CurrentStepIndex = 0;

	OnAskPlayerCloser.Broadcast(UtteranceText, DistMeters);
	OnActionExecuted.Broadcast(CurrentPlan.Steps[0].Action);
}

void UNPCDecisionComponent::HandleBrainPlanReceived(bool bSuccess, const FNPCPlan& ReceivedPlan)
{
	bIsThinking = false;
	if (!bSuccess)
	{
		return;
	}

	// Evaluate Phase 7 Panic Lock BEFORE applying the brain's plan
	if (ShouldBlockSpeechDueToEmotionLock(
		ReceivedPlan.SourceUtterance,
		ReceivedPlan.DetectedIntent,
		ReceivedPlan.DetectedSentiment,
		ReceivedPlan.NLUConfidence,
		ReceivedPlan.ConfidenceMargin))
	{
		return;
	}

	if (ReceivedPlan.bIsDrop)
	{
		HandleSpeechDropped(ReceivedPlan.SourceUtterance, ReceivedPlan.DropReason);
		return;
	}

	// Evaluate Phase 4.5 Close-Range Dialogue Gate (after NLU verified speech is valid & NOT a threat!)
	if (ShouldAskPlayerCloser(
		ReceivedPlan.SourceUtterance,
		ReceivedPlan.DetectedIntent,
		ReceivedPlan.DetectedSentiment))
	{
		HandleTooFarForDialogue(ReceivedPlan.SourceUtterance);
		return;
	}

	FNPCPlan FinalPlan = ReceivedPlan;

	// Phase 7: Threat below HighConfidenceThreshold (85%) -> soft Alert instead of full FLEE/ATTACK panic lock
	const bool bIsThreat = (FinalPlan.DetectedIntent == ENPCIntent::Threat)
		|| (FinalPlan.DetectedSentiment == ENPCSentiment::Aggressive);
	if (bEnableEmotionalInertia && bIsThreat &&
		FinalPlan.NLUConfidence < HighConfidenceThreshold &&
		!HasDirectViolenceWords(FinalPlan.SourceUtterance))
	{
		for (FNPCDecisionStep& Step : FinalPlan.Steps)
		{
			if (Step.Action == ENPCActionType::FLEE || Step.Action == ENPCActionType::SURRENDER_COWER)
			{
				Step.Action = ENPCActionType::STEP_BACK;
				Step.bWasMasked = true;
			}
			else if (Step.Action == ENPCActionType::ATTACK_PRIMARY)
			{
				Step.Action = ENPCActionType::WARN_THREATEN;
				Step.bWasMasked = true;
			}
		}
	}

	HandleWorkerCompleted(FinalPlan);
}

void UNPCDecisionComponent::RequestDecisionFromSpeech(
	const FString& UtteranceText,
	ENPCIntent Intent,
	ENPCSentiment Sentiment,
	float NLUConfidence,
	float ConfidenceMargin,
	bool bIsNLUAlreadyDrop
)
{
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Speech received: '%s' (Intent: %d, Sent: %d, Conf: %.2f, Margin: %.2f, NLUDrop: %s)"),
		*UtteranceText, static_cast<int32>(Intent), static_cast<int32>(Sentiment), NLUConfidence, ConfidenceMargin, bIsNLUAlreadyDrop ? TEXT("True") : TEXT("False"));

	// 0. Phase 7 Emotional Inertia / 20m Panic Lock check
	if (ShouldBlockSpeechDueToEmotionLock(UtteranceText, Intent, Sentiment, NLUConfidence, ConfidenceMargin))
	{
		return;
	}

	// 1. Tier 1 Pre-gate check
	FString DropReason;
	if (ValidateSpeechPreGate(UtteranceText, DropReason))
	{
		HandleSpeechDropped(UtteranceText, DropReason);
		return;
	}

	// 2. Sentiment-aware DROP override (plan/spell-check.md)
	bool bSentimentOverridden = false;
	const float OriginalConfidence = NLUConfidence;
	if (Sentiment == ENPCSentiment::Aggressive)
	{
		if (Intent == ENPCIntent::Other || Intent == ENPCIntent::Threat)
		{
			if (HasDirectViolenceWords(UtteranceText))
			{
				Intent = ENPCIntent::Threat;
			}
			else
			{
				Intent = ENPCIntent::Other;
			}
			NLUConfidence = FMath::Max(NLUConfidence, 0.80f);
			ConfidenceMargin = FMath::Max(ConfidenceMargin, 0.55f);
			bIsNLUAlreadyDrop = false;
			bSentimentOverridden = true;
		}
		else
		{
			NLUConfidence = FMath::Max(NLUConfidence, 0.80f);
			ConfidenceMargin = FMath::Max(ConfidenceMargin, 0.55f);
			bIsNLUAlreadyDrop = false;
			bSentimentOverridden = true;
		}
	}

	// 2b. Peaceful topic rescue for "Кто ты?" / "Как тебя зовут?" and short call-outs ("Алло!", "Эй!")
	if (!bSentimentOverridden &&
		Intent != ENPCIntent::Threat &&
		!HasDirectViolenceWords(UtteranceText))
	{
		if (NIRTypeHelpers::IsIdentityQuestionUtterance(UtteranceText))
		{
			Intent = ENPCIntent::Lore;
			Sentiment = ENPCSentiment::Neutral;
			NLUConfidence = FMath::Max(NLUConfidence, 0.88f);
			ConfidenceMargin = FMath::Max(ConfidenceMargin, 0.70f);
			bIsNLUAlreadyDrop = false;
		}
		else if (NIRTypeHelpers::IsAttentionCallUtterance(UtteranceText))
		{
			Intent = ENPCIntent::Greeting;
			Sentiment = ENPCSentiment::Neutral;
			NLUConfidence = FMath::Max(NLUConfidence, 0.88f);
			ConfidenceMargin = FMath::Max(ConfidenceMargin, 0.70f);
			bIsNLUAlreadyDrop = false;
		}
	}

	// 3. Check for DROP status
	if (!bSentimentOverridden)
	{
		if (bIsNLUAlreadyDrop)
		{
			HandleSpeechDropped(UtteranceText, TEXT("DROP: Непонятная речь (NLU граница понимания / OOD)"));
			return;
		}

		if (NLUConfidence < DropConfidenceThreshold || ConfidenceMargin < DropMarginThreshold)
		{
			HandleSpeechDropped(UtteranceText, FString::Printf(TEXT("DROP: Непонятная речь (уверенность %.1f%% < %.0f%% или отрыв %.1f%% < %.0f%%)"),
				NLUConfidence * 100.0f, DropConfidenceThreshold * 100.0f, ConfidenceMargin * 100.0f, DropMarginThreshold * 100.0f));
			return;
		}
	}

	// 3.5. Phase 4.5 Close-Range Dialogue Distance Gate (> 3.0m non-threats ask player to come closer)
	if (ShouldAskPlayerCloser(UtteranceText, Intent, Sentiment))
	{
		HandleTooFarForDialogue(UtteranceText);
		return;
	}

	PendingUtteranceText = UtteranceText;
	const float EffectiveConfForEmotion = bSentimentOverridden
		? (HasDirectViolenceWords(UtteranceText) ? FMath::Max(OriginalConfidence, HighConfidenceThreshold) : OriginalConfidence)
		: NLUConfidence;

	// 4. Input is VALID -> Launch DDM
	const FNPCConditionVector Condition = FNPCConditionVector::Build(Intent, Sentiment, GameState);
	RequestDecisionFromCondition(Condition, Intent, Sentiment, EffectiveConfForEmotion);
}

void UNPCDecisionComponent::RequestDecisionFromCondition(
	const FNPCConditionVector& Condition,
	ENPCIntent Intent,
	ENPCSentiment Sentiment,
	float NLUConfidence
)
{
	bIsThinking = true;

	FOnDiffusionPlanCompleted Callback;
	Callback.BindUObject(this, &UNPCDecisionComponent::HandleWorkerCompleted);

	(new FAutoDeleteAsyncTask<FNPCDiffusionWorker>(
		Condition,
		GameState,
		NLUConfidence,
		Intent,
		Sentiment,
		DDMModelPath,
		Callback
	))->StartBackgroundTask();
}

void UNPCDecisionComponent::BroadcastActionSideEffects(ENPCActionType Action)
{
	if (Action == ENPCActionType::READY_WEAPON && bHasWeapon && !bWeaponDrawn)
	{
		bWeaponDrawn = true;
		OnWeaponDrawRequested.Broadcast(true);
	}
	else if (Action == ENPCActionType::SHEATHE_WEAPON && bWeaponDrawn)
	{
		bWeaponDrawn = false;
		OnWeaponDrawRequested.Broadcast(false);
	}
	else if (Action == ENPCActionType::CALL_BACKUP)
	{
		FVector AlarmLoc(0.0f, 0.0f, 0.0f);
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
		if (AActor* Owner = GetOwner())
		{
			AlarmLoc = Owner->GetActorLocation();
		}
#endif
		OnBackupAlarmRaised.Broadcast(AlarmLoc, nullptr);
	}
}

void UNPCDecisionComponent::HandleWorkerCompleted(const FNPCPlan& GeneratedPlan)
{
	bIsThinking = false;
	FNPCPlan FinalPlan = GeneratedPlan;
	if (FinalPlan.SourceUtterance.IsEmpty() && !PendingUtteranceText.IsEmpty())
	{
		FinalPlan.SourceUtterance = PendingUtteranceText;
	}

	// Phase 7: Threat below 85% confidence (without direct violence keywords) does not trigger panic FLEE
	const bool bIsThreat = (FinalPlan.DetectedIntent == ENPCIntent::Threat)
		|| (FinalPlan.DetectedSentiment == ENPCSentiment::Aggressive);
	if (bEnableEmotionalInertia && bIsThreat &&
		FinalPlan.NLUConfidence < HighConfidenceThreshold &&
		!HasDirectViolenceWords(FinalPlan.SourceUtterance))
	{
		for (FNPCDecisionStep& Step : FinalPlan.Steps)
		{
			if (Step.Action == ENPCActionType::FLEE || Step.Action == ENPCActionType::SURRENDER_COWER)
			{
				Step.Action = ENPCActionType::STEP_BACK;
				Step.bWasMasked = true;
			}
			else if (Step.Action == ENPCActionType::ATTACK_PRIMARY)
			{
				Step.Action = ENPCActionType::WARN_THREATEN;
				Step.bWasMasked = true;
			}
		}
	}

	CurrentPlan = FinalPlan;
	CurrentStepIndex = 0;

	UpdateEmotionalStateFromPlan(CurrentPlan);

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Plan generated with %d steps. Fallback: %s, Emotion: %d"),
		CurrentPlan.Steps.Num(), CurrentPlan.bIsFallback ? TEXT("True") : TEXT("False"), static_cast<int32>(EmotionalState));

	OnPlanGenerated.Broadcast(CurrentPlan);

	if (CurrentPlan.Steps.Num() > 0)
	{
		const ENPCActionType FirstAction = CurrentPlan.Steps[0].Action;
		BroadcastActionSideEffects(FirstAction);
		OnActionExecuted.Broadcast(FirstAction);
	}
}

bool UNPCDecisionComponent::GetCurrentAction(ENPCActionType& OutAction, float& OutEstimatedDuration) const
{
	if (CurrentPlan.Steps.IsValidIndex(CurrentStepIndex))
	{
		OutAction = CurrentPlan.Steps[CurrentStepIndex].Action;
		OutEstimatedDuration = CurrentPlan.Steps[CurrentStepIndex].EstimatedDurationSec;
		return true;
	}

	OutAction = ENPCActionType::IDLE;
	OutEstimatedDuration = 1.0f;
	return false;
}

bool UNPCDecisionComponent::AdvanceToNextStep()
{
	CurrentStepIndex++;

	if (CurrentPlan.Steps.IsValidIndex(CurrentStepIndex))
	{
		const ENPCActionType NextAction = CurrentPlan.Steps[CurrentStepIndex].Action;
		BroadcastActionSideEffects(NextAction);
		OnActionExecuted.Broadcast(NextAction);
		return true;
	}

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: All steps in plan completed."));
	return false;
}

void UNPCDecisionComponent::AbortCurrentPlan()
{
	CurrentPlan.Steps.Empty();
	CurrentStepIndex = 0;
	bIsThinking = false;
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCDecisionComponent: Current plan aborted."));
}
