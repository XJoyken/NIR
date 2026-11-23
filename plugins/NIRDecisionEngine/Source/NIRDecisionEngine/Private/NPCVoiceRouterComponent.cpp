// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCVoiceRouterComponent.h"
#include "NPCDecisionComponent.h"
#include "NPCDialogueTypes.h"
#include "NPCVoiceCaptureComponent.h"
#include "NIRDecisionEngineModule.h"

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/Pawn.h"
#include "GameFramework/PlayerController.h"
#include "Camera/PlayerCameraManager.h"
#include "CollisionQueryParams.h"
#endif

UNPCVoiceRouterComponent::UNPCVoiceRouterComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	WhisperRadiusMeters = 4.0f;
	NormalRadiusMeters = 8.0f;
	ShoutRadiusMeters = 15.0f;
	WhisperRMSThreshold = 0.016f;
	ShoutRMSThreshold = 0.065f;
	WallOcclusionMultiplier = 0.35f;
	AddressingConeHalfAngleDeg = 30.0f;
	BackFacingMaxDistanceMeters = 8.0f;
	FocusUpdateIntervalSec = 0.15f;
	VoiceCaptureComponent = nullptr;
	FocusedNPC = nullptr;
	FocusedNPCDistanceMeters = 0.0f;
}

void UNPCVoiceRouterComponent::BeginPlay()
{
	Super::BeginPlay();

	if (VoiceCaptureComponent == nullptr && GetOwner() != nullptr)
	{
		VoiceCaptureComponent = GetOwner()->FindComponentByClass<UNPCVoiceCaptureComponent>();
	}

	if (VoiceCaptureComponent != nullptr)
	{
		// When router is present on the Player, disable direct 1-to-1 auto-forwarding on VoiceCapture
		VoiceCaptureComponent->bAutoForwardToDecision = false;

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
		VoiceCaptureComponent->OnVoiceTranscribed.AddDynamic(this, &UNPCVoiceRouterComponent::HandlePlayerVoiceTranscribed);
#endif
	}
}

void UNPCVoiceRouterComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

	RouterClockSec += DeltaTime;
	FocusTimerAccum += DeltaTime;
	if (FocusTimerAccum >= FocusUpdateIntervalSec)
	{
		FocusTimerAccum = 0.0f;
		RefreshFocusTarget();
	}
}

float UNPCVoiceRouterComponent::ComputeEffectiveHearingRadiusMeters(
	float SpeechRMS,
	bool bBlockedByWall,
	float InWhisperRadius,
	float InNormalRadius,
	float InShoutRadius,
	float InWhisperRMS,
	float InShoutRMS,
	float InWallMultiplier
)
{
	float BaseRadius = InNormalRadius;
	if (SpeechRMS < InWhisperRMS)
	{
		BaseRadius = InWhisperRadius;
	}
	else if (SpeechRMS >= InShoutRMS)
	{
		BaseRadius = InShoutRadius;
	}

	return bBlockedByWall ? (BaseRadius * FMath::Clamp(InWallMultiplier, 0.0f, 1.0f)) : BaseRadius;
}

bool UNPCVoiceRouterComponent::EvaluateAddressingCandidate(
	FVector PlayerBodyLoc,
	FVector PlayerCamLoc,
	FVector PlayerCamFwd,
	FVector NPCLoc,
	FVector NPCFwd,
	float EffectiveHearingRadiusMeters,
	bool bIsShout,
	float ConeHalfAngleDeg,
	float BackFacingMaxMeters,
	bool bIsRecentPartner,
	bool bMatchesClassKeyword,
	float& OutScore,
	float& OutDistanceMeters
)
{
	OutScore = -1.0f;

	// Measure physical hearing distance from Player character body (NOT third-person camera 3-4m behind!)
	const FVector BodyToNPC = NPCLoc - PlayerBodyLoc;
	const float DistUU = BodyToNPC.Size();
	OutDistanceMeters = DistUU / 100.0f;

	if (EffectiveHearingRadiusMeters <= 0.01f || OutDistanceMeters > EffectiveHearingRadiusMeters)
	{
		return false;
	}

	// 1. Player addressing cone (default 60° full cone -> ±30° half-angle)
	// Evaluate horizontal/3D view alignment from camera direction (falls back gracefully when close)
	const FVector CamToNPC = (NPCLoc - PlayerCamLoc).GetSafeNormal();
	const FVector BodyDirToNPC = BodyToNPC.GetSafeNormal();
	const FVector CamFwdNorm = PlayerCamFwd.GetSafeNormal();
	const float CosHalfAngle = FMath::Cos(FMath::DegreesToRadians(ConeHalfAngleDeg));
	const float CamDot = FVector::DotProduct(CamFwdNorm, CamToNPC);
	const float BodyDot = FVector::DotProduct(CamFwdNorm, BodyDirToNPC);
	const float PlayerDot = FMath::Max(CamDot, BodyDot);

	if (PlayerDot < CosHalfAngle)
	{
		return false;
	}

	// 2. Hybrid NPC facing rule: if NPC faces away from player, only hear within BackFacingMaxMeters (4m) or on shout
	const FVector DirNPCToPlayer2D = (PlayerBodyLoc - NPCLoc).GetSafeNormal2D();
	const FVector NPCFwd2D = NPCFwd.GetSafeNormal2D();
	const float NPCDot = FVector::DotProduct(NPCFwd2D, DirNPCToPlayer2D);
	const bool bNPCFacesAway = (NPCDot < 0.0f);

	if (bNPCFacesAway && !bIsShout && OutDistanceMeters > BackFacingMaxMeters)
	{
		return false;
	}

	// 3. Disambiguation score
	const float AngleDenom = FMath::Max(0.001f, 1.0f - CosHalfAngle);
	const float AngleAlignment = FMath::Clamp((PlayerDot - CosHalfAngle) / AngleDenom, 0.0f, 1.0f);
	const float DistFactor = FMath::Clamp(1.0f - (OutDistanceMeters / EffectiveHearingRadiusMeters), 0.0f, 1.0f);
	const float RecentBonus = bIsRecentPartner ? 0.15f : 0.0f;
	const float KeywordBonus = bMatchesClassKeyword ? 0.50f : 0.0f;

	OutScore = 0.55f * AngleAlignment + 0.30f * DistFactor + RecentBonus + KeywordBonus;
	return true;
}

bool UNPCVoiceRouterComponent::UtteranceMentionsCharacterClass(const FString& UtteranceText, ENPCCharacterClass CharClass)
{
	if (UtteranceText.IsEmpty())
	{
		return false;
	}
	const FString Lower = NIRTypeHelpers::ToLowerUnicode(UtteranceText);

	switch (CharClass)
	{
	case ENPCCharacterClass::Guard:
		return Lower.Contains(TEXT("страж")) || Lower.Contains(TEXT("служив")) || Lower.Contains(TEXT("guard"));
	case ENPCCharacterClass::Merchant:
		return Lower.Contains(TEXT("торгов")) || Lower.Contains(TEXT("купец")) || Lower.Contains(TEXT("лавочн")) || Lower.Contains(TEXT("merchant"));
	case ENPCCharacterClass::Bandit:
		return Lower.Contains(TEXT("бандит")) || Lower.Contains(TEXT("разбой")) || Lower.Contains(TEXT("bandit"));
	case ENPCCharacterClass::Boss:
		return Lower.Contains(TEXT("барон")) || Lower.Contains(TEXT("главар")) || Lower.Contains(TEXT("босс")) || Lower.Contains(TEXT("boss"));
	case ENPCCharacterClass::Civilian:
		return Lower.Contains(TEXT("горожанин")) || Lower.Contains(TEXT("житель")) || Lower.Contains(TEXT("гражданин")) || Lower.Contains(TEXT("civilian"));
	default:
		return false;
	}
}

UNPCDecisionComponent* UNPCVoiceRouterComponent::FindBestNPCInternal(
	const FString& OptionalUtterance,
	float SpeechRMS,
	float& OutBestDistMeters
) const
{
	OutBestDistMeters = 0.0f;

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	UWorld* World = GetWorld();
	AActor* Owner = GetOwner();
	if (!World || !Owner)
	{
		return nullptr;
	}

	// Determine player body (mouth/ears) AND camera (visual cone)
	const FVector PlayerBodyLoc = Owner->GetActorLocation() + FVector(0.0f, 0.0f, 64.0f);
	FVector CamLoc = PlayerBodyLoc;
	FVector CamFwd = Owner->GetActorForwardVector();

	if (APawn* Pawn = Cast<APawn>(Owner))
	{
		if (APlayerController* PC = Cast<APlayerController>(Pawn->GetController()))
		{
			if (PC->PlayerCameraManager)
			{
				CamLoc = PC->PlayerCameraManager->GetCameraLocation();
				CamFwd = PC->PlayerCameraManager->GetCameraRotation().Vector();
			}
		}
	}

	const bool bIsShout = (SpeechRMS >= ShoutRMSThreshold);
	const float MaxPossibleRadiusUU = ShoutRadiusMeters * 100.0f;
	const bool bLogDiagnostics = !OptionalUtterance.IsEmpty();

	UNPCDecisionComponent* BestNPC = nullptr;
	float BestScore = -1.0f;

	for (TActorIterator<AActor> It(World); It; ++It)
	{
		AActor* Actor = *It;
		if (!Actor || Actor == Owner)
		{
			continue;
		}

		UNPCDecisionComponent* DecisionComp = Actor->FindComponentByClass<UNPCDecisionComponent>();
		if (!DecisionComp)
		{
			continue;
		}

		const FVector NPCLoc = Actor->GetActorLocation() + FVector(0.0f, 0.0f, 50.0f);
		const float BodyDistMeters = FVector::Dist(PlayerBodyLoc, NPCLoc) / 100.0f;
		if (BodyDistMeters * 100.0f > MaxPossibleRadiusUU)
		{
			if (bLogDiagnostics && BodyDistMeters < 25.0f)
			{
				UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCVoiceRouter [Skip %s]: dist=%.1fm > maxShoutRadius=%.1fm"),
					*DecisionComp->NPCName, BodyDistMeters, ShoutRadiusMeters);
			}
			continue;
		}

		// Wall occlusion check via Visibility LineTrace from PlayerBodyLoc (not behind third-person camera!)
		FHitResult Hit;
		FCollisionQueryParams Params(SCENE_QUERY_STAT(NIRVoiceOcclusion), false, Owner);
		Params.AddIgnoredActor(Actor);
		const bool bBlockedByWall = World->LineTraceSingleByChannel(Hit, PlayerBodyLoc, NPCLoc, ECC_Visibility, Params);

		const float EffectiveRadius = ComputeEffectiveHearingRadiusMeters(
			SpeechRMS,
			bBlockedByWall,
			WhisperRadiusMeters,
			NormalRadiusMeters,
			ShoutRadiusMeters,
			WhisperRMSThreshold,
			ShoutRMSThreshold,
			WallOcclusionMultiplier
		);

		const bool bIsRecent = (DecisionComp == LastConversationNPC) && ((RouterClockSec - LastConversationTimeSec) <= 10.0f);
		bool bKeywordMatch = UtteranceMentionsCharacterClass(OptionalUtterance, DecisionComp->CharacterClass);
		if (!bKeywordMatch && !OptionalUtterance.IsEmpty() && DecisionComp->ArchetypeData)
		{
			const FString LowerUtt = NIRTypeHelpers::ToLowerUnicode(OptionalUtterance);
			for (const FString& Kw : DecisionComp->ArchetypeData->AddressKeywords)
			{
				if (!Kw.IsEmpty() && LowerUtt.Contains(NIRTypeHelpers::ToLowerUnicode(Kw)))
				{
					bKeywordMatch = true;
					break;
				}
			}
		}

		float CandidateScore = -1.0f;
		float CandidateDistM = 0.0f;
		if (EvaluateAddressingCandidate(
			PlayerBodyLoc,
			CamLoc,
			CamFwd,
			NPCLoc,
			Actor->GetActorForwardVector(),
			EffectiveRadius,
			bIsShout,
			AddressingConeHalfAngleDeg,
			BackFacingMaxDistanceMeters,
			bIsRecent,
			bKeywordMatch,
			CandidateScore,
			CandidateDistM))
		{
			if (CandidateScore > BestScore)
			{
				BestScore = CandidateScore;
				BestNPC = DecisionComp;
				OutBestDistMeters = CandidateDistM;
			}
		}
		else if (bLogDiagnostics)
		{
			const float CamDot = FVector::DotProduct(CamFwd.GetSafeNormal(), (NPCLoc - CamLoc).GetSafeNormal());
			const float BodyDot = FVector::DotProduct(CamFwd.GetSafeNormal(), (NPCLoc - PlayerBodyLoc).GetSafeNormal());
			const float AngleDeg = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(FMath::Max(CamDot, BodyDot), -1.0f, 1.0f)));
			const float NPCDot = FVector::DotProduct(Actor->GetActorForwardVector().GetSafeNormal2D(), (PlayerBodyLoc - NPCLoc).GetSafeNormal2D());

			const TCHAR* RejectWhy = TEXT("unknown");
			if (BodyDistMeters > EffectiveRadius)
			{
				RejectWhy = TEXT("too_far");
			}
			else if (AngleDeg > AddressingConeHalfAngleDeg)
			{
				RejectWhy = TEXT("outside_60deg_cone");
			}
			else if (NPCDot < 0.0f && !bIsShout && BodyDistMeters > BackFacingMaxDistanceMeters)
			{
				RejectWhy = TEXT("npc_facing_away");
			}

			UE_LOG(LogNIRDecisionEngine, Log,
				TEXT("NPCVoiceRouter [Reject %s | reason=%s]: dist=%.2fm (effRad=%.2fm), angle=%.1f deg (max=%.1f), npcFacingDot=%.2f (backMax=%.1fm), wall=%s"),
				*DecisionComp->NPCName, RejectWhy, BodyDistMeters, EffectiveRadius, AngleDeg, AddressingConeHalfAngleDeg,
				NPCDot, BackFacingMaxDistanceMeters, bBlockedByWall ? TEXT("YES") : TEXT("NO"));
		}
	}

	return BestNPC;
#else
	return nullptr;
#endif
}

void UNPCVoiceRouterComponent::RefreshFocusTarget()
{
	float DistMeters = 0.0f;
	// Preview focus using normal conversational RMS (0.08f)
	UNPCDecisionComponent* NewFocus = FindBestNPCInternal(FString(), 0.08f, DistMeters);

	if (NewFocus != FocusedNPC || FMath::Abs(DistMeters - FocusedNPCDistanceMeters) > 0.25f)
	{
		FocusedNPC = NewFocus;
		FocusedNPCDistanceMeters = DistMeters;
		OnFocusedNPCChanged.Broadcast(FocusedNPC, FocusedNPCDistanceMeters);
	}
}

UNPCDecisionComponent* UNPCVoiceRouterComponent::RouteSpeechToBestNPC(const FString& RecognizedText, float SpeechRMS)
{
	if (RecognizedText.IsEmpty())
	{
		return nullptr;
	}

	float BestDistMeters = 0.0f;
	UNPCDecisionComponent* TargetNPC = FindBestNPCInternal(RecognizedText, SpeechRMS, BestDistMeters);

	if (TargetNPC != nullptr)
	{
		LastConversationNPC = TargetNPC;
		LastConversationTimeSec = RouterClockSec;
		// Keep target NPC distance strictly up-to-date for both 3m dialogue gate and 20m panic lock
		TargetNPC->GameState.DistanceToPlayer = FMath::Clamp(BestDistMeters, 0.0f, 50.0f);

		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCVoiceRouter: Routed '%s' (RMS=%.3f) -> [%s] at %.1fm"),
			*RecognizedText, SpeechRMS, *TargetNPC->NPCName, BestDistMeters);

		OnVoiceRoutedToNPC.Broadcast(TargetNPC, RecognizedText);
		TargetNPC->RequestDecisionFromUtterance(RecognizedText);
		return TargetNPC;
	}

	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCVoiceRouter: No NPC in 60-deg cone / hearing range for '%s' (RMS=%.3f)"),
		*RecognizedText, SpeechRMS);
	OnVoiceNoTargetFound.Broadcast(RecognizedText);
	return nullptr;
}

void UNPCVoiceRouterComponent::HandlePlayerVoiceTranscribed(const FString& RecognizedText)
{
	const float RMS = VoiceCaptureComponent ? VoiceCaptureComponent->LastSpeechRMS : 0.08f;
	RouteSpeechToBestNPC(RecognizedText, RMS);
}
