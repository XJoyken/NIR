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
	CloseProximityRadiusMeters = 3.5f;
	CloseProximityHalfAngleDeg = 75.0f;
	MaxVerticalDeltaMeters = 4.0f;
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
	return EvaluateAddressingCandidateWithBodyFacing(
		PlayerBodyLoc,
		PlayerCamFwd,
		PlayerCamLoc,
		PlayerCamFwd,
		NPCLoc,
		NPCFwd,
		EffectiveHearingRadiusMeters,
		bIsShout,
		ConeHalfAngleDeg,
		3.5f,
		75.0f,
		4.0f,
		BackFacingMaxMeters,
		bIsRecentPartner,
		bMatchesClassKeyword,
		OutScore,
		OutDistanceMeters
	);
}

bool UNPCVoiceRouterComponent::EvaluateAddressingCandidateWithBodyFacing(
	FVector PlayerBodyLoc,
	FVector PlayerBodyFwd,
	FVector PlayerCamLoc,
	FVector PlayerCamFwd,
	FVector NPCLoc,
	FVector NPCFwd,
	float EffectiveHearingRadiusMeters,
	bool bIsShout,
	float ConeHalfAngleDeg,
	float CloseProximityRadiusM,
	float CloseProximityHalfAngle,
	float MaxVerticalDeltaM,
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

	// Vertical floor gate (prevents talking through ceilings/floors while keeping 2D yaw cone pitch-independent!)
	const float VerticalDeltaMeters = FMath::Abs(NPCLoc.Z - PlayerBodyLoc.Z) / 100.0f;
	if (MaxVerticalDeltaM > 0.0f && VerticalDeltaMeters > MaxVerticalDeltaM)
	{
		return false;
	}

	// 1. Horizontal (2D XY) addressing cone — immune to downward 3rd-person camera pitch!
	// Evaluates BOTH camera yaw AND player character body facing so close 3rd-person framing always works naturally.
	const FVector CamToNPC2D = (NPCLoc - PlayerCamLoc).GetSafeNormal2D();
	const FVector BodyDirToNPC2D = BodyToNPC.GetSafeNormal2D();
	const FVector CamFwd2D = PlayerCamFwd.GetSafeNormal2D();
	const FVector BodyFwd2D = PlayerBodyFwd.GetSafeNormal2D();

	const float CamDot2D = (CamFwd2D.Size2D() > 1e-4f && CamToNPC2D.Size2D() > 1e-4f)
		? FVector::DotProduct(CamFwd2D, CamToNPC2D) : 1.0f;
	const float CamBodyDot2D = (CamFwd2D.Size2D() > 1e-4f && BodyDirToNPC2D.Size2D() > 1e-4f)
		? FVector::DotProduct(CamFwd2D, BodyDirToNPC2D) : 1.0f;
	const float CharFaceDot2D = (BodyFwd2D.Size2D() > 1e-4f && BodyDirToNPC2D.Size2D() > 1e-4f)
		? FVector::DotProduct(BodyFwd2D, BodyDirToNPC2D) : -1.0f;

	const float PlayerDot = FMath::Max(FMath::Max(CamDot2D, CamBodyDot2D), CharFaceDot2D);

	// Close-range comfort arc (<= CloseProximityRadiusM, e.g. 3.5m -> ±75° front arc); beyond that strict ±30° cone
	const float EffectiveHalfAngleDeg = (OutDistanceMeters <= CloseProximityRadiusM)
		? FMath::Max(ConeHalfAngleDeg, CloseProximityHalfAngle)
		: ConeHalfAngleDeg;
	const float CosHalfAngle = FMath::Cos(FMath::DegreesToRadians(EffectiveHalfAngleDeg));

	if (PlayerDot < CosHalfAngle)
	{
		return false;
	}

	// 2. Hybrid NPC facing rule: if NPC faces away from player, only hear within BackFacingMaxMeters (8m) or on shout
	const FVector DirNPCToPlayer2D = (PlayerBodyLoc - NPCLoc).GetSafeNormal2D();
	const FVector NPCFwd2D = NPCFwd.GetSafeNormal2D();
	const float NPCDot = FVector::DotProduct(NPCFwd2D, DirNPCToPlayer2D);
	const bool bNPCFacesAway = (NPCDot < 0.0f);

	if (bNPCFacesAway && !bIsShout && OutDistanceMeters > BackFacingMaxMeters)
	{
		return false;
	}

	// 3. Disambiguation score (tighter view/body alignment & closer NPC still win when multiple NPCs stand nearby!)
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

	// Determine player body (mouth/ears + facing) AND camera (visual yaw cone)
	const FVector PlayerBodyLoc = Owner->GetActorLocation() + FVector(0.0f, 0.0f, 64.0f);
	const FVector PlayerBodyFwd = Owner->GetActorForwardVector();
	FVector CamLoc = PlayerBodyLoc;
	FVector CamFwd = PlayerBodyFwd;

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

		// Wall occlusion check via Visibility LineTrace from PlayerBodyLoc (ignoring player, NPC, and attached weapons/accessories)
		FHitResult Hit;
		FCollisionQueryParams Params(SCENE_QUERY_STAT(NIRVoiceOcclusion), false, Owner);
		Params.AddIgnoredActor(Actor);
		TArray<AActor*> AttachedActors;
		Owner->GetAttachedActors(AttachedActors, /*bResetArray=*/true, /*bRecursivelyIncludeAttachedActors=*/true);
		Params.AddIgnoredActors(AttachedActors);
		Actor->GetAttachedActors(AttachedActors, /*bResetArray=*/true, /*bRecursivelyIncludeAttachedActors=*/true);
		Params.AddIgnoredActors(AttachedActors);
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
		if (EvaluateAddressingCandidateWithBodyFacing(
			PlayerBodyLoc,
			PlayerBodyFwd,
			CamLoc,
			CamFwd,
			NPCLoc,
			Actor->GetActorForwardVector(),
			EffectiveRadius,
			bIsShout,
			AddressingConeHalfAngleDeg,
			CloseProximityRadiusMeters,
			CloseProximityHalfAngleDeg,
			MaxVerticalDeltaMeters,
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
			const FVector CamFwd2D = CamFwd.GetSafeNormal2D();
			const FVector BodyFwd2D = PlayerBodyFwd.GetSafeNormal2D();
			const FVector BodyToNPC2D = (NPCLoc - PlayerBodyLoc).GetSafeNormal2D();
			const FVector CamToNPC2D = (NPCLoc - CamLoc).GetSafeNormal2D();

			const float CamDot2D = FMath::Max(
				FVector::DotProduct(CamFwd2D, CamToNPC2D),
				FVector::DotProduct(CamFwd2D, BodyToNPC2D));
			const float CharDot2D = FVector::DotProduct(BodyFwd2D, BodyToNPC2D);
			const float CamAngle2D = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(CamDot2D, -1.0f, 1.0f)));
			const float CharAngle2D = FMath::RadiansToDegrees(FMath::Acos(FMath::Clamp(CharDot2D, -1.0f, 1.0f)));
			const float BestAngle2D = FMath::Min(CamAngle2D, CharAngle2D);
			const float EffMaxAngle = (BodyDistMeters <= CloseProximityRadiusMeters)
				? FMath::Max(AddressingConeHalfAngleDeg, CloseProximityHalfAngleDeg)
				: AddressingConeHalfAngleDeg;
			const float VerticalDeltaM = FMath::Abs(NPCLoc.Z - PlayerBodyLoc.Z) / 100.0f;
			const float NPCDot = FVector::DotProduct(Actor->GetActorForwardVector().GetSafeNormal2D(), (PlayerBodyLoc - NPCLoc).GetSafeNormal2D());

			const TCHAR* RejectWhy = TEXT("unknown");
			if (BodyDistMeters > EffectiveRadius)
			{
				RejectWhy = TEXT("too_far");
			}
			else if (MaxVerticalDeltaMeters > 0.0f && VerticalDeltaM > MaxVerticalDeltaMeters)
			{
				RejectWhy = TEXT("different_floor");
			}
			else if (BestAngle2D > EffMaxAngle)
			{
				RejectWhy = TEXT("outside_cone_2d");
			}
			else if (NPCDot < 0.0f && !bIsShout && BodyDistMeters > BackFacingMaxDistanceMeters)
			{
				RejectWhy = TEXT("npc_facing_away");
			}

			UE_LOG(LogNIRDecisionEngine, Log,
				TEXT("NPCVoiceRouter [Reject %s | reason=%s]: dist=%.2fm (effRad=%.2fm), camAngle2D=%.1f deg, charAngle2D=%.1f deg (max=%.1f), dZ=%.1fm, npcFacingDot=%.2f, wall=%s"),
				*DecisionComp->NPCName, RejectWhy, BodyDistMeters, EffectiveRadius,
				CamAngle2D, CharAngle2D, EffMaxAngle, VerticalDeltaM,
				NPCDot, bBlockedByWall ? TEXT("YES") : TEXT("NO"));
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
