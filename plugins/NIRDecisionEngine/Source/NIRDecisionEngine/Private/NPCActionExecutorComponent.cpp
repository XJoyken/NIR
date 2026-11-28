// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCActionExecutorComponent.h"
#include "NPCDecisionComponent.h"
#include "NPCTransitionValidator.h"
#include "NIRDecisionEngineModule.h"

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "GameFramework/PlayerController.h"
#include "Animation/AnimInstance.h"
#include "Components/SkeletalMeshComponent.h"
#include "AIController.h"
#include "NavigationSystem.h"
#include "Navigation/PathFollowingComponent.h"
#endif

UNPCActionExecutorComponent::UNPCActionExecutorComponent()
{
	PrimaryComponentTick.bCanEverTick = true;
	DecisionComponent = nullptr;
	bAutoExecutePlan = true;
	WalkSpeed = 200.0f;
	JogSpeed = 360.0f;
	FleeSprintSpeed = 580.0f;
	FleeStepDistanceUU = 1200.0f;
	FleeRepathIntervalSec = 0.6f;
	BackupAlarmRadiusMeters = 20.0f;
	FacePlayerInterpSpeed = 360.0f;
	AttentionHoldSeconds = 10.0f;
	AnimationSet = nullptr;
	bAutoPlayActionMontages = true;
	MontageBlendOutTime = 0.2f;
	ActiveAction = ENPCActionType::IDLE;
	ActivePlayingMontage = nullptr;
	bIsFleeing = false;
	AttentionHoldRemainingSec = 0.0f;
	bReturningToOriginalFacing = false;
	SavedOriginalYaw = 0.0f;
}

void UNPCActionExecutorComponent::BeginPlay()
{
	Super::BeginPlay();

	if (DecisionComponent == nullptr && GetOwner() != nullptr)
	{
		DecisionComponent = GetOwner()->FindComponentByClass<UNPCDecisionComponent>();
	}

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (DecisionComponent != nullptr && bAutoExecutePlan)
	{
		DecisionComponent->OnPlanGenerated.AddDynamic(this, &UNPCActionExecutorComponent::HandlePlanGenerated);
		DecisionComponent->OnSpeechDropped.AddDynamic(this, &UNPCActionExecutorComponent::HandleSpeechDropped);
		DecisionComponent->OnAskPlayerCloser.AddDynamic(this, &UNPCActionExecutorComponent::HandleAskPlayerCloser);
		DecisionComponent->OnActionExecuted.AddDynamic(this, &UNPCActionExecutorComponent::HandleActionExecuted);
		DecisionComponent->OnBackupAlarmRaised.AddDynamic(this, &UNPCActionExecutorComponent::HandleBackupAlarmRaised);
		DecisionComponent->OnPlayerWeaponDrawnNear.AddDynamic(this, &UNPCActionExecutorComponent::HandlePlayerWeaponDrawnNear);
	}
#endif
}

FVector UNPCActionExecutorComponent::ComputeFleeDirection2D(FVector NPCLoc, FVector ThreatLoc, float AngleOffsetDeg)
{
	FVector Away = (NPCLoc - ThreatLoc).GetSafeNormal2D();
	if (Away.Size2D() < 1e-4f)
	{
		Away = FVector(1.0f, 0.0f, 0.0f);
	}

	if (FMath::Abs(AngleOffsetDeg) > 0.01f)
	{
		const float Rad = FMath::DegreesToRadians(AngleOffsetDeg);
		const float C = FMath::Cos(Rad);
		const float S = FMath::Sin(Rad);
		const float RotX = Away.X * C - Away.Y * S;
		const float RotY = Away.X * S + Away.Y * C;
		Away = FVector(RotX, RotY, 0.0f).GetSafeNormal2D();
	}

	return Away;
}

AActor* UNPCActionExecutorComponent::ResolvePlayerActor() const
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (UWorld* World = GetWorld())
	{
		if (APlayerController* PC = World->GetFirstPlayerController())
		{
			return PC->GetPawn();
		}
	}
#endif
	return nullptr;
}

void UNPCActionExecutorComponent::SetCharacterMovementSpeed(float NewSpeed, bool bOrientToMovement)
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (ACharacter* Char = Cast<ACharacter>(GetOwner()))
	{
		if (UCharacterMovementComponent* MoveComp = Char->GetCharacterMovement())
		{
			MoveComp->MaxWalkSpeed = NewSpeed;
			MoveComp->bOrientRotationToMovement = bOrientToMovement;
		}
		Char->bUseControllerRotationYaw = !bOrientToMovement;
	}
#endif
}

void UNPCActionExecutorComponent::StopMovementImmediate()
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (APawn* Pawn = Cast<APawn>(GetOwner()))
	{
		if (AAIController* AIC = Cast<AAIController>(Pawn->GetController()))
		{
			AIC->StopMovement();
		}
	}
#endif
}

bool UNPCActionExecutorComponent::StartFleeFromActor(AActor* ThreatActor)
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	APawn* OwnerPawn = Cast<APawn>(GetOwner());
	UWorld* World = GetWorld();
	if (!OwnerPawn || !World)
	{
		return false;
	}

	AActor* Threat = ThreatActor ? ThreatActor : ResolvePlayerActor();
	if (!Threat)
	{
		return false;
	}

	AAIController* AIC = Cast<AAIController>(OwnerPawn->GetController());
	UNavigationSystemV1* NavSys = FNavigationSystem::GetCurrent<UNavigationSystemV1>(World);
	if (!AIC || !NavSys)
	{
		UE_LOG(LogNIRDecisionEngine, Warning, TEXT("NPCActionExecutor: FLEE requires AIController and NavMeshBoundsVolume on the level!"));
		OnFleeTargetSelected.Broadcast(FVector::ZeroVector, false);
		return false;
	}

	const FVector NPCLoc = OwnerPawn->GetActorLocation();
	const FVector ThreatLoc = Threat->GetActorLocation();
	const float CurrentDistToThreat = FVector::Dist2D(NPCLoc, ThreatLoc);

	// Fan-out angle search so NPC smoothly navigates around walls/corners instead of getting stuck
	static const float FanAnglesDeg[] = { 0.0f, 30.0f, -30.0f, 60.0f, -60.0f, 90.0f, -90.0f, 135.0f, -135.0f };
	FVector BestPoint = NPCLoc;
	float BestDistGain = -1.0f;
	bool bFoundValid = false;

	for (float AngleDeg : FanAnglesDeg)
	{
		const FVector Dir = ComputeFleeDirection2D(NPCLoc, ThreatLoc, AngleDeg);
		const FVector DesiredLoc = NPCLoc + Dir * FleeStepDistanceUU;

		FNavLocation Projected;
		if (NavSys->ProjectPointToNavigation(DesiredLoc, Projected, FVector(300.0f, 300.0f, 500.0f)))
		{
			const float NewDist = FVector::Dist2D(Projected.Location, ThreatLoc);
			const float Gain = NewDist - CurrentDistToThreat;
			if (Gain > BestDistGain)
			{
				BestDistGain = Gain;
				BestPoint = Projected.Location;
				bFoundValid = true;
				// If straight-ahead (0 deg) gives strong escape gain, take it immediately
				if (FMath::Abs(AngleDeg) < 1.0f && Gain >= FleeStepDistanceUU * 0.65f)
				{
					break;
				}
			}
		}
	}

	if (!bFoundValid)
	{
		FNavLocation RandomPt;
		if (NavSys->GetRandomReachablePointInRadius(NPCLoc, FleeStepDistanceUU, RandomPt))
		{
			BestPoint = RandomPt.Location;
			bFoundValid = true;
		}
	}

	if (bFoundValid)
	{
		bIsFleeing = true;
		bFacePlayerActive = false;
		CurrentFleeDestination = BestPoint;
		SetCharacterMovementSpeed(FleeSprintSpeed, /*bOrientToMovement=*/true);
		AIC->MoveToLocation(BestPoint, 80.0f, true, true, false, true);
		OnFleeTargetSelected.Broadcast(BestPoint, true);
		return true;
	}

	OnFleeTargetSelected.Broadcast(FVector::ZeroVector, false);
	return false;
#else
	bIsFleeing = true;
	return true;
#endif
}

void UNPCActionExecutorComponent::PropagateBackupAlarmToNearbyGuards()
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	UWorld* World = GetWorld();
	AActor* Owner = GetOwner();
	if (!World || !Owner)
	{
		return;
	}

	const FVector AlarmLoc = Owner->GetActorLocation();
	AActor* Threat = ResolvePlayerActor();
	const float RadiusUU = BackupAlarmRadiusMeters * 100.0f;

	for (TActorIterator<AActor> It(World); It; ++It)
	{
		AActor* Other = *It;
		if (!Other || Other == Owner)
		{
			continue;
		}
		if (FVector::Dist(AlarmLoc, Other->GetActorLocation()) > RadiusUU)
		{
			continue;
		}
		if (UNPCDecisionComponent* OtherDecision = Other->FindComponentByClass<UNPCDecisionComponent>())
		{
			if (OtherDecision->bRespondsToBackupAlarm)
			{
				OtherDecision->NotifyBackupAlarm(AlarmLoc, Threat);
			}
		}
	}
#endif
}

void UNPCActionExecutorComponent::RespondToBackupAlarm(FVector AlarmLocation, AActor* ThreatActor)
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	APawn* OwnerPawn = Cast<APawn>(GetOwner());
	if (!OwnerPawn)
	{
		return;
	}
	if (AAIController* AIC = Cast<AAIController>(OwnerPawn->GetController()))
	{
		bIsFleeing = false;
		SetCharacterMovementSpeed(JogSpeed, /*bOrientToMovement=*/true);
		AIC->MoveToLocation(AlarmLocation, 220.0f, true, true, false, true);
	}
#endif
}

void UNPCActionExecutorComponent::NotifyAddressedByPlayer(float CurrentOwnerYaw)
{
	if (DecisionComponent != nullptr && DecisionComponent->EmotionalState == ENPCEmotionalState::Panicked)
	{
		return;
	}

	if (!bHasSavedOriginalYaw)
	{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
		if (AActor* Owner = GetOwner())
		{
			SavedOriginalYaw = Owner->GetActorRotation().Yaw;
		}
		else
		{
			SavedOriginalYaw = CurrentOwnerYaw;
		}
#else
		SavedOriginalYaw = CurrentOwnerYaw;
#endif
		bHasSavedOriginalYaw = true;
	}

	bReturningToOriginalFacing = false;
	bFacePlayerActive = true;
	AttentionHoldRemainingSec = AttentionHoldSeconds;
}

void UNPCActionExecutorComponent::UpdateAttentionHold(float DeltaTime)
{
	if (DeltaTime <= 0.0f)
	{
		return;
	}

	if (bIsFleeing || (DecisionComponent != nullptr && DecisionComponent->EmotionalState == ENPCEmotionalState::Panicked))
	{
		AttentionHoldRemainingSec = 0.0f;
		bReturningToOriginalFacing = false;
		bHasSavedOriginalYaw = false;
		return;
	}

	// Count down the 10-second wait window once the NPC finishes active steps (or is standing IDLE)
	const bool bInIdleOrFinished = (ActiveAction == ENPCActionType::IDLE) || !bWaitingForStepAdvance;
	if (bFacePlayerActive && bInIdleOrFinished && AttentionHoldRemainingSec > 0.0f)
	{
		AttentionHoldRemainingSec = FMath::Max(0.0f, AttentionHoldRemainingSec - DeltaTime);
		if (AttentionHoldRemainingSec <= 0.0f)
		{
			bFacePlayerActive = false;
			if (bHasSavedOriginalYaw)
			{
				bReturningToOriginalFacing = true;
			}
		}
	}
}

UAnimMontage* UNPCActionExecutorComponent::ResolveMontageForAction(ENPCActionType Action, float& OutPlayRate) const
{
	OutPlayRate = 1.0f;

	if (UAnimMontage* const* OverridePtr = ActionMontageOverrides.Find(Action))
	{
		if (*OverridePtr != nullptr)
		{
			return *OverridePtr;
		}
	}

	if (AnimationSet != nullptr)
	{
		return AnimationSet->FindMontage(Action, OutPlayRate);
	}

	return nullptr;
}

bool UNPCActionExecutorComponent::PlayMontageForAction(ENPCActionType Action)
{
	float PlayRate = 1.0f;
	UAnimMontage* Montage = ResolveMontageForAction(Action, PlayRate);
	if (Montage == nullptr)
	{
		return false;
	}

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (ACharacter* Char = Cast<ACharacter>(GetOwner()))
	{
		if (ActivePlayingMontage != nullptr && ActivePlayingMontage != Montage)
		{
			StopActiveActionMontage();
		}
		const float PlayedDuration = Char->PlayAnimMontage(Montage, PlayRate);
		if (PlayedDuration > 0.0f)
		{
			ActivePlayingMontage = Montage;
			return true;
		}
	}
	return false;
#else
	ActivePlayingMontage = Montage;
	return true;
#endif
}

void UNPCActionExecutorComponent::StopActiveActionMontage()
{
	if (ActivePlayingMontage == nullptr)
	{
		return;
	}

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (ACharacter* Char = Cast<ACharacter>(GetOwner()))
	{
		const float BlendOut = (AnimationSet != nullptr)
			? FMath::Max(0.0f, AnimationSet->DefaultBlendOutTime)
			: FMath::Max(0.0f, MontageBlendOutTime);
		if (USkeletalMeshComponent* Mesh = Char->GetMesh())
		{
			if (UAnimInstance* AnimInst = Mesh->GetAnimInstance())
			{
				AnimInst->Montage_Stop(BlendOut, ActivePlayingMontage);
			}
		}
	}
#endif
	ActivePlayingMontage = nullptr;
}

void UNPCActionExecutorComponent::ExecuteAction(ENPCActionType Action)
{
	// Guard: never let a stale REFUSE_DISMISS or IDLE interrupt an active panic-locked FLEE!
	if (bIsFleeing && Action != ENPCActionType::FLEE &&
		DecisionComponent != nullptr && DecisionComponent->IsPanicLocked())
	{
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCActionExecutor: Blocked action %d during active PanicLock FLEE."),
			static_cast<int32>(Action));
		return;
	}

	ActiveAction = Action;
	StepRemainingSec = UNPCTransitionValidator::GetActionDuration(Action);
	bWaitingForStepAdvance = true;

	// Notify BP_NPC_Base listeners (optional SFX/VFX) AND auto-play assigned montage
	OnPlayActionMontage.Broadcast(Action);

	if (Action == ENPCActionType::FLEE)
	{
		// Always stop any lingering Talk/Cower montage before sprinting!
		StopActiveActionMontage();
		if (bAutoPlayActionMontages)
		{
			PlayMontageForAction(Action);
		}
		bIsFleeing = true;
		bFacePlayerActive = false;
		bReturningToOriginalFacing = false;
		bHasSavedOriginalYaw = false;
		AttentionHoldRemainingSec = 0.0f;
		FleeRepathAccumSec = 0.0f;
		StartFleeFromActor(ResolvePlayerActor());
		return;
	}

	if (Action == ENPCActionType::IDLE)
	{
		StopActiveActionMontage();
	}
	else if (bAutoPlayActionMontages)
	{
		if (!PlayMontageForAction(Action) &&
			(Action == ENPCActionType::APPROACH || Action == ENPCActionType::WALK_AWAY_IGNORE))
		{
			// Clear previous stationary gesture when starting locomotion without a dedicated montage
			StopActiveActionMontage();
		}
	}

	// Non-flee action
	bIsFleeing = false;

	switch (Action)
	{
	case ENPCActionType::IDLE:
		// Keep facing player if we are still inside the 10s post-dialogue wait window
		if (AttentionHoldRemainingSec <= 0.0f)
		{
			bFacePlayerActive = false;
		}
		StopMovementImmediate();
		break;

	case ENPCActionType::LOOK_AT_PLAYER:
	case ENPCActionType::TALK_GESTURE:
	case ENPCActionType::AGREE_NOD:
	case ENPCActionType::REFUSE_DISMISS:
	case ENPCActionType::WARN_THREATEN:
	case ENPCActionType::READY_WEAPON:
	case ENPCActionType::SHEATHE_WEAPON:
	case ENPCActionType::SURRENDER_COWER:
	case ENPCActionType::ATTACK_PRIMARY:
		NotifyAddressedByPlayer();
		StopMovementImmediate();
		break;

	case ENPCActionType::CALL_BACKUP:
		NotifyAddressedByPlayer();
		StopMovementImmediate();
		PropagateBackupAlarmToNearbyGuards();
		break;

	case ENPCActionType::APPROACH:
	{
		bFacePlayerActive = false;
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
		if (APawn* OwnerPawn = Cast<APawn>(GetOwner()))
		{
			if (AAIController* AIC = Cast<AAIController>(OwnerPawn->GetController()))
			{
				if (AActor* Player = ResolvePlayerActor())
				{
					SetCharacterMovementSpeed(JogSpeed, true);
					AIC->MoveToActor(Player, 180.0f);
				}
			}
		}
#endif
		break;
	}

	case ENPCActionType::STEP_BACK:
	{
		bFacePlayerActive = true;
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
		if (APawn* OwnerPawn = Cast<APawn>(GetOwner()))
		{
			if (AAIController* AIC = Cast<AAIController>(OwnerPawn->GetController()))
			{
				if (AActor* Player = ResolvePlayerActor())
				{
					const FVector Dir = ComputeFleeDirection2D(OwnerPawn->GetActorLocation(), Player->GetActorLocation(), 0.0f);
					SetCharacterMovementSpeed(WalkSpeed, false);
					AIC->MoveToLocation(OwnerPawn->GetActorLocation() + Dir * 220.0f, 40.0f);
				}
			}
		}
#endif
		break;
	}

	case ENPCActionType::WALK_AWAY_IGNORE:
	case ENPCActionType::TAKE_COVER:
	{
		bFacePlayerActive = false;
		bReturningToOriginalFacing = false;
		bHasSavedOriginalYaw = false;
		AttentionHoldRemainingSec = 0.0f;
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
		if (APawn* OwnerPawn = Cast<APawn>(GetOwner()))
		{
			if (AAIController* AIC = Cast<AAIController>(OwnerPawn->GetController()))
			{
				if (AActor* Player = ResolvePlayerActor())
				{
					const FVector Dir = ComputeFleeDirection2D(OwnerPawn->GetActorLocation(), Player->GetActorLocation(), 0.0f);
					const float MoveDist = (Action == ENPCActionType::TAKE_COVER) ? 600.0f : 450.0f;
					SetCharacterMovementSpeed(WalkSpeed, true);
					AIC->MoveToLocation(OwnerPawn->GetActorLocation() + Dir * MoveDist, 60.0f);
				}
			}
		}
#endif
		break;
	}

	default:
		break;
	}
}

void UNPCActionExecutorComponent::TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction)
{
	Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

	// 1. Continuous flee repathing while NPC is in Panicked state and player is within 20m
	if (bIsFleeing)
	{
		if (DecisionComponent != nullptr)
		{
			if (DecisionComponent->EmotionalState != ENPCEmotionalState::Panicked)
			{
				// Escaped beyond 20m and decayed to Alert/Calm -> stop sprinting
				bIsFleeing = false;
				StopMovementImmediate();
			}
			else if (DecisionComponent->IsPanicLocked())
			{
				// Still within 20m of player -> keep sprinting away!
				FleeRepathAccumSec += DeltaTime;
				if (FleeRepathAccumSec >= FleeRepathIntervalSec)
				{
					FleeRepathAccumSec = 0.0f;
					StartFleeFromActor(ResolvePlayerActor());
				}
				return; // Hold FLEE step while panic-locked
			}
		}
	}

	// 2. Smoothly rotate NPC to face player OR return to original yaw after 10s timeout
	UpdateAttentionHold(DeltaTime);

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (bFacePlayerActive)
	{
		if (AActor* Owner = GetOwner())
		{
			if (AActor* Player = ResolvePlayerActor())
			{
				const FVector ToPlayer = (Player->GetActorLocation() - Owner->GetActorLocation()).GetSafeNormal2D();
				if (!ToPlayer.IsNearlyZero())
				{
					const FRotator CurrentRot = Owner->GetActorRotation();
					const FRotator TargetRot(CurrentRot.Pitch, ToPlayer.Rotation().Yaw, CurrentRot.Roll);
					Owner->SetActorRotation(FMath::RInterpConstantTo(CurrentRot, TargetRot, DeltaTime, FacePlayerInterpSpeed));
				}
			}
		}
	}
	else if (bReturningToOriginalFacing && bHasSavedOriginalYaw)
	{
		if (AActor* Owner = GetOwner())
		{
			const FRotator CurrentRot = Owner->GetActorRotation();
			const FRotator TargetRot(CurrentRot.Pitch, SavedOriginalYaw, CurrentRot.Roll);
			const FRotator NextRot = FMath::RInterpConstantTo(CurrentRot, TargetRot, DeltaTime, FacePlayerInterpSpeed * 0.65f);
			Owner->SetActorRotation(NextRot);

			if (FMath::Abs(FRotator::NormalizeAxis(NextRot.Yaw - SavedOriginalYaw)) < 1.5f)
			{
				Owner->SetActorRotation(TargetRot);
				bReturningToOriginalFacing = false;
				bHasSavedOriginalYaw = false;
			}
		}
	}
#endif

	// 3. Automatic 4-step trajectory progression
	if (bWaitingForStepAdvance && DecisionComponent != nullptr)
	{
		StepRemainingSec -= DeltaTime;
		if (StepRemainingSec <= 0.0f)
		{
			bWaitingForStepAdvance = false;
			if (!DecisionComponent->AdvanceToNextStep())
			{
				// Plan finished: settle to IDLE while keeping the 10s wait window alive
				ActiveAction = ENPCActionType::IDLE;
			}
		}
	}
}

void UNPCActionExecutorComponent::HandlePlanGenerated(const FNPCPlan& Plan)
{
	if (!bAutoExecutePlan || Plan.bIsDrop)
	{
		return;
	}
	bool bIsFleePlan = false;
	for (const FNPCDecisionStep& Step : Plan.Steps)
	{
		if (Step.Action == ENPCActionType::FLEE)
		{
			bIsFleePlan = true;
			break;
		}
	}
	if (!bIsFleePlan)
	{
		NotifyAddressedByPlayer();
	}
}

void UNPCActionExecutorComponent::HandleSpeechDropped(const FString&, const FString&, const FString&)
{
	if (!bAutoExecutePlan || bIsFleeing)
	{
		return;
	}
	if (DecisionComponent != nullptr &&
		(DecisionComponent->EmotionalState == ENPCEmotionalState::Panicked ||
		 DecisionComponent->EmotionalState == ENPCEmotionalState::Surrendered))
	{
		return;
	}
	NotifyAddressedByPlayer();
}

void UNPCActionExecutorComponent::HandleAskPlayerCloser(const FString&, float)
{
	if (bAutoExecutePlan)
	{
		NotifyAddressedByPlayer();
	}
}

void UNPCActionExecutorComponent::HandleActionExecuted(ENPCActionType Action)
{
	if (bAutoExecutePlan)
	{
		ExecuteAction(Action);
	}
}

void UNPCActionExecutorComponent::HandleBackupAlarmRaised(FVector AlarmLocation, AActor* ThreatActor)
{
	if (DecisionComponent && DecisionComponent->bRespondsToBackupAlarm)
	{
		RespondToBackupAlarm(AlarmLocation, ThreatActor);
	}
}

void UNPCActionExecutorComponent::HandlePlayerWeaponDrawnNear(bool bInSafeZone)
{
	if (!bAutoExecutePlan || bIsFleeing)
	{
		return;
	}
	NotifyAddressedByPlayer();
	if (DecisionComponent != nullptr && !bInSafeZone && !DecisionComponent->bHasWeapon)
	{
		// Unarmed Civilian / Merchant outside SafeZone steps back slightly when the Player draws a sword
		ExecuteAction(ENPCActionType::STEP_BACK);
	}
}
