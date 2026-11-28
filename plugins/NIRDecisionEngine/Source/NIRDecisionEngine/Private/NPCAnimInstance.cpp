// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCAnimInstance.h"
#include "NPCDecisionComponent.h"
#include "NPCActionExecutorComponent.h"
#include "NPCWeaponComponent.h"

#include <cmath>

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
#include "Engine/World.h"
#include "GameFramework/Character.h"
#include "GameFramework/CharacterMovementComponent.h"
#include "GameFramework/PlayerController.h"
#include "GameFramework/Pawn.h"
#endif

UNPCAnimInstance::UNPCAnimInstance()
{
	GroundSpeed = 0.0f;
	bShouldMove = false;
	bIsFalling = false;
	EmotionalState = ENPCEmotionalState::Calm;
	ActiveAction = ENPCActionType::IDLE;
	bIsFleeing = false;
	bIsPanicked = false;
	bIsSurrendered = false;
	bIsHostile = false;
	bIsAlert = false;
	bWeaponDrawn = false;
	bEnableHeadLookAt = true;
	MaxHeadYawDeg = 55.0f;
	MaxHeadPitchDeg = 25.0f;
	HeadLookAtMaxDistanceMeters = 8.0f;
	HeadLookAtInterpSpeed = 6.0f;
	HeadLookAtRotation = FRotator(0.0f, 0.0f, 0.0f);
	HeadLookAtAlpha = 0.0f;
}

void UNPCAnimInstance::NativeInitializeAnimation()
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	Super::NativeInitializeAnimation();

	if (APawn* OwnerPawn = TryGetPawnOwner())
	{
		CachedCharacter = Cast<ACharacter>(OwnerPawn);
		CachedDecision = OwnerPawn->FindComponentByClass<UNPCDecisionComponent>();
		CachedExecutor = OwnerPawn->FindComponentByClass<UNPCActionExecutorComponent>();
		CachedWeapon = OwnerPawn->FindComponentByClass<UNPCWeaponComponent>();
	}
#else
	UAnimInstance::NativeInitializeAnimation();
#endif
}

bool UNPCAnimInstance::ComputeClampedHeadLookAt(
	FVector NPCEyeLoc,
	FVector NPCForward,
	FVector TargetEyeLoc,
	float MaxDistanceMeters,
	float InMaxYawDeg,
	float InMaxPitchDeg,
	FRotator& OutLocalRot
)
{
	OutLocalRot = FRotator(0.0f, 0.0f, 0.0f);

	const FVector Delta = TargetEyeLoc - NPCEyeLoc;
	const float DistUU = Delta.Size();
	const float DistMeters = DistUU / 100.0f;
	if (DistUU < 10.0f || (MaxDistanceMeters > 0.0f && DistMeters > MaxDistanceMeters))
	{
		return false;
	}

	const FVector Fwd2D = NPCForward.GetSafeNormal2D();
	const FVector Dir2D = Delta.GetSafeNormal2D();
	if (Fwd2D.Size2D() < 1e-4f || Dir2D.Size2D() < 1e-4f)
	{
		return false;
	}

	// Ignore targets behind the NPC (> 105 deg off forward) so head does not twist unnaturally
	const float Dot2D = FVector::DotProduct(Fwd2D, Dir2D);
	if (Dot2D < -0.25f)
	{
		return false;
	}

	// Signed horizontal yaw angle in degrees (right-handed XY cross Z: Fwd.X * Dir.Y - Fwd.Y * Dir.X)
	const float CrossZ = Fwd2D.X * Dir2D.Y - Fwd2D.Y * Dir2D.X;
	const float RawYawDeg = FMath::RadiansToDegrees(std::atan2(CrossZ, Dot2D));

	const float HorizDistUU = FMath::Max(1.0f, Delta.Size2D());
	const float RawPitchDeg = FMath::RadiansToDegrees(std::atan2(Delta.Z, HorizDistUU));

	OutLocalRot.Yaw = FMath::Clamp(RawYawDeg, -InMaxYawDeg, InMaxYawDeg);
	OutLocalRot.Pitch = FMath::Clamp(RawPitchDeg, -InMaxPitchDeg, InMaxPitchDeg);
	OutLocalRot.Roll = 0.0f;
	return true;
}

void UNPCAnimInstance::SyncStateFromComponents(
	const UNPCDecisionComponent* InDecision,
	const UNPCActionExecutorComponent* InExecutor,
	const UNPCWeaponComponent* InWeapon
)
{
	if (InDecision != nullptr)
	{
		EmotionalState = InDecision->EmotionalState;
		bIsPanicked = (EmotionalState == ENPCEmotionalState::Panicked);
		bIsSurrendered = (EmotionalState == ENPCEmotionalState::Surrendered);
		bIsHostile = (EmotionalState == ENPCEmotionalState::Hostile);
		bIsAlert = (EmotionalState == ENPCEmotionalState::Alert);
		bWeaponDrawn = InDecision->bWeaponDrawn;
	}

	if (InWeapon != nullptr)
	{
		bWeaponDrawn = InWeapon->bWeaponDrawn;
	}

	if (InExecutor != nullptr)
	{
		ActiveAction = InExecutor->ActiveAction;
		bIsFleeing = InExecutor->bIsFleeing;
	}
}

void UNPCAnimInstance::NativeUpdateAnimation(float DeltaSeconds)
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	Super::NativeUpdateAnimation(DeltaSeconds);

	if (CachedCharacter == nullptr)
	{
		if (APawn* OwnerPawn = TryGetPawnOwner())
		{
			CachedCharacter = Cast<ACharacter>(OwnerPawn);
			if (CachedDecision == nullptr) CachedDecision = OwnerPawn->FindComponentByClass<UNPCDecisionComponent>();
			if (CachedExecutor == nullptr) CachedExecutor = OwnerPawn->FindComponentByClass<UNPCActionExecutorComponent>();
			if (CachedWeapon == nullptr) CachedWeapon = OwnerPawn->FindComponentByClass<UNPCWeaponComponent>();
		}
	}

	if (CachedCharacter == nullptr)
	{
		return;
	}

	// 1. Locomotion velocity & airborne state
	const FVector Velocity = CachedCharacter->GetVelocity();
	GroundSpeed = Velocity.Size2D();
	bShouldMove = (GroundSpeed > 3.0f);
	if (const UCharacterMovementComponent* MoveComp = CachedCharacter->GetCharacterMovement())
	{
		bIsFalling = MoveComp->IsFalling();
	}

	// 2. Sync tactical, emotional & weapon flags
	SyncStateFromComponents(CachedDecision, CachedExecutor, CachedWeapon);

	// 3. Smooth Head LookAt toward Player when attending / speaking (disabled during FLEE or Surrender)
	float TargetAlpha = 0.0f;
	FRotator TargetRot = FRotator::ZeroRotator;

	const bool bShouldTrackHead = bEnableHeadLookAt
		&& !bIsFleeing
		&& !bIsSurrendered
		&& (CachedExecutor == nullptr || CachedExecutor->IsFacingPlayer() || bIsAlert || bIsHostile);

	if (bShouldTrackHead)
	{
		if (UWorld* World = CachedCharacter->GetWorld())
		{
			if (APlayerController* PC = World->GetFirstPlayerController())
			{
				if (APawn* PlayerPawn = PC->GetPawn())
				{
					const FVector NPCEye = CachedCharacter->GetActorLocation() + FVector(0.0f, 0.0f, 64.0f);
					const FVector PlayerEye = PlayerPawn->GetActorLocation() + FVector(0.0f, 0.0f, 64.0f);
					if (ComputeClampedHeadLookAt(
						NPCEye,
						CachedCharacter->GetActorForwardVector(),
						PlayerEye,
						HeadLookAtMaxDistanceMeters,
						MaxHeadYawDeg,
						MaxHeadPitchDeg,
						TargetRot))
					{
						TargetAlpha = 1.0f;
					}
				}
			}
		}
	}

	const float SafeDelta = FMath::Max(DeltaSeconds, 0.0f);
	HeadLookAtAlpha = FMath::FInterpTo(HeadLookAtAlpha, TargetAlpha, SafeDelta, HeadLookAtInterpSpeed);
	HeadLookAtRotation = FMath::RInterpTo(HeadLookAtRotation, TargetRot, SafeDelta, HeadLookAtInterpSpeed);
#else
	UAnimInstance::NativeUpdateAnimation(DeltaSeconds);
#endif
}
