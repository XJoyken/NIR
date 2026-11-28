// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Animation/AnimInstance.h"
#include "NPCDecisionTypes.h"
#include "NPCAnimInstance.generated.h"

class ACharacter;
class UNPCDecisionComponent;
class UNPCActionExecutorComponent;
class UNPCWeaponComponent;

/**
 * Base C++ Animation Instance for ABP_NPC (Phase 6.4).
 * Reparent ABP_NPC to UNPCAnimInstance so EventGraph stays completely empty:
 * all locomotion speeds, emotional flags, weapon-drawn state, active DDM action,
 * and clamped Head LookAt rotation are automatically computed in NativeUpdateAnimation().
 */
UCLASS(Blueprintable, BlueprintType)
class NIRDECISIONENGINE_API UNPCAnimInstance : public UAnimInstance
{
	GENERATED_BODY()

public:
	UNPCAnimInstance();

	virtual void NativeInitializeAnimation() override;
	virtual void NativeUpdateAnimation(float DeltaSeconds) override;

	// ---- Locomotion Variables (Bind directly in ABP_NPC AnimGraph) ----

	/** Horizontal ground movement speed in uu/s (0 = Idle, ~200 = Walk, ~360 = Jog, ~580 = Flee Sprint) */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|Locomotion")
	float GroundSpeed = 0.0f;

	/** True when GroundSpeed > 3.0 uu/s */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|Locomotion")
	bool bShouldMove = false;

	/** True while character is airborne / falling */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|Locomotion")
	bool bIsFalling = false;

	// ---- NIR Emotional & Tactical State ----

	/** Current emotional state from UNPCDecisionComponent */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|State")
	ENPCEmotionalState EmotionalState = ENPCEmotionalState::Calm;

	/** Current executing DDM action from UNPCActionExecutorComponent */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|State")
	ENPCActionType ActiveAction = ENPCActionType::IDLE;

	/** True while actively sprinting away in FLEE */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|State")
	bool bIsFleeing = false;

	/** True when EmotionalState == Panicked */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|State")
	bool bIsPanicked = false;

	/** True when EmotionalState == Surrendered */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|State")
	bool bIsSurrendered = false;

	/** True when EmotionalState == Hostile */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|State")
	bool bIsHostile = false;

	/** True when EmotionalState == Alert */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|State")
	bool bIsAlert = false;

	/** True when NPC's medieval weapon is currently drawn in hand */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|State")
	bool bWeaponDrawn = false;

	// ---- Head LookAt (Plug directly into Transform (Modify) Bone on 'head') ----

	/** Enable smooth automatic head tracking toward the Player when talking/attending */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation|LookAt")
	bool bEnableHeadLookAt = true;

	/** Maximum horizontal head yaw (degrees, symmetric ±MaxHeadYawDeg) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation|LookAt", meta = (ClampMin = "10.0", ClampMax = "80.0"))
	float MaxHeadYawDeg = 55.0f;

	/** Maximum vertical head pitch (degrees, symmetric ±MaxHeadPitchDeg) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation|LookAt", meta = (ClampMin = "5.0", ClampMax = "45.0"))
	float MaxHeadPitchDeg = 25.0f;

	/** Maximum distance (meters) at which the NPC tracks the Player with head LookAt */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation|LookAt", meta = (ClampMin = "1.0", ClampMax = "20.0"))
	float HeadLookAtMaxDistanceMeters = 8.0f;

	/** Interpolation speed for HeadLookAtRotation and HeadLookAtAlpha */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation|LookAt", meta = (ClampMin = "1.0", ClampMax = "20.0"))
	float HeadLookAtInterpSpeed = 6.0f;

	/** Clamped local head rotation toward Player (Yaw/Pitch) — connect to Transform (Modify) Bone */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|LookAt")
	FRotator HeadLookAtRotation = FRotator(0.0f, 0.0f, 0.0f);

	/** Smoothly blended alpha [0..1] for Head LookAt (0 when fleeing or player is out of range) */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation|LookAt")
	float HeadLookAtAlpha = 0.0f;

	// ---- Pure Unit-Testable Math Helpers ----

	/**
	 * Computes clamped local head yaw & pitch (degrees) from NPC eye position/forward vector toward TargetLoc.
	 * Returns true if target is within front hemisphere and MaxDistanceMeters, false otherwise (outputs zero rotation).
	 */
	UFUNCTION(BlueprintPure, Category = "NIR|Animation|LookAt")
	static bool ComputeClampedHeadLookAt(
		FVector NPCEyeLoc,
		FVector NPCForward,
		FVector TargetEyeLoc,
		float MaxDistanceMeters,
		float InMaxYawDeg,
		float InMaxPitchDeg,
		FRotator& OutLocalRot
	);

	/** Updates cached state flags from Decision/Executor/Weapon components (exposed for deterministic mock testing) */
	void SyncStateFromComponents(
		const UNPCDecisionComponent* InDecision,
		const UNPCActionExecutorComponent* InExecutor,
		const UNPCWeaponComponent* InWeapon
	);

protected:
	UPROPERTY(Transient)
	ACharacter* CachedCharacter = nullptr;

	UPROPERTY(Transient)
	UNPCDecisionComponent* CachedDecision = nullptr;

	UPROPERTY(Transient)
	UNPCActionExecutorComponent* CachedExecutor = nullptr;

	UPROPERTY(Transient)
	UNPCWeaponComponent* CachedWeapon = nullptr;
};
