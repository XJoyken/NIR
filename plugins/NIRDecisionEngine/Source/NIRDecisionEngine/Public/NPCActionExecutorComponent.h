// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "NPCDecisionTypes.h"
#include "NPCAnimationSetData.h"
#include "NPCActionExecutorComponent.generated.h"

class UNPCDecisionComponent;
class UAnimMontage;

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNPCPlayActionMontage, ENPCActionType, ActionToPlay);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnNPCFleeTargetSelected, FVector, TargetLocation, bool, bSucceeded);

/**
 * Executes the 4-step DDM plan on an NPC Character in Unreal Engine 5 (Phase 6 & 8.1):
 *   - Automatic step timer progression (no manual Delay chain needed in Blueprint).
 *   - Smart fan-out NavMesh FLEE in the opposite direction from the player with continuous pursuit repathing.
 *   - Movement speed switching (Walk / Jog / Flee Sprint) and smooth LookAt rotation.
 *   - Real CALL_BACKUP alarm propagation to nearby Guards (bRespondsToBackupAlarm).
 *   - Clean Blueprint delegate OnPlayActionMontage(Action) to trigger AnimMontages in BP_NPC_Base.
 */
UCLASS(ClassGroup = (AI), meta = (BlueprintSpawnableComponent))
class NIRDECISIONENGINE_API UNPCActionExecutorComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UNPCActionExecutorComponent();

	virtual void BeginPlay() override;
	virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;

	// ---- Configuration ----

	/** Sibling DecisionComponent (auto-discovered on BeginPlay if null) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution")
	UNPCDecisionComponent* DecisionComponent = nullptr;

	/** Automatically execute actions whenever DecisionComponent emits OnActionExecuted */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution")
	bool bAutoExecutePlan = true;

	/** Normal walking speed (uu/s) for WALK_AWAY_IGNORE and STEP_BACK */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution|Movement", meta = (ClampMin = "50.0", ClampMax = "600.0"))
	float WalkSpeed = 200.0f;

	/** Jogging speed (uu/s) for APPROACH and Guard backup response */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution|Movement", meta = (ClampMin = "100.0", ClampMax = "800.0"))
	float JogSpeed = 360.0f;

	/** Panic sprint speed (uu/s) during FLEE */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution|Movement", meta = (ClampMin = "200.0", ClampMax = "1000.0"))
	float FleeSprintSpeed = 580.0f;

	/** Distance per flee leg in centimeters (1200 uu = 12 m) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution|Flee", meta = (ClampMin = "400.0", ClampMax = "3000.0"))
	float FleeStepDistanceUU = 1200.0f;

	/** How often (seconds) a fleeing NPC recalculates escape point while pursued */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution|Flee", meta = (ClampMin = "0.2", ClampMax = "3.0"))
	float FleeRepathIntervalSec = 0.6f;

	/** Radius in meters within which Guards hear CALL_BACKUP alarms */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution|World", meta = (ClampMin = "5.0", ClampMax = "60.0"))
	float BackupAlarmRadiusMeters = 20.0f;

	/** Smooth yaw rotation speed (deg/s) when facing the player */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution|Movement", meta = (ClampMin = "60.0", ClampMax = "720.0"))
	float FacePlayerInterpSpeed = 360.0f;

	/** Seconds the NPC stays turned toward the player waiting for dialogue continuation before turning back */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Execution|Movement", meta = (ClampMin = "1.0", ClampMax = "60.0"))
	float AttentionHoldSeconds = 10.0f;

	// ---- Animation Montages (Phase 6.4 — Zero Switch-in-Blueprint needed!) ----

	/** Optional shared Data Asset mapping ENPCActionType -> UAnimMontage (e.g. DA_NPC_Animations_Default) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation")
	UNPCAnimationSetData* AnimationSet = nullptr;

	/** Optional per-NPC montage overrides (takes priority over AnimationSet; assign Mixamo montages directly here if no Data Asset is used) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation")
	TMap<ENPCActionType, UAnimMontage*> ActionMontageOverrides;

	/** Automatically play the resolved AnimMontage on the owner Character when ExecuteAction runs */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation")
	bool bAutoPlayActionMontages = true;

	/** Blend-out time (seconds) when stopping a montage on FLEE or IDLE */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation", meta = (ClampMin = "0.0", ClampMax = "2.0"))
	float MontageBlendOutTime = 0.2f;

	// ---- Live State ----

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Execution")
	ENPCActionType ActiveAction = ENPCActionType::IDLE;

	/** Currently playing action montage (tracked so FLEE / IDLE can interrupt it cleanly) */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Animation")
	UAnimMontage* ActivePlayingMontage = nullptr;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Execution")
	bool bIsFleeing = false;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Execution")
	FVector CurrentFleeDestination = FVector(0.0f, 0.0f, 0.0f);

	/** Remaining seconds of waiting for player continuation before returning to SavedOriginalYaw */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Execution|Movement")
	float AttentionHoldRemainingSec = 0.0f;

	/** True while NPC is smoothly turning back to its original pre-dialogue orientation */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Execution|Movement")
	bool bReturningToOriginalFacing = false;

	/** Saved world Yaw (degrees) before the NPC turned toward the player */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Execution|Movement")
	float SavedOriginalYaw = 0.0f;

	// ---- Delegates ----

	/** Bind in BP_NPC_Base to play AnimMontages (Switch on ENPCActionType -> Play Anim Montage) */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Execution")
	FOnNPCPlayActionMontage OnPlayActionMontage;

	/** Diagnostic delegate fired whenever a new NavMesh flee point is computed */
	UPROPERTY(BlueprintAssignable, Category = "NIR|Execution")
	FOnNPCFleeTargetSelected OnFleeTargetSelected;

	// ---- API ----

	/** Executes a single ENPCActionType immediately */
	UFUNCTION(BlueprintCallable, Category = "NIR|Execution")
	void ExecuteAction(ENPCActionType Action);

	/** Resolves the montage for an action (ActionMontageOverrides takes priority over AnimationSet) */
	UFUNCTION(BlueprintPure, Category = "NIR|Animation")
	UAnimMontage* ResolveMontageForAction(ENPCActionType Action, float& OutPlayRate) const;

	/** Plays the resolved montage for an action on the owner Character (returns true if a montage was found & played) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Animation")
	bool PlayMontageForAction(ENPCActionType Action);

	/** Smoothly stops any currently active action montage (called automatically on FLEE / IDLE) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Animation")
	void StopActiveActionMontage();

	/** Turns the NPC toward the player, saves original facing, and resets the 10s wait timer */
	UFUNCTION(BlueprintCallable, Category = "NIR|Execution|Movement")
	void NotifyAddressedByPlayer(float CurrentOwnerYaw = 0.0f);

	/** Advances the 10-second attention timeout (called automatically in TickComponent, exposed for testing) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Execution|Movement")
	void UpdateAttentionHold(float DeltaTime);

	/** Returns true if NPC is currently facing/attending to the player */
	UFUNCTION(BlueprintPure, Category = "NIR|Execution|Movement")
	bool IsFacingPlayer() const { return bFacePlayerActive; }

	/** Computes and commands AIController->MoveToLocation away from the player using fan-out NavMesh search */
	UFUNCTION(BlueprintCallable, Category = "NIR|Execution|Flee")
	bool StartFleeFromActor(AActor* ThreatActor);

	/** Moves this Guard toward a CALL_BACKUP alarm location */
	UFUNCTION(BlueprintCallable, Category = "NIR|Execution")
	void RespondToBackupAlarm(FVector AlarmLocation, AActor* ThreatActor);

	/** Pure 2D flee vector rotated by AngleOffsetDeg away from ThreatLoc (unit-testable) */
	UFUNCTION(BlueprintPure, Category = "NIR|Execution|Flee")
	static FVector ComputeFleeDirection2D(FVector NPCLoc, FVector ThreatLoc, float AngleOffsetDeg = 0.0f);

private:
	UFUNCTION()
	void HandlePlanGenerated(const FNPCPlan& Plan);

	UFUNCTION()
	void HandleSpeechDropped(const FString& Utterance, const FString& Reason, const FString& IncomprehensionReply);

	UFUNCTION()
	void HandleAskPlayerCloser(const FString& Utterance, float DistanceMeters);

	UFUNCTION()
	void HandleActionExecuted(ENPCActionType Action);

	UFUNCTION()
	void HandleBackupAlarmRaised(FVector AlarmLocation, AActor* ThreatActor);

	UFUNCTION()
	void HandlePlayerWeaponDrawnNear(bool bInSafeZone);

	AActor* ResolvePlayerActor() const;
	void SetCharacterMovementSpeed(float NewSpeed, bool bOrientToMovement);
	void StopMovementImmediate();
	void PropagateBackupAlarmToNearbyGuards();

	float StepRemainingSec = 0.0f;
	bool bWaitingForStepAdvance = false;
	float FleeRepathAccumSec = 0.0f;
	bool bFacePlayerActive = false;
	bool bHasSavedOriginalYaw = false;
};
