// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "Animation/AnimMontage.h"
#include "NPCDecisionTypes.h"
#include "NPCAnimationSetData.generated.h"

/**
 * Per-action montage entry inside UNPCAnimationSetData (Phase 6.4).
 */
USTRUCT(BlueprintType)
struct FNPCActionMontageEntry
{
	GENERATED_BODY()

	/** Montage to play when this ENPCActionType executes (use UpperBody slot for gestures, DefaultSlot for FullBody) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation")
	UAnimMontage* Montage = nullptr;

	/** Playback speed multiplier */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation", meta = (ClampMin = "0.2", ClampMax = "3.0"))
	float PlayRate = 1.0f;
};

/**
 * Reusable Data Asset mapping the 16 DDM ENPCActionType values to UAnimMontage assets (Phase 6.4).
 * Create one default asset (e.g. DA_NPC_Animations_Default) and assign it to BP_NPC_Base -> NPCActionExecutor -> AnimationSet.
 * Individual child Blueprints (Bandit, Guard, Boss) can override specific entries via ActionMontageOverrides.
 */
UCLASS(BlueprintType)
class NIRDECISIONENGINE_API UNPCAnimationSetData : public UPrimaryDataAsset
{
	GENERATED_BODY()

public:
	/** Mapping from ENPCActionType to its montage and play rate */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation")
	TMap<ENPCActionType, FNPCActionMontageEntry> ActionMontages;

	/** Default blend-out time (seconds) when interrupting a montage for FLEE or IDLE */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Animation", meta = (ClampMin = "0.0", ClampMax = "2.0"))
	float DefaultBlendOutTime = 0.2f;

	/** Looks up a montage and play rate for the given action (returns nullptr if unassigned) */
	UFUNCTION(BlueprintPure, Category = "NIR|Animation")
	UAnimMontage* FindMontage(ENPCActionType Action, float& OutPlayRate) const
	{
		OutPlayRate = 1.0f;
		if (const FNPCActionMontageEntry* Entry = ActionMontages.Find(Action))
		{
			if (Entry->Montage != nullptr)
			{
				OutPlayRate = FMath::Clamp(Entry->PlayRate, 0.2f, 3.0f);
				return Entry->Montage;
			}
		}
		return nullptr;
	}
};
