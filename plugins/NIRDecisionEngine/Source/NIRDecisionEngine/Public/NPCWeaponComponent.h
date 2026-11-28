// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Templates/SubclassOf.h"
#include "NPCWeaponComponent.generated.h"

class AActor;
class USkeletalMeshComponent;
class UNPCDecisionComponent;

DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnNIRWeaponStateChanged, bool, bHasWeapon, bool, bWeaponDrawn);
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnNIRSafeZoneStateChanged, bool, bInSafeZone);

/**
 * Reusable medieval weapon attachment & state component (Phase 5.2 - 5.4).
 * Attach to BOTH BP_ThirdPersonCharacter (Player) and BP_NPC_Base (NPCs):
 *   - Spawns WeaponActorClass (e.g. BP_Weapon_MedievalSword) with collision disabled so it never blocks voice LineTrace.
 *   - Automatically attaches between HolsterSocketName ("Socket_WeaponHolster") and HandSocketName ("Socket_WeaponHand").
 *   - On NPCs: auto-syncs bHasWeapon from sibling UNPCDecisionComponent and binds to OnWeaponDrawRequested.
 *   - On Player: bind key '1' -> ToggleWeapon() and key '2' -> ToggleHasWeapon().
 */
UCLASS(ClassGroup = (NIR), meta = (BlueprintSpawnableComponent))
class NIRDECISIONENGINE_API UNPCWeaponComponent : public UActorComponent
{
	GENERATED_BODY()

public:
	UNPCWeaponComponent();

	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

	// ---- Configuration ----

	/** Blueprint/Actor class of the medieval sword/dagger to spawn (e.g. BP_Weapon_MedievalSword) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon")
	TSubclassOf<AActor> WeaponActorClass;

	/** Skeletal mesh socket name when weapon is drawn in hand */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon")
	FName HandSocketName = FName(TEXT("Socket_WeaponHand"));

	/** Skeletal mesh socket name when weapon is sheathed at belt/back */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon")
	FName HolsterSocketName = FName(TEXT("Socket_WeaponHolster"));

	/** Whether this character owns/carries a weapon at all (maps to GameState.bIsNPCArmed for NPCs) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon")
	bool bHasWeapon = false;

	/** Whether the weapon is currently drawn in hand (maps to GameState.bIsPlayerArmed for Player) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon")
	bool bWeaponDrawn = false;

	/** If true on an NPC, automatically syncs bHasWeapon from sibling UNPCDecisionComponent on BeginPlay */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Weapon")
	bool bAutoSyncWithDecisionComponent = true;

	// ---- Live State ----

	/** True when this actor is currently inside one or more ANIRSafeZoneVolume actors */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|SafeZone")
	bool bInSafeZone = false;

	/** Active overlap counter for nested SafeZone volumes */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|SafeZone")
	int32 SafeZoneOverlapCount = 0;

	/** Spawned visual weapon actor attached to the character's skeletal mesh */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|Weapon")
	AActor* SpawnedWeaponActor = nullptr;

	// ---- Delegates ----

	UPROPERTY(BlueprintAssignable, Category = "NIR|Weapon")
	FOnNIRWeaponStateChanged OnWeaponStateChanged;

	UPROPERTY(BlueprintAssignable, Category = "NIR|SafeZone")
	FOnNIRSafeZoneStateChanged OnSafeZoneChanged;

	// ---- Blueprint API ----

	/** Gives or removes the character's weapon (spawns/destroys mesh actor; updates sibling DecisionComponent) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Weapon")
	void SetHasWeapon(bool bNewHasWeapon);

	/** Draws weapon into HandSocketName (does nothing if !bHasWeapon) */
	UFUNCTION(BlueprintCallable, Category = "NIR|Weapon")
	bool DrawWeapon();

	/** Sheathes weapon into HolsterSocketName */
	UFUNCTION(BlueprintCallable, Category = "NIR|Weapon")
	bool SheatheWeapon();

	/** Toggles weapon drawn/sheathed (bind to Player key '1') */
	UFUNCTION(BlueprintCallable, Category = "NIR|Weapon")
	bool ToggleWeapon();

	/** Toggles owning a weapon on/off for quick PIE testing (bind to Player key '2') */
	UFUNCTION(BlueprintCallable, Category = "NIR|Weapon")
	void ToggleHasWeapon();

	/** Called by ANIRSafeZoneVolume on overlap enter */
	UFUNCTION(BlueprintCallable, Category = "NIR|SafeZone")
	void EnterSafeZone();

	/** Called by ANIRSafeZoneVolume on overlap exit */
	UFUNCTION(BlueprintCallable, Category = "NIR|SafeZone")
	void ExitSafeZone();

private:
	UFUNCTION()
	void HandleDecisionWeaponDrawRequested(bool bDraw);

	void RefreshWeaponVisual();
	void DestroySpawnedWeapon();
	USkeletalMeshComponent* ResolveOwnerMesh() const;

	UNPCDecisionComponent* SiblingDecision = nullptr;
};
