// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "NIRSafeZoneVolume.generated.h"

class UBoxComponent;
class UPrimitiveComponent;
struct FHitResult;

/**
 * Ready-to-place Safe Zone volume actor (Phase 5.1).
 * Drop into any level around peaceful areas (town square, tavern, merchant stall):
 *   - Automatically calls UNPCDecisionComponent::EnterSafeZone() / ExitSafeZone() for overlapping NPCs
 *     (including actors already inside the box on BeginPlay!).
 *   - Automatically updates UNPCWeaponComponent::EnterSafeZone() / ExitSafeZone() for the Player & NPCs.
 *   - Inside SafeZone, UNPCTransitionValidator blocks ATTACK_PRIMARY -> WARN_THREATEN / CALL_BACKUP.
 */
UCLASS(Blueprintable, ClassGroup = (NIR))
class NIRDECISIONENGINE_API ANIRSafeZoneVolume : public AActor
{
	GENERATED_BODY()

public:
	ANIRSafeZoneVolume();

	virtual void BeginPlay() override;

	/** Collision box defining the Safe Zone bounds */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NIR|SafeZone")
	UBoxComponent* ZoneBox = nullptr;

	/** Friendly name of this Safe Zone (e.g. "Городская площадь", "Лавка торговца") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|SafeZone")
	FString ZoneName = TEXT("Безопасная зона");

	/** Initial box half-extents in Unreal units (600x600x300 = 12m x 12m x 6m) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|SafeZone")
	FVector DefaultBoxExtent = FVector(600.0f, 600.0f, 300.0f);

private:
	UFUNCTION()
	void HandleZoneBeginOverlap(
		UPrimitiveComponent* OverlappedComp,
		AActor* OtherActor,
		UPrimitiveComponent* OtherComp,
		int32 OtherBodyIndex,
		bool bFromSweep,
		const FHitResult& SweepResult
	);

	UFUNCTION()
	void HandleZoneEndOverlap(
		UPrimitiveComponent* OverlappedComp,
		AActor* OtherActor,
		UPrimitiveComponent* OtherComp,
		int32 OtherBodyIndex
	);

	void NotifyActorEntered(AActor* Actor);
	void NotifyActorExited(AActor* Actor);
};
