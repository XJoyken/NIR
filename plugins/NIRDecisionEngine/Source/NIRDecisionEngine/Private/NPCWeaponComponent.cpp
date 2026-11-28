// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NPCWeaponComponent.h"
#include "NPCDecisionComponent.h"
#include "NIRDecisionEngineModule.h"

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
#include "Engine/World.h"
#include "GameFramework/Actor.h"
#include "GameFramework/Character.h"
#include "Components/SkeletalMeshComponent.h"
#endif

UNPCWeaponComponent::UNPCWeaponComponent()
{
	PrimaryComponentTick.bCanEverTick = false;
	HandSocketName = FName(TEXT("Socket_WeaponHand"));
	HolsterSocketName = FName(TEXT("Socket_WeaponHolster"));
	bHasWeapon = false;
	bWeaponDrawn = false;
	bAutoSyncWithDecisionComponent = true;
	bInSafeZone = false;
	SafeZoneOverlapCount = 0;
	SpawnedWeaponActor = nullptr;
	SiblingDecision = nullptr;
}

void UNPCWeaponComponent::BeginPlay()
{
	Super::BeginPlay();

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (AActor* Owner = GetOwner())
	{
		SiblingDecision = Owner->FindComponentByClass<UNPCDecisionComponent>();
		if (SiblingDecision != nullptr && bAutoSyncWithDecisionComponent)
		{
			bHasWeapon = SiblingDecision->bHasWeapon;
			bWeaponDrawn = bHasWeapon ? SiblingDecision->bWeaponDrawn : false;
			SiblingDecision->OnWeaponDrawRequested.AddDynamic(this, &UNPCWeaponComponent::HandleDecisionWeaponDrawRequested);
		}
	}
#endif

	if (!bHasWeapon)
	{
		bWeaponDrawn = false;
	}

	RefreshWeaponVisual();
}

void UNPCWeaponComponent::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	DestroySpawnedWeapon();
	Super::EndPlay(EndPlayReason);
}

USkeletalMeshComponent* UNPCWeaponComponent::ResolveOwnerMesh() const
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (ACharacter* Char = Cast<ACharacter>(GetOwner()))
	{
		return Char->GetMesh();
	}
	if (AActor* Owner = GetOwner())
	{
		return Owner->FindComponentByClass<USkeletalMeshComponent>();
	}
#endif
	return nullptr;
}

void UNPCWeaponComponent::DestroySpawnedWeapon()
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (SpawnedWeaponActor != nullptr)
	{
		SpawnedWeaponActor->Destroy();
		SpawnedWeaponActor = nullptr;
	}
#else
	SpawnedWeaponActor = nullptr;
#endif
}

void UNPCWeaponComponent::RefreshWeaponVisual()
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (!bHasWeapon)
	{
		DestroySpawnedWeapon();
		return;
	}

	UWorld* World = GetWorld();
	AActor* Owner = GetOwner();
	USkeletalMeshComponent* Mesh = ResolveOwnerMesh();
	if (!World || !Owner || !Mesh || !WeaponActorClass)
	{
		return;
	}

	if (SpawnedWeaponActor == nullptr)
	{
		FActorSpawnParameters SpawnParams;
		SpawnParams.Owner = Owner;
		SpawnParams.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
		SpawnedWeaponActor = World->SpawnActor<AActor>(WeaponActorClass, Owner->GetActorLocation(), Owner->GetActorRotation(), SpawnParams);
		if (SpawnedWeaponActor != nullptr)
		{
			// Disable collision on visual sword so it never interferes with NavMesh or voice LineTrace
			SpawnedWeaponActor->SetActorEnableCollision(false);
		}
	}

	if (SpawnedWeaponActor != nullptr)
	{
		const FName TargetSocket = bWeaponDrawn ? HandSocketName : HolsterSocketName;
		if (Mesh->DoesSocketExist(TargetSocket))
		{
			SpawnedWeaponActor->AttachToComponent(Mesh, FAttachmentTransformRules::SnapToTargetNotIncludingScale, TargetSocket);
		}
		else
		{
			UE_LOG(LogNIRDecisionEngine, Warning, TEXT("NPCWeaponComponent: Socket '%s' not found on mesh of '%s'. Attaching to root."),
				*TargetSocket.ToString(), *Owner->GetName());
			SpawnedWeaponActor->AttachToComponent(Mesh, FAttachmentTransformRules::SnapToTargetNotIncludingScale);
		}
	}
#endif
}

void UNPCWeaponComponent::SetHasWeapon(bool bNewHasWeapon)
{
	const bool bChanged = (bHasWeapon != bNewHasWeapon) || (!bNewHasWeapon && bWeaponDrawn);
	bHasWeapon = bNewHasWeapon;
	if (!bHasWeapon)
	{
		bWeaponDrawn = false;
	}

	if (SiblingDecision != nullptr && SiblingDecision->bHasWeapon != bHasWeapon)
	{
		SiblingDecision->SetHasWeapon(bHasWeapon);
	}

	RefreshWeaponVisual();

	if (bChanged)
	{
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCWeaponComponent: SetHasWeapon=%s, Drawn=%s"),
			bHasWeapon ? TEXT("YES") : TEXT("NO"), bWeaponDrawn ? TEXT("YES") : TEXT("NO"));
		OnWeaponStateChanged.Broadcast(bHasWeapon, bWeaponDrawn);
	}
}

bool UNPCWeaponComponent::DrawWeapon()
{
	if (!bHasWeapon)
	{
		return false;
	}
	if (bWeaponDrawn)
	{
		RefreshWeaponVisual();
		return true;
	}

	bWeaponDrawn = true;
	if (SiblingDecision != nullptr)
	{
		SiblingDecision->SetWeaponDrawn(true);
	}

	RefreshWeaponVisual();
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCWeaponComponent: Weapon DRAWN -> %s"), *HandSocketName.ToString());
	OnWeaponStateChanged.Broadcast(bHasWeapon, bWeaponDrawn);
	return true;
}

bool UNPCWeaponComponent::SheatheWeapon()
{
	if (!bWeaponDrawn)
	{
		RefreshWeaponVisual();
		return false;
	}

	bWeaponDrawn = false;
	if (SiblingDecision != nullptr)
	{
		SiblingDecision->SetWeaponDrawn(false);
	}

	RefreshWeaponVisual();
	UE_LOG(LogNIRDecisionEngine, Log, TEXT("NPCWeaponComponent: Weapon SHEATHED -> %s"), *HolsterSocketName.ToString());
	OnWeaponStateChanged.Broadcast(bHasWeapon, bWeaponDrawn);
	return true;
}

bool UNPCWeaponComponent::ToggleWeapon()
{
	if (!bHasWeapon)
	{
		return false;
	}
	return bWeaponDrawn ? SheatheWeapon() : DrawWeapon();
}

void UNPCWeaponComponent::ToggleHasWeapon()
{
	SetHasWeapon(!bHasWeapon);
}

void UNPCWeaponComponent::EnterSafeZone()
{
	const bool bWasInSafeZone = bInSafeZone;
	SafeZoneOverlapCount++;
	bInSafeZone = (SafeZoneOverlapCount > 0);
	if (bInSafeZone != bWasInSafeZone)
	{
		OnSafeZoneChanged.Broadcast(bInSafeZone);
	}
}

void UNPCWeaponComponent::ExitSafeZone()
{
	const bool bWasInSafeZone = bInSafeZone;
	SafeZoneOverlapCount = FMath::Max(0, SafeZoneOverlapCount - 1);
	bInSafeZone = (SafeZoneOverlapCount > 0);
	if (bInSafeZone != bWasInSafeZone)
	{
		OnSafeZoneChanged.Broadcast(bInSafeZone);
	}
}

void UNPCWeaponComponent::HandleDecisionWeaponDrawRequested(bool bDraw)
{
	if (bDraw)
	{
		DrawWeapon();
	}
	else
	{
		SheatheWeapon();
	}
}
