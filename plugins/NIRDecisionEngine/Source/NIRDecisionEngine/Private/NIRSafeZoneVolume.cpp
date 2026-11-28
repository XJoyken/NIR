// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NIRSafeZoneVolume.h"
#include "NPCDecisionComponent.h"
#include "NPCWeaponComponent.h"
#include "NIRDecisionEngineModule.h"

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
#include "Components/BoxComponent.h"
#endif

ANIRSafeZoneVolume::ANIRSafeZoneVolume()
{
	PrimaryActorTick.bCanEverTick = false;

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	ZoneBox = CreateDefaultSubobject<UBoxComponent>(TEXT("SafeZoneBox"));
	RootComponent = ZoneBox;
	ZoneBox->InitBoxExtent(DefaultBoxExtent);
	ZoneBox->SetCollisionProfileName(TEXT("OverlapAllDynamic"));
	ZoneBox->SetGenerateOverlapEvents(true);
	ZoneBox->SetCanEverAffectNavigation(false);
	ZoneBox->ShapeColor = FColor(64, 220, 128, 255);
	ZoneBox->SetLineThickness(3.0f);
#endif
}

void ANIRSafeZoneVolume::BeginPlay()
{
#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	Super::BeginPlay();
#else
	AActor::BeginPlay();
#endif

#if !(defined(NIR_IS_MOCK_TEST) && NIR_IS_MOCK_TEST)
	if (ZoneBox != nullptr)
	{
		ZoneBox->OnComponentBeginOverlap.AddDynamic(this, &ANIRSafeZoneVolume::HandleZoneBeginOverlap);
		ZoneBox->OnComponentEndOverlap.AddDynamic(this, &ANIRSafeZoneVolume::HandleZoneEndOverlap);

		// Immediately register NPCs and Player already standing inside the Safe Zone at level start
		TArray<AActor*> InitialOverlaps;
		ZoneBox->GetOverlappingActors(InitialOverlaps);
		for (AActor* Actor : InitialOverlaps)
		{
			if (Actor != nullptr && Actor != this)
			{
				NotifyActorEntered(Actor);
			}
		}
	}
#endif
}

void ANIRSafeZoneVolume::HandleZoneBeginOverlap(
	UPrimitiveComponent* OverlappedComp,
	AActor* OtherActor,
	UPrimitiveComponent* OtherComp,
	int32 OtherBodyIndex,
	bool bFromSweep,
	const FHitResult& SweepResult
)
{
	if (OtherActor != nullptr && OtherActor != this)
	{
		NotifyActorEntered(OtherActor);
	}
}

void ANIRSafeZoneVolume::HandleZoneEndOverlap(
	UPrimitiveComponent* OverlappedComp,
	AActor* OtherActor,
	UPrimitiveComponent* OtherComp,
	int32 OtherBodyIndex
)
{
	if (OtherActor != nullptr && OtherActor != this)
	{
		NotifyActorExited(OtherActor);
	}
}

void ANIRSafeZoneVolume::NotifyActorEntered(AActor* Actor)
{
	if (!Actor)
	{
		return;
	}

	if (UNPCDecisionComponent* DecisionComp = Actor->FindComponentByClass<UNPCDecisionComponent>())
	{
		DecisionComp->EnterSafeZone();
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("SafeZone [%s]: NPC '%s' ENTERED (count=%d)"),
			*ZoneName, *DecisionComp->NPCName, DecisionComp->SafeZoneOverlapCount);
	}

	if (UNPCWeaponComponent* WeaponComp = Actor->FindComponentByClass<UNPCWeaponComponent>())
	{
		WeaponComp->EnterSafeZone();
	}
}

void ANIRSafeZoneVolume::NotifyActorExited(AActor* Actor)
{
	if (!Actor)
	{
		return;
	}

	if (UNPCDecisionComponent* DecisionComp = Actor->FindComponentByClass<UNPCDecisionComponent>())
	{
		DecisionComp->ExitSafeZone();
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("SafeZone [%s]: NPC '%s' EXITED (count=%d)"),
			*ZoneName, *DecisionComp->NPCName, DecisionComp->SafeZoneOverlapCount);
	}

	if (UNPCWeaponComponent* WeaponComp = Actor->FindComponentByClass<UNPCWeaponComponent>())
	{
		WeaponComp->ExitSafeZone();
	}
}
