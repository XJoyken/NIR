// Copyright (c) 2026 NIR Project. All Rights Reserved.

#pragma once

#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "NPCDecisionTypes.h"
#include "NPCDialogueTypes.generated.h"

/**
 * Semantic events triggering contextual in-character NPC speech lines.
 * Values are append-only to keep serialized Data Assets stable.
 */
UENUM(BlueprintType)
enum class ENPCSpeechEvent : uint8
{
	Greeting_First = 0        UMETA(DisplayName = "Первое приветствие (Greeting_First)"),
	Greeting_Repeat = 1       UMETA(DisplayName = "Повторное приветствие (Greeting_Repeat)"),
	Farewell = 2              UMETA(DisplayName = "Прощание (Farewell)"),
	Gratitude_Reply = 3       UMETA(DisplayName = "Ответ на благодарность (Gratitude_Reply)"),
	Trade_Open = 4            UMETA(DisplayName = "Открытие торговли (Trade_Open)"),
	Trade_Refuse = 5          UMETA(DisplayName = "Отказ в торговле (Trade_Refuse)"),
	Quest_Offer = 6           UMETA(DisplayName = "Реплика на квест (Quest_Offer)"),
	Lore_Answer = 7           UMETA(DisplayName = "Ответ на лор/вопрос (Lore_Answer)"),
	Agree = 8                 UMETA(DisplayName = "Согласие (Agree)"),
	Refuse = 9                UMETA(DisplayName = "Отказ (Refuse)"),
	Warn = 10                 UMETA(DisplayName = "Предупреждение (Warn)"),
	Threat_Reaction_Fear = 11 UMETA(DisplayName = "Угроза: страх (Threat_Reaction_Fear)"),
	Threat_Reaction_Aggro = 12 UMETA(DisplayName = "Угроза: агрессия/бой (Threat_Reaction_Aggro)"),
	Call_Backup = 13          UMETA(DisplayName = "Зов стражи / подмоги (Call_Backup)"),
	Insult_Reply = 14         UMETA(DisplayName = "Ответ на оскорбление (Insult_Reply)"),
	Incomprehension = 15      UMETA(DisplayName = "Непонимание / DROP (Incomprehension)"),
	Idle_Bark = 16            UMETA(DisplayName = "Случайная фраза в простое (Idle_Bark)"),
	Player_Left = 17          UMETA(DisplayName = "Игрок ушёл (Player_Left)"),
	Weapon_Ready = 18         UMETA(DisplayName = "Доставание оружия (Weapon_Ready)"),
	Weapon_Sheathe = 19       UMETA(DisplayName = "Убирание оружия (Weapon_Sheathe)"),
	Flee_Start = 20           UMETA(DisplayName = "Начало побега (Flee_Start)"),
	Flee_Refuse_Stop = 21     UMETA(DisplayName = "Отказ остановиться в панике (Flee_Refuse_Stop)"),
	Player_Weapon_Drawn = 22  UMETA(DisplayName = "Игрок достал оружие (Player_Weapon_Drawn)"),
	SafeZone_Reminder = 23    UMETA(DisplayName = "Напоминание о безопасной зоне (SafeZone_Reminder)"),
	Calm_Down_Cautious = 24   UMETA(DisplayName = "Осторожное успокоение (Calm_Down_Cautious)"),
	Come_Closer = 25          UMETA(DisplayName = "Подойди ближе (Come_Closer)"),
	Attention_Call = 26       UMETA(DisplayName = "Оклик / «Да? Что?» (Attention_Call)"),
	Self_Introduction = 27    UMETA(DisplayName = "Кто ты / самопредставление (Self_Introduction)"),
	General_Reply = 28        UMETA(DisplayName = "Общий разговорный ответ (General_Reply)"),
	Question_Acknowledge = 29 UMETA(DisplayName = "Ответ на реплику-вопрос: «Понятно / Ясно» (Question_Acknowledge)")
};

/**
 * Editable identity profile for any NPC (works with built-in classes AND custom NPCs like blacksmiths/innkeepers).
 * Dialogue templates automatically substitute {Name}, {Role}, {Job}, and {Bio}.
 */
USTRUCT(BlueprintType)
struct FNPCIdentityProfile
{
	GENERATED_BODY()

	/** Personal name (e.g. "Томас", "Вальтер", "Лидия", "Генрих"). Falls back to DisplayName if empty. */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Identity")
	FText FirstName;

	/** Role / class description (e.g. "обычный горожанин", "местный торговец", "кузнец") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Identity")
	FText RoleTitle;

	/** Short occupation phrase (e.g. "живу здесь у площади", "торгую клинками и зельями") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Identity")
	FText Occupation;

	/** Optional 1-2 sentence personal bio / origin shown when asked about self */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Identity")
	FText ShortBio;

	bool HasAnyData() const
	{
		return !FirstName.IsEmpty() || !RoleTitle.IsEmpty() || !Occupation.IsEmpty() || !ShortBio.IsEmpty();
	}
};

/**
 * Single spoken line entry inside a Dialogue Data Asset.
 */
USTRUCT(BlueprintType)
struct FNPCDialogueLine
{
	GENERATED_BODY()

	/** Localized display text shown inside the speech bubble above the NPC's head */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	FText Text;

	/** Optional tone filter matching player's sentiment */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	ENPCSentiment PreferredTone = ENPCSentiment::Neutral;

	/** Enable filtering by PreferredTone */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	bool bUseToneFilter = false;

	/** Weighted random selection probability weight */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue", meta = (ClampMin = "0.01"))
	float Weight = 1.0f;

	/** Display duration in seconds (0 = automatic by text length: clamp(0.06 * len, 2.0, 7.0)) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue", meta = (ClampMin = "0.0", ClampMax = "20.0"))
	float DisplaySeconds = 0.0f;

	/** Visual mood tag for bubble border tint ("Neutral", "Friendly", "Threat", "Panic", "Trade") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	FName MoodTag = FName(TEXT("Neutral"));

	/** Optional SoundCue / voice clip identifier reserved for future TTS / voiceover */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	FName SoundCueName;

	/**
	 * Set true ONLY for closed/factual NPC questions where a short player answer ("Да", "Нет", "Проездом")
	 * naturally leads to a brief acknowledgment ("Понятно." / "Ясно.").
	 * Keep false for open requests like "Чем могу помочь?" or "Что нужно?".
	 */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	bool bExpectsShortAnswer = false;
};

/**
 * Collection of dialogue lines bound to a single ENPCSpeechEvent.
 */
USTRUCT(BlueprintType)
struct FNPCDialogueSet
{
	GENERATED_BODY()

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	ENPCSpeechEvent Event = ENPCSpeechEvent::Greeting_First;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	TArray<FNPCDialogueLine> Lines;

	/** Minimum seconds before this exact event can fire again */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue", meta = (ClampMin = "0.0"))
	float CooldownSeconds = 1.5f;

	/** Higher priority interrupts lower-priority lines (e.g. Flee/Threat=10, Dialogue=5, Idle=1) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	int32 Priority = 5;
};

/**
 * Data Asset containing all prepared dialogue lines for a specific NPC class & language.
 * Designers edit lines directly in UE Editor without recompiling C++.
 */
UCLASS(BlueprintType)
class NIRDECISIONENGINE_API UNPCDialogueData : public UPrimaryDataAsset
{
	GENERATED_BODY()

public:
	/** Character class that owns this dialogue catalog */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	ENPCCharacterClass CharacterClass = ENPCCharacterClass::Civilian;

	/** Language code ("ru" or "en") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	FString Language = TEXT("ru");

	/** Event-keyed line sets */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	TArray<FNPCDialogueSet> Sets;

	/** Fallback lines used if an event is missing from Sets */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Dialogue")
	TArray<FNPCDialogueLine> Fallback;
};

/**
 * Explicit Character Class Archetype Profile (Phase 3.0).
 * Binds an ENPCCharacterClass directly to its stats, default medieval weapon,
 * speech bubble nameplate color, backup alarm behavior, address keywords, and DialogueData.
 */
UCLASS(BlueprintType)
class NIRDECISIONENGINE_API UNPCArchetypeData : public UPrimaryDataAsset
{
	GENERATED_BODY()

public:
	/** Canonical character class */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Archetype")
	ENPCCharacterClass CharacterClass = ENPCCharacterClass::Civilian;

	/** Default name/title shown above the NPC's head (e.g. "Стражник", "Торговец") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Archetype")
	FText DefaultDisplayName;

	/** Accent color for the NPC's name header in WBP_NPCSpeechBubble */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Archetype")
	FLinearColor NameplateColor = FLinearColor(0.95f, 0.85f, 0.35f, 1.0f);

	/** Base personality & health traits applied on BeginPlay */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Archetype")
	FNPCGameState DefaultStats;

	/** Whether this class carries a weapon by default (maps to GameState.bIsNPCArmed) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Archetype")
	bool bHasWeaponByDefault = false;

	/** Prepared dialogue catalog strictly owned by this class */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Archetype")
	UNPCDialogueData* DialogueData = nullptr;

	/** If true, this class responds when nearby Civilians/Merchants raise CALL_BACKUP (e.g. Guard) */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Archetype")
	bool bRespondsToBackupAlarm = false;

	/** Keywords players can speak to directly address this class (e.g. "стражник", "торговец") */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Archetype")
	TArray<FString> AddressKeywords;

	/** Optional identity profile (name, role, occupation, bio) for "Кто ты?" self-introductions */
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "NIR|Archetype")
	FNPCIdentityProfile Identity;
};
