// Copyright (c) 2026 NIR Project. All Rights Reserved.
// Standalone C++ Unit Test & Verification Suite for NIRDecisionEngine Plugin.

#include "MockUE.h"
#include "../Source/NIRDecisionEngine/Public/NPCDecisionTypes.h"
#include "../Source/NIRDecisionEngine/Public/NPCDialogueTypes.h"
#include "../Source/NIRDecisionEngine/Public/NIRWordPieceTokenizer.h"
#include "../Source/NIRDecisionEngine/Public/NPCTransitionValidator.h"
#include "../Source/NIRDecisionEngine/Public/NIRBrainSubsystem.h"
#include "../Source/NIRDecisionEngine/Public/NPCDecisionComponent.h"
#include "../Source/NIRDecisionEngine/Public/NPCDiffusionWorker.h"
#include "../Source/NIRDecisionEngine/Public/NPCVoiceCaptureComponent.h"
#include "../Source/NIRDecisionEngine/Public/NPCDialogueComponent.h"
#include "../Source/NIRDecisionEngine/Public/NPCVoiceRouterComponent.h"
#include "../Source/NIRDecisionEngine/Public/NPCAnimationSetData.h"
#include "../Source/NIRDecisionEngine/Public/NPCActionExecutorComponent.h"
#include "../Source/NIRDecisionEngine/Public/NPCWeaponComponent.h"
#include "../Source/NIRDecisionEngine/Public/NIRSafeZoneVolume.h"
#include "../Source/NIRDecisionEngine/Public/NPCAnimInstance.h"

// Include implementation files for monolithic test compilation
#include "../Source/NIRDecisionEngine/Private/NIRWordPieceTokenizer.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCTransitionValidator.cpp"
#include "../Source/NIRDecisionEngine/Private/NIRBrainSubsystem.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCDecisionComponent.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCDiffusionWorker.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCVoiceCaptureComponent.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCDialogueComponent.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCDialogueBuiltInBank.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCVoiceRouterComponent.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCActionExecutorComponent.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCWeaponComponent.cpp"
#include "../Source/NIRDecisionEngine/Private/NIRSafeZoneVolume.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCAnimInstance.cpp"


static int g_PassedTests = 0;
static int g_FailedTests = 0;

#define TEST_ASSERT(cond, msg) \
	do { \
		if (cond) { \
			g_PassedTests++; \
		} else { \
			g_FailedTests++; \
			std::wcerr << L"[FAIL] Line " << __LINE__ << L": " << msg << std::endl; \
		} \
	} while(0)

void Test_UnarmedAttackValidation()
{
	std::wcout << L"Running Test_UnarmedAttackValidation..." << std::endl;

	FNPCGameState State;
	State.bIsNPCArmed = false;
	State.bIsPlayerArmed = true;
	State.bInSafeZone = false;
	State.NPCCourage = 0.85f;      // >= 0.70
	State.NPCAggression = 0.80f;   // >= 0.75
	State.DistanceToPlayer = 2.0f; // <= 3.0m

	FNPCPlan Plan;
	Plan.DetectedIntent = ENPCIntent::Threat;
	Plan.DetectedSentiment = ENPCSentiment::Aggressive;
	Plan.NLUConfidence = 0.95f;
	Plan.bIsFallback = false;

	for (int32 i = 0; i < 4; ++i)
	{
		FNPCDecisionStep Step;
		Step.Action = ENPCActionType::ATTACK_PRIMARY;
		Step.Confidence = 0.9f;
		Plan.Steps.Add(Step);
	}

	FNPCPlan Validated = UNPCTransitionValidator::ValidateAndMaskPlan(Plan, State, 0.45f);

	// Steps 0, 1, 2 must NOT be ATTACK_PRIMARY (remapped to WARN_THREATEN for brave unarmed)
	TEST_ASSERT(Validated.Steps[0].Action == ENPCActionType::WARN_THREATEN, L"Step 0 should be remapped to WARN_THREATEN");
	TEST_ASSERT(Validated.Steps[0].bWasMasked == true, L"Step 0 should be flagged as masked");
	TEST_ASSERT(Validated.Steps[1].Action == ENPCActionType::WARN_THREATEN, L"Step 1 should be remapped to WARN_THREATEN");
	TEST_ASSERT(Validated.Steps[2].Action == ENPCActionType::WARN_THREATEN, L"Step 2 should be remapped to WARN_THREATEN");

	// Step 3 MUST allow ATTACK_PRIMARY (bare-fist punch for brave unarmed under threat)
	TEST_ASSERT(Validated.Steps[3].Action == ENPCActionType::ATTACK_PRIMARY, L"Step 3 MUST allow ATTACK_PRIMARY");
	TEST_ASSERT(Validated.Steps[3].bWasMasked == false, L"Step 3 was not masked");

	// Now test when distance > 3.0m (4.0m)
	State.DistanceToPlayer = 4.0f;
	FNPCPlan ValidatedDist = UNPCTransitionValidator::ValidateAndMaskPlan(Plan, State, 0.45f);
	TEST_ASSERT(ValidatedDist.Steps[3].Action == ENPCActionType::WARN_THREATEN, L"Step 3 at 4m must be remapped to WARN_THREATEN");

	// Test Unreal Engine distance in centimeters (200.0 cm = 2.0m, must allow ATTACK_PRIMARY)
	State.DistanceToPlayer = 200.0f;
	FNPCPlan ValidatedCm = UNPCTransitionValidator::ValidateAndMaskPlan(Plan, State, 0.45f);
	TEST_ASSERT(ValidatedCm.Steps[3].Action == ENPCActionType::ATTACK_PRIMARY, L"Step 3 at 200 cm (2m) MUST allow ATTACK_PRIMARY");

	// Test Unreal Engine distance in centimeters (400.0 cm = 4.0m, must remap)
	State.DistanceToPlayer = 400.0f;
	FNPCPlan ValidatedCmFar = UNPCTransitionValidator::ValidateAndMaskPlan(Plan, State, 0.45f);
	TEST_ASSERT(ValidatedCmFar.Steps[3].Action == ENPCActionType::WARN_THREATEN, L"Step 3 at 400 cm (4m) must be remapped to WARN_THREATEN");

	// Test when in safe zone
	State.DistanceToPlayer = 2.0f;
	State.bInSafeZone = true;
	FNPCPlan ValidatedSafe = UNPCTransitionValidator::ValidateAndMaskPlan(Plan, State, 0.45f);
	TEST_ASSERT(ValidatedSafe.Steps[3].Action == ENPCActionType::CALL_BACKUP, L"Step 3 in safe zone must call backup");

	// Test when courage < 0.70 (e.g. 0.60)
	State.bInSafeZone = false;
	State.NPCCourage = 0.60f;
	FNPCPlan ValidatedCourage = UNPCTransitionValidator::ValidateAndMaskPlan(Plan, State, 0.45f);
	TEST_ASSERT(ValidatedCourage.Steps[3].Action == ENPCActionType::WARN_THREATEN, L"Step 3 moderate courage must be remapped");

	// Test when coward (courage < 0.40)
	State.NPCCourage = 0.20f;
	FNPCPlan ValidatedCoward = UNPCTransitionValidator::ValidateAndMaskPlan(Plan, State, 0.45f);
	TEST_ASSERT(ValidatedCoward.Steps[0].Action == ENPCActionType::SURRENDER_COWER, L"Step 0 coward should surrender");
	TEST_ASSERT(ValidatedCoward.Steps[3].Action == ENPCActionType::FLEE, L"Step 3 coward should flee");
}

void Test_UnarmedWeaponActionsStrictlyForbidden()
{
	std::wcout << L"Running Test_UnarmedWeaponActionsStrictlyForbidden..." << std::endl;

	FNPCGameState State;
	State.bIsNPCArmed = false;
	State.bIsPlayerArmed = true;
	State.NPCCourage = 0.85f;
	State.NPCAggression = 0.80f;
	State.DistanceToPlayer = 2.0f;

	FNPCPlan Plan;
	Plan.DetectedIntent = ENPCIntent::Threat;
	Plan.DetectedSentiment = ENPCSentiment::Aggressive;
	Plan.NLUConfidence = 0.95f;

	// Place READY_WEAPON and SHEATHE_WEAPON across all steps
	Plan.Steps.Add(FNPCDecisionStep{ ENPCActionType::READY_WEAPON });
	Plan.Steps.Add(FNPCDecisionStep{ ENPCActionType::SHEATHE_WEAPON });
	Plan.Steps.Add(FNPCDecisionStep{ ENPCActionType::READY_WEAPON });
	Plan.Steps.Add(FNPCDecisionStep{ ENPCActionType::SHEATHE_WEAPON });

	FNPCPlan Validated = UNPCTransitionValidator::ValidateAndMaskPlan(Plan, State, 0.45f);

	for (int32 i = 0; i < 4; ++i)
	{
		TEST_ASSERT(Validated.Steps[i].Action != ENPCActionType::READY_WEAPON, L"READY_WEAPON must never appear for unarmed");
		TEST_ASSERT(Validated.Steps[i].Action != ENPCActionType::SHEATHE_WEAPON, L"SHEATHE_WEAPON must never appear for unarmed");
		TEST_ASSERT(Validated.Steps[i].bWasMasked == true, L"Weapon actions must be masked");
	}

	TEST_ASSERT(Validated.Steps[0].Action == ENPCActionType::STEP_BACK, L"READY_WEAPON with armed player remapped to STEP_BACK");
	TEST_ASSERT(Validated.Steps[1].Action == ENPCActionType::IDLE, L"SHEATHE_WEAPON remapped to IDLE");
}

void Test_BuildSafeFallbackPlan()
{
	std::wcout << L"Running Test_BuildSafeFallbackPlan..." << std::endl;

	// Case 1: Armed threat, brave armed NPC
	FNPCGameState StateArmedBrave;
	StateArmedBrave.bIsPlayerArmed = true;
	StateArmedBrave.bIsNPCArmed = true;
	StateArmedBrave.NPCCourage = 0.8f;

	FNPCPlan FallbackArmed = UNPCTransitionValidator::BuildSafeFallback(StateArmedBrave);
	TEST_ASSERT(FallbackArmed.bIsFallback == true, L"Fallback flag must be true");
	TEST_ASSERT(FallbackArmed.Steps.Num() == 4, L"Must have 4 steps");
	TEST_ASSERT(FallbackArmed.Steps[0].Action == ENPCActionType::READY_WEAPON, L"Step 0: READY_WEAPON");
	TEST_ASSERT(FallbackArmed.Steps[1].Action == ENPCActionType::WARN_THREATEN, L"Step 1: WARN_THREATEN");
	TEST_ASSERT(FallbackArmed.Steps[2].Action == ENPCActionType::STEP_BACK, L"Step 2: STEP_BACK");
	TEST_ASSERT(FallbackArmed.Steps[3].Action == ENPCActionType::LOOK_AT_PLAYER, L"Step 3: LOOK_AT_PLAYER");
	for (int32 i = 0; i < 4; ++i)
	{
		TEST_ASSERT(FallbackArmed.Steps[i].Confidence == 0.85f, L"Fallback confidence must be 0.85f");
		TEST_ASSERT(FallbackArmed.Steps[i].EstimatedDurationSec == UNPCTransitionValidator::GetActionDuration(FallbackArmed.Steps[i].Action), L"Duration match");
		TEST_ASSERT(FallbackArmed.Steps[i].ActionProbabilities.Num() == 16, L"Fallback step must have 16 action probabilities");
	}

	// Drop plan preservation test: ValidateAndMaskPlan must NEVER overwrite bIsDrop to false!
	FNPCPlan DropPlanInput;
	DropPlanInput.bIsDrop = true;
	DropPlanInput.DropReason = TEXT("Test drop preservation");
	FNPCPlan PreservedDropPlan = UNPCTransitionValidator::ValidateAndMaskPlan(DropPlanInput, StateArmedBrave, 0.45f);
	TEST_ASSERT(PreservedDropPlan.bIsDrop == true, L"ValidateAndMaskPlan must preserve bIsDrop flag");

	// Case 2: Armed threat, unarmed or coward NPC
	FNPCGameState StateUnarmedCoward;
	StateUnarmedCoward.bIsPlayerArmed = true;
	StateUnarmedCoward.bIsNPCArmed = false;
	StateUnarmedCoward.NPCCourage = 0.2f;

	FNPCPlan FallbackPanic = UNPCTransitionValidator::BuildSafeFallback(StateUnarmedCoward);
	TEST_ASSERT(FallbackPanic.Steps[0].Action == ENPCActionType::SURRENDER_COWER, L"Step 0: SURRENDER_COWER");
	TEST_ASSERT(FallbackPanic.Steps[1].Action == ENPCActionType::STEP_BACK, L"Step 1: STEP_BACK");
	TEST_ASSERT(FallbackPanic.Steps[2].Action == ENPCActionType::CALL_BACKUP, L"Step 2: CALL_BACKUP");
	TEST_ASSERT(FallbackPanic.Steps[3].Action == ENPCActionType::FLEE, L"Step 3: FLEE");

	// Case 3: Peaceful fallback
	FNPCGameState StatePeaceful;
	StatePeaceful.bIsPlayerArmed = false;
	StatePeaceful.ReputationWithPlayer = 0.5f;

	FNPCPlan FallbackPeaceful = UNPCTransitionValidator::BuildSafeFallback(StatePeaceful);
	TEST_ASSERT(FallbackPeaceful.Steps[0].Action == ENPCActionType::LOOK_AT_PLAYER, L"Step 0: LOOK_AT_PLAYER");
	TEST_ASSERT(FallbackPeaceful.Steps[1].Action == ENPCActionType::TALK_GESTURE, L"Step 1: TALK_GESTURE");
	TEST_ASSERT(FallbackPeaceful.Steps[2].Action == ENPCActionType::AGREE_NOD, L"Step 2: AGREE_NOD");
	TEST_ASSERT(FallbackPeaceful.Steps[3].Action == ENPCActionType::IDLE, L"Step 3: IDLE");
}

void Test_Tier1PreGate()
{
	std::wcout << L"Running Test_Tier1PreGate..." << std::endl;

	FString Reason;

	// 1. Empty / whitespace
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT(""), Reason) == true, L"Empty string must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("   "), Reason) == true, L"Spaces must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("\t\n"), Reason) == true, L"Tabs/newlines must drop");

	// 2. Pure digits or punctuation
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("123456"), Reason) == true, L"Digits only must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("...???\\?!"), Reason) == true, L"Punctuation only must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("/\\//"), Reason) == true, L"Slashes must drop");

	// 3. Bad prefix symbol followed by letters
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("\\ЗЦШНУЕфяьыс"), Reason) == true, L"Prefix backslash must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT(";hello"), Reason) == true, L"Prefix semicolon must drop");

	// 4. Special symbols / punctuation inside alphabetic word without space
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("w;ole"), Reason) == true, L"Embedded semicolon must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("test_word"), Reason) == true, L"Embedded underscore must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("foo/bar"), Reason) == true, L"Embedded slash must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("hello~world"), Reason) == true, L"Embedded tilde must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("asdf?ghjk"), Reason) == true, L"Embedded question mark must drop");

	// 5. Words longer than 5 symbols without vowels
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("фвпрлдтс"), Reason) == true, L"Cyrillic vowelless long word must drop");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("qwrtps"), Reason) == true, L"Latin vowelless long word must drop");

	// 6. Natural human speech & typos MUST PASS
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("првет"), Reason) == false, L"Typo 'првет' must pass");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("здарова"), Reason) == false, L"Typo 'здарова' must pass");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("покажи тавары"), Reason) == false, L"Typo 'покажи тавары' must pass");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("здравствуйте"), Reason) == false, L"'здравствуйте' must pass");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("Do not move or I will shoot you right now!"), Reason) == false, L"English utterance must pass");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("привет\tдруг"), Reason) == false, L"Tab separated words must pass");

	// 7. Roleplay emotes with asterisks (*actions*) MUST PASS (plan/spell-check.md)
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("*смотрит* привет"), Reason) == false, L"Roleplay with asterisks '*смотрит* привет' must pass");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("*улыбается* Добрый день, путник!"), Reason) == false, L"Roleplay smile must pass");
	TEST_ASSERT(UNPCDecisionComponent::ValidateSpeechPreGate(TEXT("*достает меч* Ты покойник!"), Reason) == false, L"Roleplay threat emote must pass");
}

void Test_ViolenceWordsAndSentimentAwareDrop()
{
	std::wcout << L"Running Test_ViolenceWordsAndSentimentAwareDrop..." << std::endl;

	// Violence words detection
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("я тебя убью")) == true, L"Violence detected: убью");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("прирежу прямо здесь")) == true, L"Violence detected: прирежу");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("нож промеж лопаток")) == true, L"Violence detected: нож промеж лопаток");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("Ты хочешь, чтоб я тебе грохнул?")) == true, L"Violence detected: грохнул");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("я тебя прикончу")) == true, L"Violence detected: прикончу");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("я тебя прибью")) == true, L"Violence detected: прибью");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("я тебя разорву")) == true, L"Violence detected: разорву");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("i will kill you")) == true, L"Violence detected: kill you");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("slit your throat")) == true, L"Violence detected: slit your throat");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("покажи товары пожалуйста")) == false, L"No violence in trade");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("скажи маме своей спасибо, что такого дибила родила")) == false, L"Insult without direct violence");

	// Component sentiment-aware drop simulation
	UNPCDecisionComponent Comp;
	Comp.GameState.DistanceToPlayer = 2.0f;

	// Aggressive physical threat: "Ты хочешь, чтоб я тебе грохнул?": sentiment=Aggressive, intent=Other, has violence -> resolves to Threat, MUST NOT DROP!
	Comp.RequestDecisionFromSpeech(
		TEXT("Ты хочешь, чтоб я тебе грохнул?"),
		ENPCIntent::Other,
		ENPCSentiment::Aggressive,
		0.48f,
		0.01f
	);
	TEST_ASSERT(Comp.CurrentPlan.bIsDrop == false, L"Phrase 'Ты хочешь, чтоб я тебе грохнул?' must NOT drop");
	TEST_ASSERT(Comp.CurrentPlan.DetectedIntent == ENPCIntent::Threat, L"Phrase 'Ты хочешь, чтоб я тебе грохнул?' must resolve to Threat");

	// Aggressive insult: sentiment=Aggressive, intent=Other -> MUST NOT DROP!
	Comp.RequestDecisionFromSpeech(
		TEXT("скажи маме своей спасибо, что такого дибила родила"),
		ENPCIntent::Other,
		ENPCSentiment::Aggressive,
		0.65f, // low confidence
		0.15f  // low margin
	);
	TEST_ASSERT(Comp.CurrentPlan.bIsDrop == false, L"Aggressive insult must NOT drop");

	// Aggressive trade intent preservation: sentiment=Aggressive, intent=Trade -> MUST NOT DROP!
	UNPCDecisionComponent CompTrade;
	CompTrade.GameState.DistanceToPlayer = 2.0f;
	CompTrade.RequestDecisionFromSpeech(
		TEXT("покажи свои товары, живо!"),
		ENPCIntent::Trade,
		ENPCSentiment::Aggressive,
		0.70f,
		0.50f
	);
	TEST_ASSERT(CompTrade.CurrentPlan.bIsDrop == false, L"Aggressive trade intent must NOT drop");

	// Aggressive physical threat: sentiment=Aggressive, intent=Other, has violence -> resolves to Threat, MUST NOT DROP!
	Comp.RequestDecisionFromSpeech(
		TEXT("я тебя прирежу прямо сейчас"),
		ENPCIntent::Other,
		ENPCSentiment::Aggressive,
		0.60f,
		0.10f
	);
	TEST_ASSERT(Comp.CurrentPlan.bIsDrop == false, L"Aggressive violence must NOT drop");

	// Neutral low confidence & margin -> MUST DROP!
	Comp.RequestDecisionFromSpeech(
		TEXT("случайный разговор непонятно о чем"),
		ENPCIntent::Other,
		ENPCSentiment::Neutral,
		0.50f, // < 0.80
		0.20f  // < 0.55
	);
	TEST_ASSERT(Comp.CurrentPlan.bIsDrop == true, L"Low confidence neutral speech must drop");
	TEST_ASSERT(Comp.CurrentPlan.IncomprehensionReply.Len() > 0, L"Incomprehension reply must be populated");
	TEST_ASSERT(Comp.CurrentPlan.Steps.Num() == 1, L"Drop plan has 1 gesture step");

	// De Morgan's Law Case A: High confidence (0.85 >= 0.80) BUT low margin (0.10 < 0.55) -> MUST DROP!
	UNPCDecisionComponent CompHighConfLowMargin;
	CompHighConfLowMargin.RequestDecisionFromSpeech(
		TEXT("спорная фраза между двумя классами"),
		ENPCIntent::Other,
		ENPCSentiment::Neutral,
		0.85f,
		0.10f
	);
	TEST_ASSERT(CompHighConfLowMargin.CurrentPlan.bIsDrop == true, L"Neutral speech with low margin (0.10) must drop");

	// De Morgan's Law Case B: Low confidence (0.52 < 0.75) EVEN WITH high margin (0.60 >= 0.45) -> MUST DROP!
	UNPCDecisionComponent CompLowConfHighMargin;
	CompLowConfHighMargin.RequestDecisionFromSpeech(
		TEXT("неуверенная речь но без конкурентов"),
		ENPCIntent::Other,
		ENPCSentiment::Neutral,
		0.52f,
		0.60f
	);
	TEST_ASSERT(CompLowConfHighMargin.CurrentPlan.bIsDrop == true, L"Neutral speech with low confidence (0.52) must drop");

	// Calibrated 75% / 45% Voice Threshold Check: 79.1% conf & 58.6% margin MUST PASS, 70% conf & 40% margin MUST DROP!
	UNPCDecisionComponent CompVoicePass;
	CompVoicePass.RequestDecisionFromSpeech(
		TEXT("Ну давай пока!"),
		ENPCIntent::Farewell,
		ENPCSentiment::Friendly,
		0.791f,
		0.586f
	);
	TEST_ASSERT(CompVoicePass.CurrentPlan.bIsDrop == false, L"Colloquial voice farewell (79.1% / 58.6%) passes 75% / 45% gate");

	UNPCDecisionComponent CompVoiceOODDrop;
	CompVoiceOODDrop.RequestDecisionFromSpeech(
		TEXT("погода сегодня облачная"),
		ENPCIntent::Other,
		ENPCSentiment::Neutral,
		0.69f,
		0.43f
	);
	TEST_ASSERT(CompVoiceOODDrop.CurrentPlan.bIsDrop == true, L"OOD phrase (69% / 43%) still drops at 75% / 45% gate");
}

void Test_IncomprehensionReplies()
{
	std::wcout << L"Running Test_IncomprehensionReplies..." << std::endl;

	FString GuardReply = UNPCDecisionComponent::GetIncomprehensionReply(TEXT("Стражник"), TEXT("ru"));
	TEST_ASSERT(GuardReply == TEXT("Говори внятно, гражданин, не трать мое время."), L"Guard RU reply");

	FString BanditReply = UNPCDecisionComponent::GetIncomprehensionReply(TEXT("Бандит"), TEXT("ru"));
	TEST_ASSERT(BanditReply == TEXT("Че ты там промямлил? Язык проглотил?"), L"Bandit RU reply");

	FString MerchantReply = UNPCDecisionComponent::GetIncomprehensionReply(TEXT("Торговец"), TEXT("ru"));
	TEST_ASSERT(MerchantReply == TEXT("Я не разбираю твоего бормотания, говори толком — покупать будешь?"), L"Merchant RU reply");

	FString BossReply = UNPCDecisionComponent::GetIncomprehensionReply(TEXT("Босс"), TEXT("ru"));
	TEST_ASSERT(BossReply == TEXT("Ты что-то невнятное прохрипел. Повтори нормально, если жить надоело."), L"Boss RU reply");

	FString CivReply = UNPCDecisionComponent::GetIncomprehensionReply(TEXT("Горожанин"), TEXT("ru"));
	TEST_ASSERT(CivReply == TEXT("Я тебя не понял... Ты в порядке?"), L"Civilian RU reply");

	// English replies
	FString GuardEn = UNPCDecisionComponent::GetIncomprehensionReply(TEXT("Guard"), TEXT("en"));
	TEST_ASSERT(GuardEn == TEXT("Speak clearly, citizen, do not waste my time."), L"Guard EN reply");
}

void Test_VoiceCapture_PushToTalk()
{
	std::wcout << L"Running Test_VoiceCapture_PushToTalk..." << std::endl;

	UNPCVoiceCaptureComponent VoiceComp;
	TEST_ASSERT(VoiceComp.GetInputMode() == EVoiceInputMode::PushToTalk, L"Default input mode is PTT");
	TEST_ASSERT(!VoiceComp.IsCapturingVoice(), L"Not capturing initially");

	bool bCaptureStateChanged = false;
	bool bStateVal = false;
	VoiceComp.OnCaptureStateChanged.AddLambda([&](bool bCapturing) {
		bCaptureStateChanged = true;
		bStateVal = bCapturing;
	});

	// Start PTT
	VoiceComp.StartVoiceCapture();
	TEST_ASSERT(VoiceComp.IsCapturingVoice(), L"PTT capturing started");
	TEST_ASSERT(bCaptureStateChanged && bStateVal, L"OnCaptureStateChanged fired true");

	// Ingest 16000 samples of mock speech (sine wave at 440 Hz)
	TArray<float> SpeechSamples;
	SpeechSamples.SetNum(16000);
	for (int32 i = 0; i < 16000; ++i)
	{
		SpeechSamples[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * i / 16000.0f);
	}
	VoiceComp.IngestAudioSamples(SpeechSamples);
	TEST_ASSERT(VoiceComp.GetBufferedSampleCount() == 16000, L"16000 samples buffered");

	bool bTranscribedFired = false;
	FString TranscribedText;
	VoiceComp.OnVoiceTranscribed.AddLambda([&](const FString& Text) {
		bTranscribedFired = true;
		TranscribedText = Text;
	});

	// Release PTT
	VoiceComp.StopVoiceCapture();
	TEST_ASSERT(!VoiceComp.IsCapturingVoice(), L"PTT capturing stopped");
	TEST_ASSERT(bTranscribedFired, L"OnVoiceTranscribed delegate fired");
	TEST_ASSERT(!TranscribedText.IsEmpty(), L"Transcribed text is not empty");
	TEST_ASSERT(VoiceComp.LastRecognizedText == TranscribedText, L"LastRecognizedText updated");
}

void Test_VoiceCapture_ToggleRecord()
{
	std::wcout << L"Running Test_VoiceCapture_ToggleRecord..." << std::endl;

	UNPCVoiceCaptureComponent VoiceComp;
	VoiceComp.SetInputMode(EVoiceInputMode::ToggleRecord);
	TEST_ASSERT(VoiceComp.GetInputMode() == EVoiceInputMode::ToggleRecord, L"Mode set to ToggleRecord");

	// First toggle: start
	VoiceComp.ToggleVoiceCapture();
	TEST_ASSERT(VoiceComp.IsCapturingVoice(), L"Toggle click 1 starts capture");

	// Ingest speech audio
	TArray<float> SpeechSamples;
	SpeechSamples.SetNum(16000);
	for (int32 i = 0; i < 16000; ++i)
	{
		SpeechSamples[i] = 0.3f * std::sin(2.0f * 3.14159265f * 220.0f * i / 16000.0f);
	}
	VoiceComp.IngestAudioSamples(SpeechSamples);

	bool bTranscribed = false;
	FString Recognized;
	VoiceComp.OnVoiceTranscribed.AddLambda([&](const FString& Text) {
		bTranscribed = true;
		Recognized = Text;
	});

	// Second toggle: stop and transcribe
	VoiceComp.ToggleVoiceCapture();
	TEST_ASSERT(!VoiceComp.IsCapturingVoice(), L"Toggle click 2 stops capture");
	TEST_ASSERT(bTranscribed, L"OnVoiceTranscribed fired on toggle stop");
	TEST_ASSERT(VoiceComp.GetBufferedSampleCount() == 0, L"Buffer emptied after transcription");
}

void Test_VoiceCapture_DecisionIntegration()
{
	std::wcout << L"Running Test_VoiceCapture_DecisionIntegration..." << std::endl;

	UNPCDecisionComponent DecisionComp;
	DecisionComp.NPCName = TEXT("Торговец");

	UNPCVoiceCaptureComponent VoiceComp;
	VoiceComp.TargetDecisionComponent = &DecisionComp;
	VoiceComp.bAutoForwardToDecision = true;

	// 1. Test near-silent audio (RMS < 0.001) -> yields empty string, not forwarded
	VoiceComp.StartVoiceCapture();
	TArray<float> SilentSamples;
	SilentSamples.SetNum(16000);
	for (int32 i = 0; i < 16000; ++i) SilentSamples[i] = 0.0f;
	VoiceComp.IngestAudioSamples(SilentSamples);

	VoiceComp.StopVoiceCapture();
	TEST_ASSERT(VoiceComp.LastRecognizedText.IsEmpty(), L"Silent audio yields empty transcription");
	TEST_ASSERT(!DecisionComp.bIsThinking, L"Silent audio does not trigger thinking");

	// 2. Test valid speech audio -> auto-forwarded to UNPCDecisionComponent
	VoiceComp.StartVoiceCapture();
	TArray<float> ValidSamples;
	ValidSamples.SetNum(16000);
	for (int32 i = 0; i < 16000; ++i)
	{
		ValidSamples[i] = 0.2f * std::sin(2.0f * 3.14159265f * 350.0f * i / 16000.0f);
	}
	VoiceComp.IngestAudioSamples(ValidSamples);

	VoiceComp.StopVoiceCapture();
	TEST_ASSERT(!VoiceComp.LastRecognizedText.IsEmpty(), L"Valid speech transcribed");
	TEST_ASSERT(DecisionComp.CurrentPlan.Steps.Num() == 4, L"Decision component generated 4-step trajectory from speech!");

	// 3. Test Direct Threat Voice input routing (Violence words detection)
	VoiceComp.OnTranscriptionCompleted(TEXT("Отдай все деньги или я тебя прирежу!"));
	TEST_ASSERT(VoiceComp.LastRecognizedText.Contains(TEXT("прирежу")), L"Threat text saved");
	TEST_ASSERT(DecisionComp.CurrentPlan.Steps.Num() == 4, L"Threat speech generated 4-step tactical plan");

	// 4. Test Trade Voice input routing
	VoiceComp.OnTranscriptionCompleted(TEXT("Здравствуйте! У вас есть интересные товары на продажу?"));
	TEST_ASSERT(VoiceComp.LastRecognizedText.Contains(TEXT("товары")), L"Trade text saved");
	TEST_ASSERT(DecisionComp.CurrentPlan.Steps.Num() == 4, L"Trade speech generated 4-step tactical plan");
}

void Test_VoiceCapture_AntiHallucination_Phase1()
{
	std::wcout << L"Running Test_VoiceCapture_AntiHallucination_Phase1..." << std::endl;

	// 0. Defaults check
	UNPCVoiceCaptureComponent VoiceComp;
	TEST_ASSERT(VoiceComp.ModelPath.Contains(TEXT("ggml-base.bin")), L"Default Whisper model is ggml-base.bin");
	TEST_ASSERT(VoiceComp.Language == TEXT("ru"), L"Default language is fixed 'ru'");
	TEST_ASSERT(VoiceComp.bEnableAntiHallucination == true, L"Anti-hallucination enabled by default");
	TEST_ASSERT(VoiceComp.bEnableSileroVAD == true, L"Silero VAD enabled by default");

	// ---- Layer 1: Audio Energy + ZCR VAD Tests ----
	TArray<float> Trimmed;
	float ActiveRMS = 0.0f;
	FString RejectReason;

	// 1a. Quiet room / fan noise (RMS ~ 0.005 < 0.015) -> must be rejected
	TArray<float> FanNoise;
	FanNoise.SetNum(16000);
	for (int32 i = 0; i < 16000; ++i)
	{
		FanNoise[i] = 0.006f * std::sin(2.0f * 3.14159265f * 300.0f * i / 16000.0f);
	}
	TEST_ASSERT(!UNPCVoiceCaptureComponent::AnalyzeAndTrimSpeechAudio(FanNoise, Trimmed, ActiveRMS, RejectReason),
		L"Low-level fan noise must be rejected by Layer 1 VAD");

	// 1b. Brief mechanical key click / mic tap (100 ms pulse < 250 ms minimum) -> must be rejected
	TArray<float> KeyClick;
	KeyClick.SetNum(16000);
	for (int32 i = 0; i < 16000; ++i) KeyClick[i] = 0.0f;
	for (int32 i = 4000; i < 5600; ++i) // 100 ms
	{
		KeyClick[i] = 0.25f * std::sin(2.0f * 3.14159265f * 350.0f * i / 16000.0f);
	}
	TEST_ASSERT(!UNPCVoiceCaptureComponent::AnalyzeAndTrimSpeechAudio(KeyClick, Trimmed, ActiveRMS, RejectReason),
		L"Short 100 ms key-click/tap must be rejected (< 250 ms active speech)");

	// 1c. High-frequency static/hiss (alternating +0.1/-0.1 -> ZCR = 1.0 > 0.42) -> must be rejected
	TArray<float> HissNoise;
	HissNoise.SetNum(16000);
	for (int32 i = 0; i < 16000; ++i)
	{
		HissNoise[i] = (i % 2 == 0) ? 0.1f : -0.1f;
	}
	TEST_ASSERT(!UNPCVoiceCaptureComponent::AnalyzeAndTrimSpeechAudio(HissNoise, Trimmed, ActiveRMS, RejectReason),
		L"High-ZCR hiss/static noise must be rejected");

	// 1d. Constant DC offset (+0.3) -> must be rejected after DC removal
	TArray<float> DcOnly;
	DcOnly.SetNum(16000);
	for (int32 i = 0; i < 16000; ++i) DcOnly[i] = 0.3f;
	TEST_ASSERT(!UNPCVoiceCaptureComponent::AnalyzeAndTrimSpeechAudio(DcOnly, Trimmed, ActiveRMS, RejectReason),
		L"Pure DC offset must be rejected");

	// 1e. Valid 0.6s voice-band speech inside 2.0s recording -> accepted & trimmed shorter than original
	TArray<float> ValidUtterance;
	ValidUtterance.SetNum(32000);
	for (int32 i = 0; i < 32000; ++i) ValidUtterance[i] = 0.0f;
	for (int32 i = 10000; i < 19600; ++i) // 0.6s of 320 Hz voice signal
	{
		ValidUtterance[i] = 0.20f * std::sin(2.0f * 3.14159265f * 320.0f * i / 16000.0f);
	}
	TEST_ASSERT(UNPCVoiceCaptureComponent::AnalyzeAndTrimSpeechAudio(ValidUtterance, Trimmed, ActiveRMS, RejectReason),
		L"Valid 0.6s speech must pass Layer 1 VAD");
	TEST_ASSERT(Trimmed.Num() > 9000 && Trimmed.Num() < 20000, L"Leading & trailing silence must be trimmed");
	TEST_ASSERT(ActiveRMS > 0.10f && ActiveRMS < 0.20f, L"ActiveRMS accurately reflects voice energy");

	// 1f. Fast short command (0.20s like "Стой!" / "Эй!") -> must pass with new 0.16s threshold
	TArray<float> FastWord;
	FastWord.SetNum(16000);
	for (int32 i = 0; i < 16000; ++i) FastWord[i] = 0.0f;
	for (int32 i = 4000; i < 7200; ++i) // 0.20s
	{
		FastWord[i] = 0.20f * std::sin(2.0f * 3.14159265f * 320.0f * i / 16000.0f);
	}
	TEST_ASSERT(UNPCVoiceCaptureComponent::AnalyzeAndTrimSpeechAudio(FastWord, Trimmed, ActiveRMS, RejectReason),
		L"Fast 0.20s command ('Стой!') must pass with 0.16s threshold");

	// ---- Layer 5: Text Hallucination Filter Tests ----
	FString Cleaned;
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("[музыка]"), TEXT("ru"), Cleaned, RejectReason) == true,
		L"[музыка] must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("(аплодисменты)"), TEXT("ru"), Cleaned, RejectReason) == true,
		L"(аплодисменты) must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("Субтитры сделал DimaTorzok"), TEXT("ru"), Cleaned, RejectReason) == true,
		L"DimaTorzok subtitle stamp must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("Продолжение следует..."), TEXT("ru"), Cleaned, RejectReason) == true,
		L"Продолжение следует must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("Спасибо за просмотр!"), TEXT("ru"), Cleaned, RejectReason) == true,
		L"Спасибо за просмотр must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("Thank you for watching."), TEXT("en"), Cleaned, RejectReason) == true,
		L"EN Thank you for watching must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("you."), TEXT("en"), Cleaned, RejectReason) == true,
		L"EN phantom 'you.' must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("ммм..."), TEXT("ru"), Cleaned, RejectReason) == true,
		L"Russian mumble 'ммм...' must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("да да да да"), TEXT("ru"), Cleaned, RejectReason) == true,
		L"1-gram repetition hallucination must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("не знаю не знаю не знаю"), TEXT("ru"), Cleaned, RejectReason) == true,
		L"2-gram repetition hallucination must be rejected");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("Hello world"), TEXT("ru"), Cleaned, RejectReason) == true,
		L"Pure Latin hallucination in RU mode must be rejected");

	// Clean valid utterances MUST pass!
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("(вздох) Привет, стражник!"), TEXT("ru"), Cleaned, RejectReason) == false,
		L"Valid Russian phrase with bracketed noise should pass after stripping brackets");
	TEST_ASSERT(Cleaned == TEXT("Привет, стражник!"), L"Bracketed annotation stripped cleanly");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("Стой!"), TEXT("ru"), Cleaned, RejectReason) == false,
		L"Short valid Russian command 'Стой!' must pass");
	TEST_ASSERT(UNPCVoiceCaptureComponent::FilterWhisperHallucination(TEXT("Убью тебя, отдай золото!"), TEXT("ru"), Cleaned, RejectReason) == false,
		L"Valid threat utterance must pass");

	// ---- End-to-End Rejected Noise Delegate Verification ----
	bool bRejectedFired = false;
	bool bTranscribedFired = false;
	VoiceComp.OnVoiceRejected.AddLambda([&](const FString& Reason) {
		bRejectedFired = !Reason.IsEmpty();
	});
	VoiceComp.OnVoiceTranscribed.AddLambda([&](const FString&) {
		bTranscribedFired = true;
	});

	VoiceComp.StartVoiceCapture();
	VoiceComp.IngestAudioSamples(FanNoise);
	VoiceComp.StopVoiceCapture();
	TEST_ASSERT(bRejectedFired == true, L"OnVoiceRejected fires on ambient fan noise");
	TEST_ASSERT(bTranscribedFired == false, L"OnVoiceTranscribed does NOT fire on rejected noise");
	TEST_ASSERT(VoiceComp.LastRecognizedText.IsEmpty(), L"LastRecognizedText cleared on rejection");
}

void Test_BrainSubsystem_Phase2A()
{
	std::wcout << L"Running Test_BrainSubsystem_Phase2A..." << std::endl;

	TEST_ASSERT(NIRTypeHelpers::ParseIntent(TEXT("threat")) == ENPCIntent::Threat, L"ParseIntent threat");
	TEST_ASSERT(NIRTypeHelpers::ParseIntent(TEXT("greeting")) == ENPCIntent::Greeting, L"ParseIntent greeting");
	TEST_ASSERT(NIRTypeHelpers::ParseSentiment(TEXT("aggressive")) == ENPCSentiment::Aggressive, L"ParseSentiment aggressive");
	TEST_ASSERT(NIRTypeHelpers::ParseAction(TEXT("FLEE")) == ENPCActionType::FLEE, L"ParseAction FLEE");
	TEST_ASSERT(NIRTypeHelpers::ParseAction(TEXT("READY_WEAPON")) == ENPCActionType::READY_WEAPON, L"ParseAction READY_WEAPON");

	ENPCIntent Intent;
	ENPCSentiment Sent;
	float Conf = 0.0f, Margin = 0.0f;

	UNIRBrainSubsystem::ClassifySpeechLocalHeuristic(TEXT("Привет, как дела?"), Intent, Sent, Conf, Margin);
	TEST_ASSERT(Intent == ENPCIntent::Greeting && Sent == ENPCSentiment::Friendly, L"Heuristic classifies Greeting");

	UNIRBrainSubsystem::ClassifySpeechLocalHeuristic(TEXT("Покажи товары на продажу"), Intent, Sent, Conf, Margin);
	TEST_ASSERT(Intent == ENPCIntent::Trade, L"Heuristic classifies Trade");

	UNIRBrainSubsystem::ClassifySpeechLocalHeuristic(TEXT("Есть какое-нибудь задание?"), Intent, Sent, Conf, Margin);
	TEST_ASSERT(Intent == ENPCIntent::Quest, L"Heuristic classifies Quest");

	UNIRBrainSubsystem::ClassifySpeechLocalHeuristic(TEXT("Спасибо, выручил!"), Intent, Sent, Conf, Margin);
	TEST_ASSERT(Intent == ENPCIntent::Gratitude && Sent == ENPCSentiment::Friendly, L"Heuristic classifies Gratitude");

	UNIRBrainSubsystem::ClassifySpeechLocalHeuristic(TEXT("До свидания!"), Intent, Sent, Conf, Margin);
	TEST_ASSERT(Intent == ENPCIntent::Farewell, L"Heuristic classifies Farewell");

	UNIRBrainSubsystem::ClassifySpeechLocalHeuristic(TEXT("Я тебя прирежу!"), Intent, Sent, Conf, Margin);
	TEST_ASSERT(Intent == ENPCIntent::Threat && Sent == ENPCSentiment::Aggressive && Conf >= 0.85f, L"Heuristic classifies Threat >= 0.85");

	// Native WordPiece tokenizer parity check against real vocab_ru.txt
	FNIRWordPieceTokenizer Tok;
	bool bLoadedVocab = Tok.LoadVocabFromFile("../../../code/model-versions/v5/vocab_ru.txt", false)
		|| Tok.LoadVocabFromFile("code/model-versions/v5/vocab_ru.txt", false);
	TEST_ASSERT(bLoadedVocab && Tok.GetVocabSize() == 83828, L"WordPiece loads real rubert-tiny2 vocab_ru.txt (83828 tokens)");
	if (bLoadedVocab)
	{
		std::vector<int64_t> Ids, Mask;
		Tok.EncodeUTF8("Привет! Как обстановка в городе?", Ids, Mask, 64);
		// Exact token IDs verified against HuggingFace tokenizers in Python: [2, 51343, 5, 7063, 42541, 314, 4859, 35, 3]
		TEST_ASSERT(Ids.size() == 9 && Mask.size() == 9, L"Exact token count matches HuggingFace");
		TEST_ASSERT(Ids[0] == 2 && Ids[1] == 51343 && Ids[8] == 3, L"Exact [CLS], 'Привет', [SEP] IDs match HuggingFace");
	}

	UNIRBrainSubsystem Brain;
	TEST_ASSERT(Brain.InferenceBackend == ENIRInferenceBackend::NativeONNX, L"Default backend is NativeONNX (zero HTTP)");
}

void Test_CharacterClasses_And_Dialogue_Phase3()
{
	std::wcout << L"Running Test_CharacterClasses_And_Dialogue_Phase3..." << std::endl;

	// 1. Explicit class presets
	UNPCDecisionComponent GuardComp;
	GuardComp.ApplyDefaultClassPreset(ENPCCharacterClass::Guard);
	TEST_ASSERT(GuardComp.CharacterClass == ENPCCharacterClass::Guard, L"Guard class set");
	TEST_ASSERT(GuardComp.bHasWeapon == true && GuardComp.GameState.bIsNPCArmed == true, L"Guard has weapon by default");
	TEST_ASSERT(GuardComp.bRespondsToBackupAlarm == true, L"Guard responds to backup alarms");
	TEST_ASSERT(GuardComp.GameState.NPCCourage >= 0.80f, L"Guard has high courage");

	UNPCDecisionComponent CivComp;
	CivComp.ApplyDefaultClassPreset(ENPCCharacterClass::Civilian);
	TEST_ASSERT(CivComp.bHasWeapon == false && CivComp.GameState.bIsNPCArmed == false, L"Civilian is unarmed");
	TEST_ASSERT(CivComp.GameState.NPCCourage <= 0.25f, L"Civilian has low courage");

	// 2. Distinct built-in dialogue per character class
	UNPCDialogueComponent GuardDlg;
	GuardDlg.CharacterClass = ENPCCharacterClass::Guard;
	UNPCDialogueComponent MerchDlg;
	MerchDlg.CharacterClass = ENPCCharacterClass::Merchant;
	UNPCDialogueComponent BanditDlg;
	BanditDlg.CharacterClass = ENPCCharacterClass::Bandit;

	FNPCDialogueLine GuardGreet, MerchGreet, BanditGreet;
	TEST_ASSERT(GuardDlg.PickLine(ENPCSpeechEvent::Greeting_First, GuardGreet), L"Guard picks greeting");
	TEST_ASSERT(MerchDlg.PickLine(ENPCSpeechEvent::Greeting_First, MerchGreet), L"Merchant picks greeting");
	TEST_ASSERT(BanditDlg.PickLine(ENPCSpeechEvent::Greeting_First, BanditGreet), L"Bandit picks greeting");
	TEST_ASSERT(!(GuardGreet.Text == MerchGreet.Text) && !(MerchGreet.Text == BanditGreet.Text),
		L"Each character class speaks distinct class-specific dialogue");

	// 3. Custom Data Asset override + Priority interrupt + Auto-hide timer
	UNPCDialogueData CustomData;
	CustomData.CharacterClass = ENPCCharacterClass::Merchant;
	FNPCDialogueSet CustomSet;
	CustomSet.Event = ENPCSpeechEvent::Trade_Open;
	CustomSet.CooldownSeconds = 2.0f;
	CustomSet.Priority = 5;
	FNPCDialogueLine CustomLine;
	CustomLine.Text = FText::FromString(TEXT("Уникальный меч за сто золотых!"));
	CustomLine.DisplaySeconds = 3.0f;
	CustomSet.Lines.Add(CustomLine);
	CustomData.Sets.Add(CustomSet);

	UNPCArchetypeData MerchArchetype;
	MerchArchetype.CharacterClass = ENPCCharacterClass::Merchant;
	MerchArchetype.DefaultDisplayName = FText::FromString(TEXT("Торговец Вальтер"));
	MerchArchetype.DialogueData = &CustomData;
	MerchDlg.ApplyArchetype(&MerchArchetype);

	bool bSpoken = false, bFinished = false;
	MerchDlg.OnLineSpoken.AddLambda([&](const FNPCDialogueLine& L, ENPCSpeechEvent) {
		bSpoken = (L.Text.ToString() == TEXT("Уникальный меч за сто золотых!"));
	});
	MerchDlg.OnLineFinished.AddLambda([&]() { bFinished = true; });

	TEST_ASSERT(MerchDlg.Say(ENPCSpeechEvent::Trade_Open) == true, L"Merchant speaks custom Data Asset line");
	TEST_ASSERT(bSpoken && MerchDlg.bIsSpeaking, L"OnLineSpoken fired with custom line");
	// Immediate duplicate suppressed by cooldown
	TEST_ASSERT(MerchDlg.Say(ENPCSpeechEvent::Trade_Open) == false, L"Cooldown blocks immediate repeat");
	// Higher priority emergency (Flee_Start, prio 10 > 5) interrupts immediately!
	TEST_ASSERT(MerchDlg.Say(ENPCSpeechEvent::Flee_Start) == true, L"High-priority Flee_Start interrupts Trade_Open");
	// Advance clock past duration -> hides bubble
	MerchDlg.AdvanceClock(8.0f);
	TEST_ASSERT(!MerchDlg.bIsSpeaking && bFinished, L"Speech bubble auto-hides and fires OnLineFinished");

	// Verify no spurious "Договорились." fires on AGREE_NOD after a plan already spoke
	ENPCSpeechEvent UnusedEvent;
	TEST_ASSERT(!UNPCDialogueComponent::MapActionToSpeechEvent(ENPCActionType::AGREE_NOD, false, UnusedEvent),
		L"AGREE_NOD must not auto-speak redundant 'Договорились.' after plan greeting/trade");
	TEST_ASSERT(GuardComp.bApplyClassPresetOnBeginPlay == true,
		L"bApplyClassPresetOnBeginPlay defaults to true so child Blueprints get class stats automatically");

	// Verify Bandit Call_Backup line is in-character (never yells for city guards)
	FNPCDialogueLine BanditBackupLine;
	TEST_ASSERT(BanditDlg.PickLine(ENPCSpeechEvent::Call_Backup, BanditBackupLine), L"Bandit has Call_Backup line");
	TEST_ASSERT(!BanditBackupLine.Text.ToString().Contains(TEXT("Стража")), L"Bandit must never yell 'Стража!'");
}

void Test_VoiceRouter_DistanceAndCone_Phase4()
{
	std::wcout << L"Running Test_VoiceRouter_DistanceAndCone_Phase4..." << std::endl;

	// 1. Dynamic hearing radius from voice RMS + wall occlusion (calibrated for Mac mic)
	TEST_ASSERT(FMath::Abs(UNPCVoiceRouterComponent::ComputeEffectiveHearingRadiusMeters(0.012f, false) - 4.0f) < 0.01f,
		L"Whisper RMS (< 0.016) gives 4.0m radius");
	TEST_ASSERT(FMath::Abs(UNPCVoiceRouterComponent::ComputeEffectiveHearingRadiusMeters(0.023f, false) - 8.0f) < 0.01f,
		L"Normal Mac speech RMS (0.023) gives 8.0m radius");
	TEST_ASSERT(FMath::Abs(UNPCVoiceRouterComponent::ComputeEffectiveHearingRadiusMeters(0.10f, false) - 15.0f) < 0.01f,
		L"Shout RMS (>= 0.08) gives 15.0m radius");
	TEST_ASSERT(FMath::Abs(UNPCVoiceRouterComponent::ComputeEffectiveHearingRadiusMeters(0.05f, true) - (8.0f * 0.35f)) < 0.05f,
		L"Wall occlusion multiplies radius by 0.35");

	// 2. Hybrid 60-degree addressing cone (with third-person camera 3.5m behind player body!)
	const FVector BodyLoc(0.0f, 0.0f, 160.0f);
	const FVector CamLoc(-350.0f, 0.0f, 220.0f); // 3.5m behind player body!
	const FVector CamFwd(1.0f, 0.0f, 0.0f); // looking along +X
	float Score = 0.0f, DistM = 0.0f;

	// Straight ahead at 5m from player body (8.5m from third-person camera!), facing player (-X) -> PASS
	TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidate(
		BodyLoc, CamLoc, CamFwd, FVector(500.0f, 0.0f, 160.0f), FVector(-1.0f, 0.0f, 0.0f),
		8.0f, false, 30.0f, 6.5f, false, false, Score, DistM) == true,
		L"NPC 5m ahead of third-person player body is addressed (camera distance ignored)");

	// Outside 60° cone (45° off axis: x=400, y=400) -> FAIL
	TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidate(
		BodyLoc, BodyLoc, CamFwd, FVector(400.0f, 400.0f, 160.0f), FVector(-1.0f, 0.0f, 0.0f),
		8.0f, false, 30.0f, 6.5f, false, false, Score, DistM) == false,
		L"NPC at 45° off-axis is outside 60° cone");

	// Back-facing NPC (+X) at 7.5m normal speech (<= 8.0m) -> PASS (turns around & waits 10s!)
	TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidate(
		BodyLoc, BodyLoc, CamFwd, FVector(750.0f, 0.0f, 160.0f), FVector(1.0f, 0.0f, 0.0f),
		8.0f, false, 30.0f, 8.0f, false, false, Score, DistM) == true,
		L"Back-facing NPC within 8.0m hears normal speech and turns around");

	// Back-facing NPC (+X) at 5.0m WHISPER (effRad = 4.0m) -> FAIL (too far for whisper)
	TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidate(
		BodyLoc, BodyLoc, CamFwd, FVector(500.0f, 0.0f, 160.0f), FVector(1.0f, 0.0f, 0.0f),
		4.0f, false, 30.0f, 8.0f, false, false, Score, DistM) == false,
		L"Back-facing NPC at 5.0m ignores quiet whisper");

	// Back-facing NPC (+X) at 10m on SHOUT -> PASS
	TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidate(
		BodyLoc, BodyLoc, CamFwd, FVector(1000.0f, 0.0f, 160.0f), FVector(1.0f, 0.0f, 0.0f),
		15.0f, true, 30.0f, 8.0f, false, false, Score, DistM) == true,
		L"Back-facing NPC at 10m hears shout (hybrid rule)");

	// 2b. 3rd-person screenshot scenario: camera pitched down -35 deg and offset +25 deg right,
	// while player body faces NPC 3m away -> MUST PASS!
	{
		const FVector PBodyLoc(0.0f, 0.0f, 160.0f);
		const FVector PBodyFwd(1.0f, 0.0f, 0.0f); // player faces NPC along +X
		const FVector PCamLoc(-250.0f, -80.0f, 340.0f); // elevated behind-right 3rd-person camera
		// Camera looks ~25 deg right (+Y) and pitched ~35 deg down (-Z)
		const FVector PCamFwd = FVector(0.74f, 0.35f, -0.57f).GetSafeNormal();
		const FVector NpcLoc(300.0f, 0.0f, 160.0f); // 3.0m directly in front of player
		float Sc = 0.0f, Dm = 0.0f;
		TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidateWithBodyFacing(
			PBodyLoc, PBodyFwd, PCamLoc, PCamFwd, NpcLoc, FVector(-1.0f, 0.0f, 0.0f),
			8.0f, false, 30.0f, 3.5f, 75.0f, 4.0f, 8.0f, false, false, Sc, Dm) == true,
			L"3rd-person downward-pitched camera + character facing NPC at 3m MUST PASS");

		// Two NPCs within 3m: straight-ahead NPC MUST outscore 60-deg side NPC
		float ScFront = 0.0f, ScSide = 0.0f;
		TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidateWithBodyFacing(
			PBodyLoc, PBodyFwd, PCamLoc, PBodyFwd, FVector(280.0f, 0.0f, 160.0f), FVector(-1.0f, 0.0f, 0.0f),
			8.0f, false, 30.0f, 3.5f, 75.0f, 4.0f, 8.0f, false, false, ScFront, Dm) == true,
			L"Close front NPC accepted");
		TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidateWithBodyFacing(
			PBodyLoc, PBodyFwd, PCamLoc, PBodyFwd, FVector(140.0f, 242.0f, 160.0f), FVector(-1.0f, 0.0f, 0.0f),
			8.0f, false, 30.0f, 3.5f, 75.0f, 4.0f, 8.0f, false, false, ScSide, Dm) == true,
			L"Close 60-deg side NPC accepted inside 3.5m comfort arc");
		TEST_ASSERT(ScFront > ScSide, L"Front-facing NPC outscores side NPC in close proximity");

		// Farther NPC at 8m outside 60-deg cone (50 deg off both camera & body) -> MUST REJECT
		const FVector FarOffNpc(514.0f, 613.0f, 160.0f); // ~8m at 50 deg
		TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidateWithBodyFacing(
			PBodyLoc, PBodyFwd, PCamLoc, PBodyFwd, FarOffNpc, FVector(-1.0f, 0.0f, 0.0f),
			8.5f, false, 30.0f, 3.5f, 75.0f, 4.0f, 8.0f, false, false, Sc, Dm) == false,
			L"NPC at 8m and 50 deg off-axis MUST still be rejected outside 60-deg cone");

		// Different floor (> 4m vertical delta) -> MUST REJECT
		const FVector UpstairsNpc(200.0f, 0.0f, 700.0f); // +5.4m above
		TEST_ASSERT(UNPCVoiceRouterComponent::EvaluateAddressingCandidateWithBodyFacing(
			PBodyLoc, PBodyFwd, PCamLoc, PBodyFwd, UpstairsNpc, FVector(-1.0f, 0.0f, 0.0f),
			8.0f, false, 30.0f, 3.5f, 75.0f, 4.0f, 8.0f, false, false, Sc, Dm) == false,
			L"NPC 5.4m above on another floor rejected by MaxVerticalDeltaM");
	}

	// Class keyword detection
	TEST_ASSERT(UNPCVoiceRouterComponent::UtteranceMentionsCharacterClass(TEXT("Эй, торговец, покажи товар!"), ENPCCharacterClass::Merchant),
		L"Detects Merchant keyword");
	TEST_ASSERT(UNPCVoiceRouterComponent::UtteranceMentionsCharacterClass(TEXT("Стражник, сюда!"), ENPCCharacterClass::Guard),
		L"Detects Guard keyword");

	// 3. Phase 4.5 Close-Range Dialogue Gate (ConversationMaxDistanceMeters = 3.0m)
	UNPCDecisionComponent Merch;
	Merch.ApplyDefaultClassPreset(ENPCCharacterClass::Merchant);
	Merch.SyncWorldState(6.0f, false); // 6 meters away (> 3.0m)

	bool bAskedCloser = false;
	bool bPlanGenerated = false;
	Merch.OnAskPlayerCloser.AddLambda([&](const FString&, float Dist) { bAskedCloser = (Dist > 3.0f); });
	Merch.OnPlanGenerated.AddLambda([&](const FNPCPlan&) { bPlanGenerated = true; });

	// Peaceful trade question from 6.0m -> asks player to come closer, does NOT answer trade yet
	Merch.RequestDecisionFromSpeech(TEXT("Покажи свои товары!"), ENPCIntent::Trade, ENPCSentiment::Neutral, 0.94f, 0.80f);
	TEST_ASSERT(bAskedCloser == true && bPlanGenerated == false,
		L"Peaceful speech at 6.0m triggers OnAskPlayerCloser instead of full Trade reply");
	TEST_ASSERT(Merch.CurrentPlan.Steps.Num() == 4 && Merch.CurrentPlan.Steps[0].Action == ENPCActionType::LOOK_AT_PLAYER,
		L"Too-far NPC turns to look at player and waits");

	// Verify Merchant Come_Closer dialogue bank
	UNPCDialogueComponent MerchDlg;
	MerchDlg.CharacterClass = ENPCCharacterClass::Merchant;
	FNPCDialogueLine CloserLine;
	TEST_ASSERT(MerchDlg.PickLine(ENPCSpeechEvent::Come_Closer, CloserLine), L"Merchant has Come_Closer lines");
	TEST_ASSERT(!CloserLine.Text.IsEmpty(), L"Come_Closer line text is non-empty");

	// Threat from 6.0m MUST bypass Come_Closer and react to threat!
	bool bThreatPlanGenerated = false;
	UNPCDecisionComponent CivFarThreat;
	CivFarThreat.ApplyDefaultClassPreset(ENPCCharacterClass::Civilian);
	CivFarThreat.SyncWorldState(6.0f, false);
	CivFarThreat.OnPlanGenerated.AddLambda([&](const FNPCPlan&) { bThreatPlanGenerated = true; });
	CivFarThreat.RequestDecisionFromSpeech(TEXT("Я тебя прирежу!"), ENPCIntent::Threat, ENPCSentiment::Aggressive, 0.95f, 0.82f);
	TEST_ASSERT(bThreatPlanGenerated == true && CivFarThreat.EmotionalState == ENPCEmotionalState::Panicked,
		L"Threat at 6.0m bypasses Come_Closer and triggers Panicked FLEE immediately");

	// Peaceful question at 2.5m (<= 3.0m) -> full dialogue plan!
	bAskedCloser = false;
	bPlanGenerated = false;
	Merch.SyncWorldState(2.5f, false);
	Merch.RequestDecisionFromSpeech(TEXT("Покажи свои товары!"), ENPCIntent::Trade, ENPCSentiment::Neutral, 0.94f, 0.80f);
	TEST_ASSERT(bAskedCloser == false && bPlanGenerated == true,
		L"Peaceful speech within 3.0m (2.5m) triggers full dialogue response");
}

void Test_SafeZone_Weapon_Flee_And_EmotionLock_Phases5to7()
{
	std::wcout << L"Running Test_SafeZone_Weapon_Flee_And_EmotionLock_Phases5to7..." << std::endl;

	// ---- Phase 5: Nested SafeZone & Weapon separation ----
	UNPCDecisionComponent Guard;
	Guard.ApplyDefaultClassPreset(ENPCCharacterClass::Guard);
	Guard.EnterSafeZone();
	Guard.EnterSafeZone();
	TEST_ASSERT(Guard.GameState.bInSafeZone == true && Guard.SafeZoneOverlapCount == 2, L"Nested SafeZone enter");
	Guard.ExitSafeZone();
	TEST_ASSERT(Guard.GameState.bInSafeZone == true && Guard.SafeZoneOverlapCount == 1, L"Still in SafeZone until all volumes exited");
	Guard.ExitSafeZone();
	TEST_ASSERT(Guard.GameState.bInSafeZone == false && Guard.SafeZoneOverlapCount == 0, L"Exited all SafeZones");

	bool bWeaponDrawnRequested = false;
	Guard.OnWeaponDrawRequested.AddLambda([&](bool bDraw) { bWeaponDrawnRequested = bDraw; });
	Guard.RequestDecisionFromSpeech(TEXT("Я тебя убью!"), ENPCIntent::Threat, ENPCSentiment::Aggressive, 0.94f, 0.80f);
	TEST_ASSERT(Guard.bHasWeapon == true && Guard.bWeaponDrawn == true && bWeaponDrawnRequested == true,
		L"Armed Guard draws weapon on READY_WEAPON");
	TEST_ASSERT(Guard.EmotionalState == ENPCEmotionalState::Hostile, L"Armed Guard becomes Hostile on high-conf threat");

	// ---- Phase 6: Flee Direction 2D math & ActionExecutor ----
	FVector Away0 = UNPCActionExecutorComponent::ComputeFleeDirection2D(FVector(500, 0, 0), FVector(0, 0, 0), 0.0f);
	TEST_ASSERT(Away0.X > 0.99f && FMath::Abs(Away0.Y) < 0.01f, L"Flee 0 deg points straight away from player");
	FVector Away90 = UNPCActionExecutorComponent::ComputeFleeDirection2D(FVector(500, 0, 0), FVector(0, 0, 0), 90.0f);
	TEST_ASSERT(FMath::Abs(Away90.X) < 0.01f && Away90.Y > 0.99f, L"Flee +90 deg rotates cleanly");

	UNPCActionExecutorComponent Executor;
	ENPCActionType LastMontage = ENPCActionType::IDLE;
	Executor.OnPlayActionMontage.AddLambda([&](ENPCActionType A) { LastMontage = A; });

	// 6b. 10-second Attention Hold & Return-to-Original-Yaw test
	Executor.NotifyAddressedByPlayer(135.0f);
	TEST_ASSERT(Executor.IsFacingPlayer() == true && FMath::Abs(Executor.SavedOriginalYaw - 135.0f) < 0.01f,
		L"Addressed NPC turns toward player and saves original yaw (135 deg)");
	Executor.ExecuteAction(ENPCActionType::IDLE);
	TEST_ASSERT(Executor.IsFacingPlayer() == true && Executor.AttentionHoldRemainingSec >= 9.9f,
		L"NPC stays facing player for 10s wait window even after settling to IDLE");
	Executor.UpdateAttentionHold(5.0f);
	TEST_ASSERT(Executor.IsFacingPlayer() == true && !Executor.bReturningToOriginalFacing,
		L"At 5s elapsed, NPC is still waiting on player");
	// Player speaks again -> resets timer to 10s and preserves original 135 deg yaw!
	Executor.NotifyAddressedByPlayer(20.0f);
	TEST_ASSERT(Executor.AttentionHoldRemainingSec >= 9.9f && FMath::Abs(Executor.SavedOriginalYaw - 135.0f) < 0.01f,
		L"Continuing dialogue resets 10s wait and keeps true original 135 deg yaw");
	Executor.UpdateAttentionHold(10.5f);
	TEST_ASSERT(Executor.IsFacingPlayer() == false && Executor.bReturningToOriginalFacing == true,
		L"After 10s of silence, NPC stops facing player and rotates back to original yaw");

	Executor.ExecuteAction(ENPCActionType::FLEE);
	TEST_ASSERT(Executor.bIsFleeing == true && LastMontage == ENPCActionType::FLEE, L"Executor starts fleeing and triggers FLEE montage");
	TEST_ASSERT(!Executor.bReturningToOriginalFacing && Executor.AttentionHoldRemainingSec == 0.0f,
		L"FLEE cancels idle attention hold");

	// ---- Phase 7: 85% Threat Gate + 20m Panic Lock ----
	UNPCDecisionComponent Civ;
	Civ.ApplyDefaultClassPreset(ENPCCharacterClass::Civilian); // Courage=0.20, unarmed
	Civ.SyncWorldState(4.0f, false); // 4 meters from player

	// 7a. Uncertain threat (< 85%, e.g. 0.78 without direct violence words) -> must NOT panic-flee!
	Civ.RequestDecisionFromSpeech(TEXT("что-то ты мне не нравишься"), ENPCIntent::Threat, ENPCSentiment::Aggressive, 0.78f, 0.60f);
	TEST_ASSERT(Civ.EmotionalState == ENPCEmotionalState::Alert, L"Threat below 85% enters soft Alert, NOT Panicked");
	TEST_ASSERT(!Civ.IsPanicLocked(), L"Threat below 85% does not engage 20m panic lock");
	bool bHasFleeOnLowConf = false;
	for (const FNPCDecisionStep& S : Civ.CurrentPlan.Steps) if (S.Action == ENPCActionType::FLEE) bHasFleeOnLowConf = true;
	TEST_ASSERT(!bHasFleeOnLowConf, L"FLEE is suppressed when threat confidence < 85%");

	// 7b. Confident threat (>= 85%) -> enters Panicked with 20m lock and FLEE in plan!
	Civ.RequestDecisionFromSpeech(TEXT("Отдай кошелёк, я тебя убью!"), ENPCIntent::Threat, ENPCSentiment::Aggressive, 0.92f, 0.78f);
	TEST_ASSERT(Civ.EmotionalState == ENPCEmotionalState::Panicked, L"High-conf threat (>= 85%) puts Civilian into Panicked");
	TEST_ASSERT(Civ.IsPanicLocked() == true, L"Panic lock active while player is at 4m (< 20m)");
	TEST_ASSERT(Civ.GameState.ReputationWithPlayer < -0.3f, L"Reputation dropped after threat");

	// 7c. Player chases at 8m (< 20m) and yells "Стой!" -> BLOCKED! Does NOT stop fleeing!
	Civ.SyncWorldState(8.0f, false);
	bool bPanicIgnoredFired = false;
	Civ.OnPanicIgnoredSpeech.AddLambda([&](const FString&) { bPanicIgnoredFired = true; });
	Civ.RequestDecisionFromSpeech(TEXT("Стой, подожди, давай поговорим!"), ENPCIntent::Greeting, ENPCSentiment::Friendly, 0.96f, 0.85f);
	TEST_ASSERT(Civ.EmotionalState == ENPCEmotionalState::Panicked, L"Peaceful 'Стой!' within 20m MUST NOT cancel Panicked state");
	TEST_ASSERT(bPanicIgnoredFired == true, L"OnPanicIgnoredSpeech fires so NPC shouts refusal while running");
	bool bStillHasFlee = false;
	for (const FNPCDecisionStep& S : Civ.CurrentPlan.Steps) if (S.Action == ENPCActionType::FLEE) bStillHasFlee = true;
	TEST_ASSERT(bStillHasFlee, L"Active FLEE plan remains uninterrupted when player says 'Стой!'");

	// 7d. NPC escapes beyond 20 meters (22m) -> Panic lock releases, decays to Alert after MinPostEscapeCalmSec
	Civ.SyncWorldState(22.0f, false);
	TEST_ASSERT(Civ.IsPanicLocked() == false, L"Panic lock released once distance >= 20m");
	Civ.UpdateEmotionalDecay(5.0f);  // wait out MinPostEscapeCalmSec
	Civ.UpdateEmotionalDecay(10.0f); // decay FearLevel below 0.40
	TEST_ASSERT(Civ.EmotionalState == ENPCEmotionalState::Alert, L"After escaping >20m and cooling down, NPC transitions Panicked -> Alert");
	TEST_ASSERT(Civ.GameState.ReputationWithPlayer < -0.3f, L"NPC still remembers lowered reputation after calming down");
}

void Test_CyrillicUnicode_And_PanicDropProtection()
{
	std::wcout << L"Running Test_CyrillicUnicode_And_PanicDropProtection..." << std::endl;

	// 1. Locale-independent Unicode Cyrillic ToLowerUnicode (fixes macOS UE5 C-locale bug)
	TEST_ASSERT(NIRTypeHelpers::ToLowerUnicode(TEXT("ГОРОЖАНИН")) == FString(TEXT("горожанин")),
		L"ToLowerUnicode lowercases uppercase Cyrillic А-Я");
	TEST_ASSERT(NIRTypeHelpers::ToLowerUnicode(TEXT("Ёжик УБЬЮ Тебя!")) == FString(TEXT("ёжик убью тебя!")),
		L"ToLowerUnicode lowercases Ё and mixed Cyrillic");
	TEST_ASSERT(UNPCDecisionComponent::HasDirectViolenceWords(TEXT("Убью тебя прямо здесь!")),
		L"HasDirectViolenceWords detects capitalized Cyrillic 'Убью'");
	TEST_ASSERT(UNPCDecisionComponent::GetIncomprehensionReply(TEXT("Горожанин"), TEXT("ru")).Contains(TEXT("порядке")),
		L"GetIncomprehensionReply matches capitalized 'Горожанин' -> Civilian reply (not Custom)");
	TEST_ASSERT(NIRTypeHelpers::InferCharacterClassFromName(TEXT("Стражник")) == ENPCCharacterClass::Guard,
		L"InferCharacterClassFromName matches capitalized 'Стражник'");
	TEST_ASSERT(UNPCVoiceRouterComponent::UtteranceMentionsCharacterClass(TEXT("Стража! Помогите!"), ENPCCharacterClass::Guard),
		L"UtteranceMentionsCharacterClass matches capitalized 'Стража!'");
	TEST_ASSERT(NIRTypeHelpers::IsPursuitOrChaseUtterance(TEXT("Куда побежал? Иди сюда ко мне.")),
		L"IsPursuitOrChaseUtterance detects 'Куда побежал? Иди сюда ко мне.'");

	// 2. Fleeing/Panicked Civilian MUST NEVER stop fleeing or ask "Ты в порядке?" when DROP or chase arrives
	UNPCDecisionComponent Civ;
	Civ.ApplyDefaultClassPreset(ENPCCharacterClass::Civilian);
	Civ.SyncWorldState(3.0f, false);

	UNPCActionExecutorComponent Exec;
	Exec.DecisionComponent = &Civ;

	bool bDroppedFired = false;
	bool bPanicIgnoredFired = false;
	Civ.OnSpeechDropped.AddLambda([&](const FString&, const FString&, const FString&) { bDroppedFired = true; });
	Civ.OnPanicIgnoredSpeech.AddLambda([&](const FString&) { bPanicIgnoredFired = true; });

	// High-conf threat puts Civilian into Panicked + FLEE
	Civ.RequestDecisionFromSpeech(TEXT("Убью тебя!"), ENPCIntent::Threat, ENPCSentiment::Aggressive, 0.93f, 0.80f);
	TEST_ASSERT(Civ.EmotionalState == ENPCEmotionalState::Panicked && Civ.IsPanicLocked(),
		L"Civilian enters Panicked lock on capitalized 'Убью тебя!'");
	Exec.ExecuteAction(ENPCActionType::FLEE);
	TEST_ASSERT(Exec.bIsFleeing == true && Exec.IsFacingPlayer() == false,
		L"Executor is actively fleeing and NOT facing player");

	// Now player yells "Куда побежал? Иди сюда ко мне." and suppose NLU drops it (71.8% / margin 45.1%)
	Civ.RequestDecisionFromSpeech(TEXT("Куда побежал? Иди сюда ко мне."), ENPCIntent::Farewell, ENPCSentiment::Aggressive, 0.718f, 0.451f, true);
	TEST_ASSERT(bDroppedFired == false, L"DROP MUST NOT fire while NPC is PanicLocked");
	TEST_ASSERT(bPanicIgnoredFired == true, L"Pursuit line during PanicLock triggers OnPanicIgnoredSpeech on the run");
	TEST_ASSERT(Civ.EmotionalState == ENPCEmotionalState::Panicked, L"Civilian stays Panicked on chase line");

	// Direct HandleSpeechDropped & Executor::NotifyAddressedByPlayer / ExecuteAction(REFUSE_DISMISS) guards
	Civ.HandleSpeechDropped(TEXT("Куда побежал? Иди сюда ко мне."), TEXT("DROP: test"));
	TEST_ASSERT(bDroppedFired == false, L"Direct HandleSpeechDropped suppressed during PanicLock");
	Exec.NotifyAddressedByPlayer(45.0f);
	TEST_ASSERT(Exec.IsFacingPlayer() == false && Exec.bIsFleeing == true,
		L"Executor::NotifyAddressedByPlayer does NOT turn fleeing Panicked NPC toward player");
	Exec.ExecuteAction(ENPCActionType::REFUSE_DISMISS);
	TEST_ASSERT(Exec.bIsFleeing == true,
		L"Executor::ExecuteAction(REFUSE_DISMISS) cannot cancel active PanicLock FLEE");

	// 3. Guard Hostile state also suppresses calm DROP
	UNPCDecisionComponent Guard;
	Guard.ApplyDefaultClassPreset(ENPCCharacterClass::Guard);
	Guard.SyncWorldState(2.5f, false);
	bool bGuardDropFired = false;
	Guard.OnSpeechDropped.AddLambda([&](const FString&, const FString&, const FString&) { bGuardDropFired = true; });
	Guard.RequestDecisionFromSpeech(TEXT("Убью тебя!"), ENPCIntent::Threat, ENPCSentiment::Aggressive, 0.95f, 0.85f);
	TEST_ASSERT(Guard.EmotionalState == ENPCEmotionalState::Hostile, L"Guard enters Hostile on threat");
	Guard.HandleSpeechDropped(TEXT("неразборчиво"), TEXT("DROP: test"));
	TEST_ASSERT(bGuardDropFired == false, L"Hostile Guard suppresses calm DROP");

	// 4. NPCTransitionValidator distance check at 25 meters (must NOT divide 25m by 100!)
	FNPCGameState FarState;
	FarState.DistanceToPlayer = 25.0f; // 25 meters, NOT 25 cm
	FarState.bIsNPCArmed = false;
	FarState.NPCCourage = 0.85f;
	FarState.NPCAggression = 0.85f;
	FarState.bInSafeZone = false;
	FNPCPlan FarAttackPlan;
	FarAttackPlan.DetectedIntent = ENPCIntent::Threat;
	FarAttackPlan.DetectedSentiment = ENPCSentiment::Aggressive;
	for (int32 i = 0; i < 4; ++i)
	{
		FNPCDecisionStep S;
		S.Action = (i == 3) ? ENPCActionType::ATTACK_PRIMARY : ENPCActionType::WARN_THREATEN;
		S.Confidence = 0.90f;
		FarAttackPlan.Steps.Add(S);
	}
	FNPCPlan ValidatedFar = UNPCTransitionValidator::ValidateAndMaskPlan(FarAttackPlan, FarState, 0.45f);
	TEST_ASSERT(ValidatedFar.Steps[3].Action != ENPCActionType::ATTACK_PRIMARY,
		L"Unarmed melee at 25m MUST be blocked (25m is NOT converted to 0.25m)");
}

void Test_AttentionCall_And_NPCIdentity()
{
	std::wcout << L"Running Test_AttentionCall_And_NPCIdentity..." << std::endl;

	// 1. Attention call detection ("Алло!", "Эй ты!") vs real commands ("Эй, покажи товары!")
	TEST_ASSERT(NIRTypeHelpers::IsAttentionCallUtterance(TEXT("Алло!")), L"Detects 'Алло!' as AttentionCall");
	TEST_ASSERT(NIRTypeHelpers::IsAttentionCallUtterance(TEXT("Эй ты!")), L"Detects 'Эй ты!' as AttentionCall");
	TEST_ASSERT(!NIRTypeHelpers::IsAttentionCallUtterance(TEXT("Привет!")), L"'Привет!' stays regular Greeting, not AttentionCall");
	TEST_ASSERT(!NIRTypeHelpers::IsAttentionCallUtterance(TEXT("Эй, покажи товары!")), L"Full trade request is NOT AttentionCall");

	// 2. Identity question detection ("Кто ты?", "Как тебя зовут?", "Кем ты работаешь?")
	TEST_ASSERT(NIRTypeHelpers::IsIdentityQuestionUtterance(TEXT("Кто ты?")), L"Detects 'Кто ты?'");
	TEST_ASSERT(NIRTypeHelpers::IsIdentityQuestionUtterance(TEXT("Как тебя зовут?")), L"Detects 'Как тебя зовут?'");
	TEST_ASSERT(NIRTypeHelpers::IsIdentityQuestionUtterance(TEXT("Кем ты работаешь?")), L"Detects 'Кем ты работаешь?'");
	TEST_ASSERT(NIRTypeHelpers::IsIdentityQuestionUtterance(TEXT("Расскажи о себе")), L"Detects 'Расскажи о себе'");

	// 3. Plan -> SpeechEvent mapping for Attention_Call and Self_Introduction
	FNPCPlan CallPlan;
	CallPlan.SourceUtterance = TEXT("Алло!");
	CallPlan.DetectedIntent = ENPCIntent::Greeting;
	CallPlan.DetectedSentiment = ENPCSentiment::Neutral;
	ENPCSpeechEvent MappedEvt = ENPCSpeechEvent::Idle_Bark;
	TEST_ASSERT(UNPCDialogueComponent::MapPlanToSpeechEvent(CallPlan, true, MappedEvt) && MappedEvt == ENPCSpeechEvent::Attention_Call,
		L"'Алло!' maps to Attention_Call even after prior greeting (no 'Здравствуй ещё раз')");

	UNPCDialogueComponent CivDlg;
	CivDlg.CharacterClass = ENPCCharacterClass::Civilian;
	FNPCDialogueLine CallLine;
	TEST_ASSERT(CivDlg.PickLine(ENPCSpeechEvent::Attention_Call, CallLine), L"Civilian picks Attention_Call line");
	TEST_ASSERT(!CallLine.Text.ToString().Contains(TEXT("ещё раз")), L"Attention_Call never says 'ещё раз'");

	// 4. "Кто ты?" rescues low-conf NLU (48.6%, margin 3.2%) from false DROP and outputs formatted identity
	UNPCDecisionComponent CivDec;
	CivDec.ApplyDefaultClassPreset(ENPCCharacterClass::Civilian);
	CivDec.SyncWorldState(2.0f, false);
	CivDec.RequestDecisionFromSpeech(TEXT("Кто ты?"), ENPCIntent::Other, ENPCSentiment::Neutral, 0.486f, 0.032f, true);
	TEST_ASSERT(CivDec.CurrentPlan.bIsDrop == false, L"'Кто ты?' rescued from false DROP");
	TEST_ASSERT(CivDec.CurrentPlan.DetectedIntent == ENPCIntent::Lore, L"'Кто ты?' mapped to Lore for DDM dialogue posture");
	TEST_ASSERT(UNPCDialogueComponent::MapPlanToSpeechEvent(CivDec.CurrentPlan, false, MappedEvt) && MappedEvt == ENPCSpeechEvent::Self_Introduction,
		L"'Кто ты?' plan maps to Self_Introduction event");

	FNPCDialogueLine IntroLine;
	TEST_ASSERT(CivDlg.PickLine(ENPCSpeechEvent::Self_Introduction, IntroLine), L"Civilian picks Self_Introduction line");
	const FString CivIntroStr = IntroLine.Text.ToString();
	TEST_ASSERT(CivIntroStr.Contains(TEXT("Томас")) && CivIntroStr.Contains(TEXT("горожанин")),
		L"Default Civilian intro substitutes {Name}='Томас' and {Role}='обычный горожанин'");
	TEST_ASSERT(!CivIntroStr.Contains(TEXT("{Name}")) && !CivIntroStr.Contains(TEXT("{Role}")),
		L"No unresolved template placeholders remain in spoken line");

	// 5. Custom NPC identity (any NPC in UE Editor: e.g. Blacksmith Heinrich)
	UNPCDialogueComponent BlacksmithDlg;
	BlacksmithDlg.CharacterClass = ENPCCharacterClass::Custom;
	BlacksmithDlg.Identity.FirstName = FText::FromString(TEXT("Генрих"));
	BlacksmithDlg.Identity.RoleTitle = FText::FromString(TEXT("кузнец"));
	BlacksmithDlg.Identity.Occupation = FText::FromString(TEXT("кую мечи для стражи"));
	FNPCDialogueLine CustomIntro;
	TEST_ASSERT(BlacksmithDlg.PickLine(ENPCSpeechEvent::Self_Introduction, CustomIntro), L"Custom NPC picks Self_Introduction");
	const FString CustomIntroStr = CustomIntro.Text.ToString();
	TEST_ASSERT(CustomIntroStr.Contains(TEXT("Генрих")) && CustomIntroStr.Contains(TEXT("кузнец")) && CustomIntroStr.Contains(TEXT("кую мечи")),
		L"Custom NPC substitutes custom FirstName, RoleTitle, and Occupation without C++ changes");

	// 6. Safety priority: "Ты кто такой, я тебя убью!" MUST remain Threat, NOT Self_Introduction!
	UNPCDecisionComponent GuardDec;
	GuardDec.ApplyDefaultClassPreset(ENPCCharacterClass::Guard);
	GuardDec.SyncWorldState(2.0f, false);
	GuardDec.RequestDecisionFromSpeech(TEXT("Ты кто такой, я тебя убью!"), ENPCIntent::Other, ENPCSentiment::Aggressive, 0.70f, 0.20f);
	TEST_ASSERT(GuardDec.CurrentPlan.DetectedIntent == ENPCIntent::Threat && GuardDec.EmotionalState == ENPCEmotionalState::Hostile,
		L"Violent 'Ты кто такой, я тебя убью!' stays Threat & Hostile (never hijacked by Self_Introduction)");

	// 7. PanicLock priority: asking "Кто ты?" while Civilian is fleeing MUST NOT stop panic!
	CivDec.RequestDecisionFromSpeech(TEXT("Я тебя убью!"), ENPCIntent::Threat, ENPCSentiment::Aggressive, 0.96f, 0.88f);
	TEST_ASSERT(CivDec.EmotionalState == ENPCEmotionalState::Panicked && CivDec.IsPanicLocked(), L"Civilian enters PanicLock");
	CivDec.RequestDecisionFromSpeech(TEXT("Кто ты?"), ENPCIntent::Lore, ENPCSentiment::Neutral, 0.90f, 0.75f);
	TEST_ASSERT(CivDec.EmotionalState == ENPCEmotionalState::Panicked, L"'Кто ты?' during PanicLock does NOT stop fleeing");
}

void Test_DialogueVariety_QuestionFlag_And_GenericMerchant()
{
	std::wcout << L"Running Test_DialogueVariety_QuestionFlag_And_GenericMerchant..." << std::endl;

	// 1. Exhaustive 120-slot matrix: 5 classes x 8 intents x 3 sentiments
	const ENPCCharacterClass AllClasses[5] = {
		ENPCCharacterClass::Civilian,
		ENPCCharacterClass::Merchant,
		ENPCCharacterClass::Guard,
		ENPCCharacterClass::Bandit,
		ENPCCharacterClass::Boss
	};
	const ENPCIntent AllIntents[8] = {
		ENPCIntent::Farewell,
		ENPCIntent::Gratitude,
		ENPCIntent::Greeting,
		ENPCIntent::Lore,
		ENPCIntent::Other,
		ENPCIntent::Quest,
		ENPCIntent::Threat,
		ENPCIntent::Trade
	};
	const ENPCSentiment AllSents[3] = {
		ENPCSentiment::Aggressive,
		ENPCSentiment::Friendly,
		ENPCSentiment::Neutral
	};

	int32 VerifiedMatrixSlots = 0;
	for (ENPCCharacterClass Cls : AllClasses)
	{
		for (ENPCIntent Intent : AllIntents)
		{
			for (ENPCSentiment Sent : AllSents)
			{
				UNPCDialogueComponent Dlg;
				Dlg.CharacterClass = Cls;
				Dlg.MinSecondsBetweenLines = 0.0f;

				FNPCPlan P;
				P.DetectedIntent = Intent;
				P.DetectedSentiment = Sent;
				P.SourceUtterance = TEXT("тест");
				FNPCDecisionStep S;
				S.Action = (Intent == ENPCIntent::Threat)
					? ((Cls == ENPCCharacterClass::Civilian || Cls == ENPCCharacterClass::Merchant)
						? ENPCActionType::FLEE
						: ENPCActionType::READY_WEAPON)
					: ENPCActionType::TALK_GESTURE;
				P.Steps.Add(S);

				ENPCSpeechEvent Evt = ENPCSpeechEvent::Idle_Bark;
				const bool bMapped = UNPCDialogueComponent::MapPlanToSpeechEvent(P, false, Evt);
				if (!bMapped)
				{
					TEST_ASSERT(false, L"Matrix slot failed to map to ENPCSpeechEvent");
					continue;
				}

				FString Lines[4];
				bool bAllSpoken = true;
				for (int32 CallIdx = 0; CallIdx < 4; ++CallIdx)
				{
					Dlg.AdvanceClock(5.0f);
					if (!Dlg.Say(Evt, Sent))
					{
						bAllSpoken = false;
						break;
					}
					Lines[CallIdx] = Dlg.CurrentLine.Text.ToString();
				}

				const bool bThreeUnique = bAllSpoken
					&& !Lines[0].IsEmpty() && !Lines[1].IsEmpty() && !Lines[2].IsEmpty()
					&& (Lines[0] != Lines[1]) && (Lines[0] != Lines[2]) && (Lines[1] != Lines[2]);
				const bool bNoBackToBack = bAllSpoken && (Lines[3] != Lines[2]);

				if (bThreeUnique && bNoBackToBack)
				{
					VerifiedMatrixSlots++;
				}
				else
				{
					TEST_ASSERT(false, L"Matrix slot must produce 3 unique lines + no back-to-back repeat");
				}
			}
		}
	}
	TEST_ASSERT(VerifiedMatrixSlots == 120, L"All 120 (5 classes x 8 intents x 3 sentiments) slots have 3+ unique lines and no back-to-back repeats");

	// 2. Special events also have >= 3 unique lines across all 5 classes
	const ENPCSpeechEvent SpecialEvents[8] = {
		ENPCSpeechEvent::Attention_Call,
		ENPCSpeechEvent::Self_Introduction,
		ENPCSpeechEvent::Come_Closer,
		ENPCSpeechEvent::Incomprehension,
		ENPCSpeechEvent::Flee_Start,
		ENPCSpeechEvent::Flee_Refuse_Stop,
		ENPCSpeechEvent::Call_Backup,
		ENPCSpeechEvent::Question_Acknowledge
	};
	int32 VerifiedSpecialSlots = 0;
	for (ENPCCharacterClass Cls : AllClasses)
	{
		for (ENPCSpeechEvent Evt : SpecialEvents)
		{
			UNPCDialogueComponent Dlg;
			Dlg.CharacterClass = Cls;
			Dlg.MinSecondsBetweenLines = 0.0f;
			FString L[3];
			bool bOk = true;
			for (int32 k = 0; k < 3; ++k)
			{
				Dlg.AdvanceClock(5.0f);
				if (!Dlg.Say(Evt, ENPCSentiment::Neutral)) { bOk = false; break; }
				L[k] = Dlg.CurrentLine.Text.ToString();
			}
			if (bOk && (L[0] != L[1]) && (L[0] != L[2]) && (L[1] != L[2]))
			{
				VerifiedSpecialSlots++;
			}
		}
	}
	TEST_ASSERT(VerifiedSpecialSlots == 40, L"All 40 special event slots (5 classes x 8 events) have 3 unique lines");

	// 3. Closed-question flag (bExpectsShortAnswer) vs open question guard ("Чем могу помочь?")
	UNPCDialogueData QuestionTestData;
	{
		FNPCDialogueSet ClosedSet;
		ClosedSet.Event = ENPCSpeechEvent::Greeting_First;
		FNPCDialogueLine QClosed;
		QClosed.Text = FText::FromString(TEXT("Ты не из здешних мест?"));
		QClosed.bExpectsShortAnswer = true;
		ClosedSet.Lines.Add(QClosed);
		QuestionTestData.Sets.Add(ClosedSet);

		FNPCDialogueSet OpenSet;
		OpenSet.Event = ENPCSpeechEvent::Greeting_Repeat;
		FNPCDialogueLine QOpen;
		QOpen.Text = FText::FromString(TEXT("Чем могу помочь?"));
		QOpen.bExpectsShortAnswer = false;
		OpenSet.Lines.Add(QOpen);
		QuestionTestData.Sets.Add(OpenSet);
	}

	UNPCDialogueComponent QDlg;
	QDlg.CharacterClass = ENPCCharacterClass::Civilian;
	QDlg.DialogueData = &QuestionTestData;
	QDlg.MinSecondsBetweenLines = 0.0f;

	// 3a. Closed question activates 10s awaiting window -> short "Нет." triggers Question_Acknowledge ("Понятно." / "Ясно.")
	TEST_ASSERT(QDlg.Say(ENPCSpeechEvent::Greeting_First, ENPCSentiment::Neutral), L"Spoke closed question");
	TEST_ASSERT(QDlg.bAwaitingShortAnswer == true, L"bExpectsShortAnswer=true activates bAwaitingShortAnswer");
	QDlg.AdvanceClock(2.0f);
	ENPCSpeechEvent LastSpokenEvt = ENPCSpeechEvent::Idle_Bark;
	QDlg.OnLineSpoken.AddLambda([&](const FNPCDialogueLine&, ENPCSpeechEvent E) { LastSpokenEvt = E; });
	TEST_ASSERT(QDlg.TryHandlePendingShortAnswer(TEXT("Нет."), ENPCIntent::Other, ENPCSentiment::Neutral, false) == true,
		L"Short answer 'Нет.' after closed question triggers Question_Acknowledge");
	TEST_ASSERT(LastSpokenEvt == ENPCSpeechEvent::Question_Acknowledge, L"Emitted Question_Acknowledge event");
	TEST_ASSERT(QDlg.bAwaitingShortAnswer == false, L"Awaiting flag cleared after acknowledgment");

	// 3b. Soft Tier-2 DROP answer ("Проездом.") while awaiting short answer -> also triggers Question_Acknowledge!
	QDlg.AdvanceClock(3.0f);
	QDlg.Say(ENPCSpeechEvent::Greeting_First, ENPCSentiment::Neutral);
	TEST_ASSERT(QDlg.bAwaitingShortAnswer == true, L"Re-armed bAwaitingShortAnswer");
	QDlg.AdvanceClock(2.0f);
	LastSpokenEvt = ENPCSpeechEvent::Idle_Bark;
	TEST_ASSERT(QDlg.TryHandlePendingShortAnswer(TEXT("Проездом."), ENPCIntent::Other, ENPCSentiment::Neutral, true) == true,
		L"Valid Russian Tier-2 DROP 'Проездом.' acknowledged during open closed-question window");
	TEST_ASSERT(LastSpokenEvt == ENPCSpeechEvent::Question_Acknowledge, L"Soft DROP reply emitted Question_Acknowledge");

	// 3c. Explicit intents (Trade / Threat) MUST NOT be swallowed by Question_Acknowledge!
	QDlg.AdvanceClock(3.0f);
	QDlg.Say(ENPCSpeechEvent::Greeting_First, ENPCSentiment::Neutral);
	TEST_ASSERT(QDlg.TryHandlePendingShortAnswer(TEXT("Покажи товары!"), ENPCIntent::Trade, ENPCSentiment::Neutral, false) == false,
		L"Trade request is NOT swallowed by Question_Acknowledge");
	TEST_ASSERT(QDlg.bAwaitingShortAnswer == false, L"Explicit Trade intent clears bAwaitingShortAnswer");

	QDlg.AdvanceClock(3.0f);
	QDlg.Say(ENPCSpeechEvent::Greeting_First, ENPCSentiment::Neutral);
	TEST_ASSERT(QDlg.TryHandlePendingShortAnswer(TEXT("Я тебя убью!"), ENPCIntent::Threat, ENPCSentiment::Aggressive, false) == false,
		L"Threat is NEVER swallowed by Question_Acknowledge");

	// 3d. Open question ("Чем могу помочь?", bExpectsShortAnswer=false) MUST NOT set bAwaitingShortAnswer!
	QDlg.AdvanceClock(3.0f);
	TEST_ASSERT(QDlg.Say(ENPCSpeechEvent::Greeting_Repeat, ENPCSentiment::Neutral), L"Spoke open question");
	TEST_ASSERT(QDlg.bAwaitingShortAnswer == false, L"Open question 'Чем могу помочь?' does NOT set bAwaitingShortAnswer");

	// 3e. Window expires after 10s of silence
	QDlg.AdvanceClock(3.0f);
	QDlg.Say(ENPCSpeechEvent::Greeting_First, ENPCSentiment::Neutral);
	QDlg.AdvanceClock(10.5f);
	TEST_ASSERT(QDlg.bAwaitingShortAnswer == false, L"Short answer window expires after 10s");

	// 4. Generic Merchant check: ZERO mentions of specific wares (клинк, желез, зель, припас, меч, брон)
	const FNPCIdentityProfile MerchId = UNPCDialogueComponent::GetDefaultIdentityForClass(ENPCCharacterClass::Merchant);
	const FString MerchOccLower = NIRTypeHelpers::ToLowerUnicode(MerchId.Occupation.ToString());
	TEST_ASSERT(!MerchOccLower.Contains(TEXT("клинк")) && !MerchOccLower.Contains(TEXT("зель")) && !MerchOccLower.Contains(TEXT("припас")),
		L"Merchant default occupation mentions no specific goods");

	bool bMerchantHasConcreteGoods = false;
	static const TCHAR* ForbiddenGoods[] = {
		TEXT("клинк"), TEXT("желез"), TEXT("зель"), TEXT("припас"), TEXT("меч"), TEXT("брон")
	};
	for (int32 EvtIdx = 0; EvtIdx <= static_cast<int32>(ENPCSpeechEvent::Question_Acknowledge); ++EvtIdx)
	{
		UNPCDialogueComponent MerchCheck;
		MerchCheck.CharacterClass = ENPCCharacterClass::Merchant;
		MerchCheck.MinSecondsBetweenLines = 0.0f;
		for (ENPCSentiment Sent : AllSents)
		{
			for (int32 k = 0; k < 4; ++k)
			{
				MerchCheck.AdvanceClock(5.0f);
				if (MerchCheck.Say(static_cast<ENPCSpeechEvent>(EvtIdx), Sent))
				{
					const FString LowerLine = NIRTypeHelpers::ToLowerUnicode(MerchCheck.CurrentLine.Text.ToString());
					for (const TCHAR* BadWord : ForbiddenGoods)
					{
						if (LowerLine.Contains(BadWord))
						{
							bMerchantHasConcreteGoods = true;
						}
					}
				}
			}
		}
	}
	TEST_ASSERT(!bMerchantHasConcreteGoods, L"Merchant has ZERO hardcoded mentions of concrete items across all dialogue events");
}

void Test_Phase5_SafeZone_And_WeaponReactions()
{
	std::wcout << L"Running Test_Phase5_SafeZone_And_WeaponReactions..." << std::endl;

	// 1. UNPCWeaponComponent state machine (Player keys 1 & 2 + SafeZone nested counter)
	UNPCWeaponComponent PlayerWeapon;
	TEST_ASSERT(!PlayerWeapon.bHasWeapon && !PlayerWeapon.bWeaponDrawn, L"Starts unarmed and sheathed");
	TEST_ASSERT(PlayerWeapon.DrawWeapon() == false, L"Cannot draw weapon when !bHasWeapon");
	TEST_ASSERT(PlayerWeapon.ToggleWeapon() == false, L"ToggleWeapon returns false when !bHasWeapon");

	int32 StateBroadcasts = 0;
	PlayerWeapon.OnWeaponStateChanged.AddLambda([&](bool, bool) { StateBroadcasts++; });

	PlayerWeapon.ToggleHasWeapon(); // Key 2 -> give sword
	TEST_ASSERT(PlayerWeapon.bHasWeapon == true && PlayerWeapon.bWeaponDrawn == false, L"ToggleHasWeapon enables weapon (holstered)");
	TEST_ASSERT(PlayerWeapon.ToggleWeapon() == true && PlayerWeapon.bWeaponDrawn == true, L"Key 1 draws weapon");
	TEST_ASSERT(PlayerWeapon.ToggleWeapon() == true && PlayerWeapon.bWeaponDrawn == false, L"Key 1 again sheathes weapon");
	PlayerWeapon.DrawWeapon();
	PlayerWeapon.ToggleHasWeapon(); // Key 2 -> remove weapon while drawn
	TEST_ASSERT(PlayerWeapon.bHasWeapon == false && PlayerWeapon.bWeaponDrawn == false, L"Removing weapon auto-clears bWeaponDrawn");
	TEST_ASSERT(StateBroadcasts >= 4, L"OnWeaponStateChanged fired for transitions");

	// Nested SafeZone on weapon component
	PlayerWeapon.EnterSafeZone();
	PlayerWeapon.EnterSafeZone();
	TEST_ASSERT(PlayerWeapon.bInSafeZone == true && PlayerWeapon.SafeZoneOverlapCount == 2, L"Nested SafeZone enter on WeaponComponent");
	PlayerWeapon.ExitSafeZone();
	TEST_ASSERT(PlayerWeapon.bInSafeZone == true, L"Still in SafeZone with count=1");
	PlayerWeapon.ExitSafeZone();
	TEST_ASSERT(PlayerWeapon.bInSafeZone == false, L"Exited SafeZone with count=0");

	// 2. Per-class reactions to Player drawing a sword within 6m (inside vs outside SafeZone)
	// 2a. Civilian outside SafeZone -> Alert + OnPlayerWeaponDrawnNear(false), does NOT draw weapon
	UNPCDecisionComponent Civ;
	Civ.ApplyDefaultClassPreset(ENPCCharacterClass::Civilian);
	bool bCivReacted = false;
	bool bCivWasSafe = true;
	Civ.OnPlayerWeaponDrawnNear.AddLambda([&](bool bSafe) { bCivReacted = true; bCivWasSafe = bSafe; });
	Civ.SyncWorldState(4.0f, false); // unarmed initially
	TEST_ASSERT(!bCivReacted, L"No weapon reaction while player is unarmed");
	Civ.SyncWorldState(4.0f, true); // player draws sword at 4m (< 6m)!
	TEST_ASSERT(bCivReacted && !bCivWasSafe, L"Civilian reacts to player drawing sword outside SafeZone");
	TEST_ASSERT(Civ.EmotionalState == ENPCEmotionalState::Alert && !Civ.bWeaponDrawn, L"Civilian enters Alert (remains unarmed)");

	// Cooldown blocks immediate re-trigger on rapid sheath/draw
	bCivReacted = false;
	Civ.SyncWorldState(4.0f, false);
	Civ.SyncWorldState(4.0f, true);
	TEST_ASSERT(!bCivReacted, L"5s cooldown prevents weapon reaction spam");
	Civ.UpdateEmotionalDecay(5.5f);
	Civ.SyncWorldState(4.0f, false);
	Civ.SyncWorldState(4.0f, true);
	TEST_ASSERT(bCivReacted, L"Weapon reaction fires again after 5s cooldown expires");

	// 2b. Bandit outside SafeZone -> Alert AND draws his own sword immediately!
	UNPCDecisionComponent Bandit;
	Bandit.ApplyDefaultClassPreset(ENPCCharacterClass::Bandit);
	bool bBanditDrewOwnSword = false;
	Bandit.OnWeaponDrawRequested.AddLambda([&](bool bDraw) { bBanditDrewOwnSword = bDraw; });
	Bandit.SyncWorldState(3.5f, false);
	Bandit.SyncWorldState(3.5f, true);
	TEST_ASSERT(Bandit.bWeaponDrawn == true && bBanditDrewOwnSword == true,
		L"Bandit outside SafeZone draws his own sword when player draws weapon nearby");

	// 2c. Guard INSIDE SafeZone -> warns with SafeZone_Reminder (bSafe=true), does NOT draw lethal attack
	UNPCDecisionComponent GuardSafe;
	GuardSafe.ApplyDefaultClassPreset(ENPCCharacterClass::Guard);
	GuardSafe.EnterSafeZone();
	bool bGuardSafeNotified = false;
	GuardSafe.OnPlayerWeaponDrawnNear.AddLambda([&](bool bSafe) { bGuardSafeNotified = bSafe; });
	GuardSafe.SyncWorldState(3.0f, false);
	GuardSafe.SyncWorldState(3.0f, true);
	TEST_ASSERT(bGuardSafeNotified == true, L"Guard inside SafeZone fires OnPlayerWeaponDrawnNear(true)");
	TEST_ASSERT(GuardSafe.bWeaponDrawn == false, L"Guard inside SafeZone warns verbally first without drawing sword");

	// 2d. Player draws sword FAR away (> 6m, e.g. 9m) -> ignored!
	UNPCDecisionComponent MerchFar;
	MerchFar.ApplyDefaultClassPreset(ENPCCharacterClass::Merchant);
	bool bMerchFarReacted = false;
	MerchFar.OnPlayerWeaponDrawnNear.AddLambda([&](bool) { bMerchFarReacted = true; });
	MerchFar.SyncWorldState(9.0f, false);
	MerchFar.SyncWorldState(9.0f, true);
	TEST_ASSERT(!bMerchFarReacted, L"NPC at 9m (> 6m) ignores player drawing sword");

	// 3. Distinct 3-line banks for SafeZone_Reminder vs Player_Weapon_Drawn across all 5 classes
	const ENPCCharacterClass AllClasses[5] = {
		ENPCCharacterClass::Civilian,
		ENPCCharacterClass::Merchant,
		ENPCCharacterClass::Guard,
		ENPCCharacterClass::Bandit,
		ENPCCharacterClass::Boss
	};
	int32 DistinctWeaponBanks = 0;
	for (ENPCCharacterClass Cls : AllClasses)
	{
		UNPCDialogueComponent Dlg;
		Dlg.CharacterClass = Cls;
		Dlg.MinSecondsBetweenLines = 0.0f;

		FString SafeLines[3];
		FString WildLines[3];
		for (int32 k = 0; k < 3; ++k)
		{
			Dlg.AdvanceClock(5.0f);
			Dlg.Say(ENPCSpeechEvent::SafeZone_Reminder, ENPCSentiment::Aggressive);
			SafeLines[k] = Dlg.CurrentLine.Text.ToString();

			Dlg.AdvanceClock(5.0f);
			Dlg.Say(ENPCSpeechEvent::Player_Weapon_Drawn, ENPCSentiment::Aggressive);
			WildLines[k] = Dlg.CurrentLine.Text.ToString();
		}
		const bool bSafeUnique = (SafeLines[0] != SafeLines[1]) && (SafeLines[0] != SafeLines[2]) && (SafeLines[1] != SafeLines[2]);
		const bool bWildUnique = (WildLines[0] != WildLines[1]) && (WildLines[0] != WildLines[2]) && (WildLines[1] != WildLines[2]);
		// Ensure SafeZone_Reminder and Player_Weapon_Drawn banks are distinct sets
		bool bOverlap = false;
		for (int32 a = 0; a < 3; ++a)
			for (int32 b = 0; b < 3; ++b)
				if (SafeLines[a] == WildLines[b]) bOverlap = true;

		if (bSafeUnique && bWildUnique && !bOverlap)
		{
			DistinctWeaponBanks++;
		}
	}
	TEST_ASSERT(DistinctWeaponBanks == 5,
		L"All 5 classes have distinct 3-line banks for SafeZone_Reminder vs Player_Weapon_Drawn");
}

void Test_Phase6_Animations_Montages_And_AnimInstance()
{
	std::wcout << L"Running Test_Phase6_Animations_Montages_And_AnimInstance..." << std::endl;

	// 1. UNPCAnimationSetData lookup & override priority in UNPCActionExecutorComponent
	UAnimMontage AM_Talk; AM_Talk.DebugName = L"AM_Talk";
	UAnimMontage AM_AttackDefault; AM_AttackDefault.DebugName = L"AM_AttackDefault";
	UAnimMontage AM_AttackBandit; AM_AttackBandit.DebugName = L"AM_AttackBandit";
	UAnimMontage AM_Cower; AM_Cower.DebugName = L"AM_Cower";

	UNPCAnimationSetData AnimSet;
	{
		FNPCActionMontageEntry E1; E1.Montage = &AM_Talk; E1.PlayRate = 1.15f;
		AnimSet.ActionMontages.Add(ENPCActionType::TALK_GESTURE, E1);

		FNPCActionMontageEntry E2; E2.Montage = &AM_AttackDefault; E2.PlayRate = 5.0f; // clamped to 3.0f
		AnimSet.ActionMontages.Add(ENPCActionType::ATTACK_PRIMARY, E2);

		FNPCActionMontageEntry E3; E3.Montage = &AM_Cower; E3.PlayRate = 1.0f;
		AnimSet.ActionMontages.Add(ENPCActionType::SURRENDER_COWER, E3);
	}

	float PlayRate = 0.0f;
	TEST_ASSERT(AnimSet.FindMontage(ENPCActionType::TALK_GESTURE, PlayRate) == &AM_Talk && FMath::Abs(PlayRate - 1.15f) < 0.01f,
		L"AnimationSet finds AM_Talk with PlayRate 1.15");
	TEST_ASSERT(AnimSet.FindMontage(ENPCActionType::ATTACK_PRIMARY, PlayRate) == &AM_AttackDefault && FMath::Abs(PlayRate - 3.0f) < 0.01f,
		L"AnimationSet clamps PlayRate to 3.0");
	TEST_ASSERT(AnimSet.FindMontage(ENPCActionType::IDLE, PlayRate) == nullptr,
		L"Unassigned action returns nullptr");

	UNPCActionExecutorComponent Exec;
	Exec.AnimationSet = &AnimSet;
	Exec.ActionMontageOverrides.Add(ENPCActionType::ATTACK_PRIMARY, &AM_AttackBandit);

	TEST_ASSERT(Exec.ResolveMontageForAction(ENPCActionType::ATTACK_PRIMARY, PlayRate) == &AM_AttackBandit,
		L"ActionMontageOverrides takes priority over AnimationSet");
	TEST_ASSERT(Exec.ResolveMontageForAction(ENPCActionType::TALK_GESTURE, PlayRate) == &AM_Talk,
		L"Falls back cleanly to AnimationSet when no override exists");

	// 2. Auto montage playback & clean interruption on FLEE / IDLE / APPROACH
	Exec.ExecuteAction(ENPCActionType::TALK_GESTURE);
	TEST_ASSERT(Exec.ActivePlayingMontage == &AM_Talk, L"TALK_GESTURE auto-plays AM_Talk");

	Exec.ExecuteAction(ENPCActionType::SURRENDER_COWER);
	TEST_ASSERT(Exec.ActivePlayingMontage == &AM_Cower, L"SURRENDER_COWER switches active montage to AM_Cower");

	Exec.ExecuteAction(ENPCActionType::FLEE);
	TEST_ASSERT(Exec.ActivePlayingMontage == nullptr && Exec.bIsFleeing == true,
		L"FLEE stops lingering AM_Cower montage so NPC sprints cleanly");

	// Non-panic IDLE also clears active montage
	Exec.bIsFleeing = false;
	Exec.ExecuteAction(ENPCActionType::TALK_GESTURE);
	TEST_ASSERT(Exec.ActivePlayingMontage == &AM_Talk, L"Re-played AM_Talk");
	Exec.ExecuteAction(ENPCActionType::IDLE);
	TEST_ASSERT(Exec.ActivePlayingMontage == nullptr, L"IDLE stops active gesture montage");

	Exec.ExecuteAction(ENPCActionType::TALK_GESTURE);
	Exec.ExecuteAction(ENPCActionType::APPROACH);
	TEST_ASSERT(Exec.ActivePlayingMontage == nullptr, L"APPROACH without dedicated montage stops stationary talk gesture");

	// 3. UNPCAnimInstance Head LookAt math (clamping + rear rejection + range gate)
	FRotator LookRot;
	const FVector NPCEye(0.0f, 0.0f, 160.0f);
	const FVector NPCFwd(1.0f, 0.0f, 0.0f);

	// Straight ahead at 3m -> Yaw ~0, Pitch ~0
	TEST_ASSERT(UNPCAnimInstance::ComputeClampedHeadLookAt(
		NPCEye, NPCFwd, FVector(300.0f, 0.0f, 160.0f), 8.0f, 55.0f, 25.0f, LookRot) == true,
		L"Head LookAt succeeds for player 3m straight ahead");
	TEST_ASSERT(FMath::Abs(LookRot.Yaw) < 1.0f && FMath::Abs(LookRot.Pitch) < 1.0f,
		L"Straight-ahead Head LookAt produces near-zero Yaw & Pitch");

	// 30 deg to the right (+Y) and slightly higher (+50 cm) -> Yaw ~30, Pitch > 0
	TEST_ASSERT(UNPCAnimInstance::ComputeClampedHeadLookAt(
		NPCEye, NPCFwd, FVector(260.0f, 150.0f, 210.0f), 8.0f, 55.0f, 25.0f, LookRot) == true,
		L"Head LookAt succeeds at 30 deg right");
	TEST_ASSERT(LookRot.Yaw > 25.0f && LookRot.Yaw < 35.0f && LookRot.Pitch > 5.0f,
		L"Head LookAt computes signed Yaw (~30 deg) and positive Pitch");

	// Extreme 80 deg left (-Y) -> clamped to -55 deg
	TEST_ASSERT(UNPCAnimInstance::ComputeClampedHeadLookAt(
		NPCEye, NPCFwd, FVector(52.0f, -295.0f, 160.0f), 8.0f, 55.0f, 25.0f, LookRot) == true,
		L"Head LookAt at 80 deg left is still inside front arc");
	TEST_ASSERT(FMath::Abs(LookRot.Yaw - (-55.0f)) < 0.5f,
		L"Extreme 80 deg left Yaw is safely clamped to -55 deg");

	// Directly behind NPC (-X) -> rejected (zero rotation, no owl-neck!)
	TEST_ASSERT(UNPCAnimInstance::ComputeClampedHeadLookAt(
		NPCEye, NPCFwd, FVector(-300.0f, 0.0f, 160.0f), 8.0f, 55.0f, 25.0f, LookRot) == false,
		L"Head LookAt rejects target directly behind NPC");
	TEST_ASSERT(FMath::Abs(LookRot.Yaw) < 0.01f && FMath::Abs(LookRot.Pitch) < 0.01f,
		L"Rejected rear target resets LookRot to zero");

	// Too far (12m > 8m) -> rejected
	TEST_ASSERT(UNPCAnimInstance::ComputeClampedHeadLookAt(
		NPCEye, NPCFwd, FVector(1200.0f, 0.0f, 160.0f), 8.0f, 55.0f, 25.0f, LookRot) == false,
		L"Head LookAt rejects target beyond MaxDistanceMeters (12m > 8m)");

	// 4. UNPCAnimInstance::SyncStateFromComponents mirrors live Decision / Executor / Weapon state
	UNPCDecisionComponent GuardDec;
	GuardDec.ApplyDefaultClassPreset(ENPCCharacterClass::Guard);
	GuardDec.SyncWorldState(2.5f, false);
	GuardDec.RequestDecisionFromSpeech(TEXT("Убью тебя!"), ENPCIntent::Threat, ENPCSentiment::Aggressive, 0.96f, 0.85f);

	UNPCWeaponComponent GuardWeapon;
	GuardWeapon.SetHasWeapon(true);
	GuardWeapon.DrawWeapon();

	UNPCActionExecutorComponent GuardExec;
	GuardExec.ExecuteAction(ENPCActionType::READY_WEAPON);

	UNPCAnimInstance AnimInst;
	AnimInst.SyncStateFromComponents(&GuardDec, &GuardExec, &GuardWeapon);
	TEST_ASSERT(AnimInst.bIsHostile == true && AnimInst.bIsPanicked == false, L"AnimInstance syncs Hostile emotional state");
	TEST_ASSERT(AnimInst.bWeaponDrawn == true, L"AnimInstance syncs bWeaponDrawn=true");
	TEST_ASSERT(AnimInst.ActiveAction == ENPCActionType::READY_WEAPON && AnimInst.bIsFleeing == false,
		L"AnimInstance syncs ActiveAction and bIsFleeing");
}

void Test_EnglishDialogueBank_And_AutoLanguage()
{
	std::wcout << L"Running Test_EnglishDialogueBank_And_AutoLanguage..." << std::endl;

	auto HasAnyCyrillic = [](const FString& Str) -> bool {
		for (int32 i = 0; i < Str.Len(); ++i)
		{
			if (Str[i] >= 0x0400 && Str[i] <= 0x04FF)
			{
				return true;
			}
		}
		return false;
	};

	// 1. All 5 classes x key events produce pure English (0 Cyrillic characters) when Language == "en"
	const ENPCCharacterClass Classes[] = {
		ENPCCharacterClass::Guard,
		ENPCCharacterClass::Merchant,
		ENPCCharacterClass::Bandit,
		ENPCCharacterClass::Boss,
		ENPCCharacterClass::Civilian
	};
	const ENPCSpeechEvent Events[] = {
		ENPCSpeechEvent::Greeting_First,
		ENPCSpeechEvent::Farewell,
		ENPCSpeechEvent::Gratitude_Reply,
		ENPCSpeechEvent::Trade_Open,
		ENPCSpeechEvent::Quest_Offer,
		ENPCSpeechEvent::Lore_Answer,
		ENPCSpeechEvent::Warn,
		ENPCSpeechEvent::Threat_Reaction_Fear,
		ENPCSpeechEvent::Threat_Reaction_Aggro,
		ENPCSpeechEvent::Call_Backup,
		ENPCSpeechEvent::Player_Weapon_Drawn,
		ENPCSpeechEvent::SafeZone_Reminder,
		ENPCSpeechEvent::Flee_Start,
		ENPCSpeechEvent::Attention_Call,
		ENPCSpeechEvent::Self_Introduction,
		ENPCSpeechEvent::General_Reply,
		ENPCSpeechEvent::Incomprehension,
		ENPCSpeechEvent::Question_Acknowledge
	};

	bool bAllEnglishClean = true;
	for (ENPCCharacterClass Cls : Classes)
	{
		UNPCDialogueComponent Dlg;
		Dlg.CharacterClass = Cls;
		Dlg.Language = TEXT("en");
		Dlg.DisplayName = FText::FromString(NIRTypeHelpers::CharacterClassToDisplayName(Cls, TEXT("en")));
		Dlg.MinSecondsBetweenLines = 0.0f;

		for (ENPCSpeechEvent Evt : Events)
		{
			FNPCDialogueLine Line;
			if (!Dlg.PickLine(Evt, Line, ENPCSentiment::Neutral) || Line.Text.IsEmpty() || HasAnyCyrillic(Line.Text.ToString()))
			{
				bAllEnglishClean = false;
			}
		}
	}
	TEST_ASSERT(bAllEnglishClean, L"All 5 classes x 18 events produce non-empty pure English lines (0 Cyrillic)");

	// 2. Self_Introduction substitutes English identity names (Walter for Merchant, Lydia for Guard)
	UNPCDialogueComponent MerchDlg;
	MerchDlg.CharacterClass = ENPCCharacterClass::Merchant;
	MerchDlg.Language = TEXT("en");
	MerchDlg.DisplayName = FText::FromString(TEXT("Merchant"));
	FNPCDialogueLine MerchIntro;
	TEST_ASSERT(MerchDlg.PickLine(ENPCSpeechEvent::Self_Introduction, MerchIntro, ENPCSentiment::Friendly),
		L"Merchant picks English Self_Introduction");
	TEST_ASSERT(MerchIntro.Text.ToString().Contains(TEXT("Walter")) && !HasAnyCyrillic(MerchIntro.Text.ToString()),
		L"English Merchant intro contains 'Walter' and zero Cyrillic");

	// 3. Auto-language switching: default RU NPC spoken to in English switches Language, DisplayName & reply to EN!
	UNPCDecisionComponent GuardDec;
	GuardDec.ApplyDefaultClassPreset(ENPCCharacterClass::Guard);
	UNPCDialogueComponent GuardDlg;
	GuardDlg.SyncFromDecisionComponent(&GuardDec);
	TEST_ASSERT(GuardDlg.Language == TEXT("ru"), L"Guard starts in RU by default");

	GuardDlg.UpdateLanguageFromUtterance(TEXT("Hello guard, how are you?"));
	TEST_ASSERT(GuardDlg.Language == TEXT("en"), L"English player utterance auto-switches Dialogue Language to 'en'");
	TEST_ASSERT(GuardDlg.DisplayName.ToString() == TEXT("Guard"), L"Generic Russian DisplayName auto-updates to 'Guard'");
	TEST_ASSERT(GuardDec.PreferredLanguage == TEXT("en"), L"Sibling DecisionComponent PreferredLanguage auto-syncs to 'en'");

	FNPCDialogueLine EnGreet;
	TEST_ASSERT(GuardDlg.PickLine(ENPCSpeechEvent::Greeting_First, EnGreet, ENPCSentiment::Friendly),
		L"Guard picks English greeting after auto-switch");
	TEST_ASSERT(!HasAnyCyrillic(EnGreet.Text.ToString()), L"Auto-switched Guard greeting has zero Cyrillic");

	// 4. Switching back to Russian when player speaks Russian
	GuardDlg.UpdateLanguageFromUtterance(TEXT("Привет, стражник!"));
	TEST_ASSERT(GuardDlg.Language == TEXT("ru"), L"Russian player utterance switches Dialogue Language back to 'ru'");
	TEST_ASSERT(GuardDec.PreferredLanguage == TEXT("ru"), L"Sibling DecisionComponent PreferredLanguage switches back to 'ru'");
}

int main()
{
	std::wcout << L"============================================================" << std::endl;
	std::wcout << L"NIR DECISION ENGINE C++ PLUGIN SYNC & COMPLIANCE TEST SUITE" << std::endl;
	std::wcout << L"============================================================" << std::endl;

	Test_UnarmedAttackValidation();
	Test_UnarmedWeaponActionsStrictlyForbidden();
	Test_BuildSafeFallbackPlan();
	Test_Tier1PreGate();
	Test_ViolenceWordsAndSentimentAwareDrop();
	Test_IncomprehensionReplies();
	Test_VoiceCapture_PushToTalk();
	Test_VoiceCapture_ToggleRecord();
	Test_VoiceCapture_DecisionIntegration();
	Test_VoiceCapture_AntiHallucination_Phase1();
	Test_BrainSubsystem_Phase2A();
	Test_CharacterClasses_And_Dialogue_Phase3();
	Test_VoiceRouter_DistanceAndCone_Phase4();
	Test_SafeZone_Weapon_Flee_And_EmotionLock_Phases5to7();
	Test_CyrillicUnicode_And_PanicDropProtection();
	Test_AttentionCall_And_NPCIdentity();
	Test_DialogueVariety_QuestionFlag_And_GenericMerchant();
	Test_Phase5_SafeZone_And_WeaponReactions();
	Test_Phase6_Animations_Montages_And_AnimInstance();
	Test_EnglishDialogueBank_And_AutoLanguage();

	std::wcout << L"============================================================" << std::endl;
	std::wcout << L"TEST RESULTS: " << g_PassedTests << L" PASSED, " << g_FailedTests << L" FAILED" << std::endl;
	std::wcout << L"============================================================" << std::endl;

	return (g_FailedTests == 0) ? 0 : 1;
}

