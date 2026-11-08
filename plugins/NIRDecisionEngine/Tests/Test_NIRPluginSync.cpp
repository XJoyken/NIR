// Copyright (c) 2026 NIR Project. All Rights Reserved.
// Standalone C++ Unit Test & Verification Suite for NIRDecisionEngine Plugin.

#include "MockUE.h"
#include "../Source/NIRDecisionEngine/Public/NPCDecisionTypes.h"
#include "../Source/NIRDecisionEngine/Public/NPCTransitionValidator.h"
#include "../Source/NIRDecisionEngine/Public/NPCDecisionComponent.h"
#include "../Source/NIRDecisionEngine/Public/NPCDiffusionWorker.h"
#include "../Source/NIRDecisionEngine/Public/NPCVoiceCaptureComponent.h"

// Include implementation files for monolithic test compilation
#include "../Source/NIRDecisionEngine/Private/NPCTransitionValidator.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCDecisionComponent.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCDiffusionWorker.cpp"
#include "../Source/NIRDecisionEngine/Private/NPCVoiceCaptureComponent.cpp"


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

	// De Morgan's Law Case B: Low confidence (0.52 < 0.80) EVEN WITH high margin (0.60 >= 0.55) -> MUST DROP!
	UNPCDecisionComponent CompLowConfHighMargin;
	CompLowConfHighMargin.RequestDecisionFromSpeech(
		TEXT("неуверенная речь но без конкурентов"),
		ENPCIntent::Other,
		ENPCSentiment::Neutral,
		0.52f,
		0.60f
	);
	TEST_ASSERT(CompLowConfHighMargin.CurrentPlan.bIsDrop == true, L"Neutral speech with low confidence (0.52) must drop");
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

	std::wcout << L"============================================================" << std::endl;
	std::wcout << L"TEST RESULTS: " << g_PassedTests << L" PASSED, " << g_FailedTests << L" FAILED" << std::endl;
	std::wcout << L"============================================================" << std::endl;

	return (g_FailedTests == 0) ? 0 : 1;
}

