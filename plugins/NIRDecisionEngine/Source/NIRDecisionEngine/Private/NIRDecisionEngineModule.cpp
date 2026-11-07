// Copyright (c) 2026 NIR Project. All Rights Reserved.

#include "NIRDecisionEngineModule.h"

DEFINE_LOG_CATEGORY(LogNIRDecisionEngine);

class FNIRDecisionEngineModule : public INIRDecisionEngineModule
{
public:
	virtual void StartupModule() override
	{
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NIRDecisionEngine module started. DDM and NLU runtime initialized."));
	}

	virtual void ShutdownModule() override
	{
		UE_LOG(LogNIRDecisionEngine, Log, TEXT("NIRDecisionEngine module shutdown."));
	}
};

IMPLEMENT_MODULE(FNIRDecisionEngineModule, NIRDecisionEngine)

