// Copyright (c) 2026 NIR Project. All Rights Reserved.

using UnrealBuildTool;
using System.IO;

public class NIRDecisionEngine : ModuleRules
{
	public NIRDecisionEngine(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = ModuleRules.PCHUsageMode.UseExplicitOrSharedPCHs;

		string WhisperThirdPartyPath = Path.GetFullPath(Path.Combine(ModuleDirectory, "..", "ThirdParty", "whisper"));

		PublicIncludePaths.AddRange(
			new string[] {
				Path.Combine(ModuleDirectory, "Public"),
				Path.Combine(WhisperThirdPartyPath, "include")
			}
		);

		PrivateIncludePaths.AddRange(
			new string[] {
				Path.Combine(ModuleDirectory, "Private")
			}
		);

		PublicDependencyModuleNames.AddRange(
			new string[]
			{
				"Core",
				"CoreUObject",
				"Engine",
				"InputCore",
				"AIModule",
				"Voice",
				"AudioCaptureCore"
			}
		);

		PrivateDependencyModuleNames.AddRange(
			new string[]
			{
				"Projects",
				"RenderCore"
			}
		);

		// whisper.cpp is NOT linked statically: the shared library is loaded at runtime
		// (FPlatformProcess::GetDllHandle) from ThirdParty/whisper/lib/<Platform>.
		// Here we only (a) enable the code path and (b) stage the binaries for packaged builds.
		string PlatformDir = null;
		string LibPattern = null;
		if (Target.Platform == UnrealTargetPlatform.Win64) { PlatformDir = "Win64"; LibPattern = "*.dll"; }
		else if (Target.Platform == UnrealTargetPlatform.Mac) { PlatformDir = "Mac"; LibPattern = "*.dylib"; }
		else if (Target.Platform == UnrealTargetPlatform.Linux) { PlatformDir = "Linux"; LibPattern = "*.so*"; }

		if (PlatformDir != null)
		{
			string LibPath = Path.Combine(WhisperThirdPartyPath, "lib", PlatformDir);
			if (Directory.Exists(LibPath) && Directory.GetFiles(LibPath, LibPattern).Length > 0)
			{
				PublicDefinitions.Add("WITH_WHISPER_LIB=1");
				foreach (string File in Directory.GetFiles(LibPath, LibPattern))
				{
					RuntimeDependencies.Add(File);
				}
			}
			else
			{
				System.Console.WriteLine("NIRDecisionEngine: whisper binaries not found in " + LibPath + " - speech recognition disabled.");
			}
		}

		DynamicallyLoadedModuleNames.AddRange(
			new string[]
			{
			}
		);
	}
}

