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

		// ThirdParty whisper library linking for Win64, Mac, Linux
		if (Target.Platform == UnrealTargetPlatform.Win64)
		{
			string LibPath = Path.Combine(WhisperThirdPartyPath, "lib", "Win64");
			if (Directory.Exists(LibPath))
			{
				PublicAdditionalLibraries.Add(Path.Combine(LibPath, "whisper.lib"));
			}
		}
		else if (Target.Platform == UnrealTargetPlatform.Mac)
		{
			string LibPath = Path.Combine(WhisperThirdPartyPath, "lib", "Mac");
			if (Directory.Exists(LibPath))
			{
				PublicAdditionalLibraries.Add(Path.Combine(LibPath, "libwhisper.dylib"));
			}
		}
		else if (Target.Platform == UnrealTargetPlatform.Linux)
		{
			string LibPath = Path.Combine(WhisperThirdPartyPath, "lib", "Linux");
			if (Directory.Exists(LibPath))
			{
				PublicAdditionalLibraries.Add(Path.Combine(LibPath, "libwhisper.so"));
			}
		}


		DynamicallyLoadedModuleNames.AddRange(
			new string[]
			{
			}
		);
	}
}

