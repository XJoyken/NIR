// Copyright (c) 2026 NIR Project. All Rights Reserved.

using UnrealBuildTool;
using System.IO;

public class NIRDecisionEngine : ModuleRules
{
	public NIRDecisionEngine(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = ModuleRules.PCHUsageMode.UseExplicitOrSharedPCHs;

		string WhisperThirdPartyPath = Path.GetFullPath(Path.Combine(ModuleDirectory, "..", "ThirdParty", "whisper"));
		string OrtThirdPartyPath = Path.GetFullPath(Path.Combine(ModuleDirectory, "..", "ThirdParty", "onnxruntime"));

		PublicIncludePaths.AddRange(
			new string[] {
				Path.Combine(ModuleDirectory, "Public"),
				Path.Combine(WhisperThirdPartyPath, "include"),
				Path.Combine(OrtThirdPartyPath, "include")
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
				"NavigationSystem",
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

		// Dynamic runtime loading (FPlatformProcess::GetDllHandle) for whisper.cpp and ONNX Runtime.
		// No static linking, no HTTP server, 100% in-process native inference.
		string PlatformDir = null;
		string LibPattern = null;
		if (Target.Platform == UnrealTargetPlatform.Win64) { PlatformDir = "Win64"; LibPattern = "*.dll"; }
		else if (Target.Platform == UnrealTargetPlatform.Mac) { PlatformDir = "Mac"; LibPattern = "*.dylib"; }
		else if (Target.Platform == UnrealTargetPlatform.Linux) { PlatformDir = "Linux"; LibPattern = "*.so*"; }

		if (PlatformDir != null)
		{
			string WhisperLibPath = Path.Combine(WhisperThirdPartyPath, "lib", PlatformDir);
			if (Directory.Exists(WhisperLibPath) && Directory.GetFiles(WhisperLibPath, LibPattern).Length > 0)
			{
				PublicDefinitions.Add("WITH_WHISPER_LIB=1");
				foreach (string File in Directory.GetFiles(WhisperLibPath, LibPattern))
				{
					RuntimeDependencies.Add(File);
				}
			}
			else
			{
				System.Console.WriteLine("NIRDecisionEngine: whisper binaries not found in " + WhisperLibPath + " - speech recognition disabled.");
			}

			string OrtLibPath = Path.Combine(OrtThirdPartyPath, "lib", PlatformDir);
			if (Directory.Exists(OrtLibPath) && Directory.GetFiles(OrtLibPath, LibPattern).Length > 0)
			{
				PublicDefinitions.Add("WITH_ONNXRUNTIME_LIB=1");
				foreach (string File in Directory.GetFiles(OrtLibPath, LibPattern))
				{
					RuntimeDependencies.Add(File);
				}
			}
			else
			{
				System.Console.WriteLine("NIRDecisionEngine: ONNX Runtime binaries not found in " + OrtLibPath + " - falling back to offline heuristic.");
			}
		}

		DynamicallyLoadedModuleNames.AddRange(
			new string[]
			{
			}
		);
	}
}
