fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    if target_os == "macos" {
        // Needed for AXIsProcessTrusted() in diagnostics so the onboarding checklist can verify
        // Accessibility permission before hotkey text fixing runs.
        println!("cargo:rustc-link-lib=framework=ApplicationServices");
    }

    tauri_build::build();

    // Tauri's build script embeds the Common Controls v6 Windows manifest only into `bin` targets,
    // which makes `cargo test` (`tableside_ai_lib`) fail on Windows MSVC with 0xc0000139
    // (STATUS_ENTRYPOINT_NOT_FOUND). Embed the manifest for test binaries while keeping `/MANIFEST:NO`
    // on bins so `tauri-build`'s compiled resources don't collide.
    if target_os == "windows" && target_env == "msvc" {
        if let Ok(out_dir) = std::env::var("OUT_DIR") {
            let manifest_path = std::path::PathBuf::from(out_dir).join("windows-test-manifest.xml");
            let manifest_xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <dependency>
    <dependentAssembly>
      <assemblyIdentity
        type="win32"
        name="Microsoft.Windows.Common-Controls"
        version="6.0.0.0"
        processorArchitecture="*"
        publicKeyToken="6595b64144ccf1df"
        language="*"
      />
    </dependentAssembly>
  </dependency>
</assembly>
"#;
            if std::fs::write(&manifest_path, manifest_xml).is_ok() {
                println!("cargo:rustc-link-arg=/MANIFEST:EMBED");
                println!("cargo:rustc-link-arg=/MANIFESTINPUT:{}", manifest_path.display());
                println!("cargo:rustc-link-arg-bins=/MANIFEST:NO");
            }
        }
    }
}
