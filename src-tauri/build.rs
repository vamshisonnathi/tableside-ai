fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // Needed for AXIsProcessTrusted() in diagnostics so the onboarding checklist can verify
        // Accessibility permission before hotkey text fixing runs.
        println!("cargo:rustc-link-lib=framework=ApplicationServices");
    }
    tauri_build::build()
}
