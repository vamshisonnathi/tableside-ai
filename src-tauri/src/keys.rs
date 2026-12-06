//! Synthesises the copy/paste keystrokes that move text in and out of the focused app.

use enigo::{Direction, Enigo, Key, Keyboard, Settings as EnigoSettings};
use tauri::AppHandle;

#[cfg(target_os = "macos")]
const MODIFIER: Key = Key::Meta;
#[cfg(not(target_os = "macos"))]
const MODIFIER: Key = Key::Control;

#[cfg(target_os = "macos")]
const PERMISSION_HINT: &str =
    "Grant TableSide AI Accessibility access in System Settings \u{2192} Privacy & Security \u{2192} Accessibility, then try again.";
#[cfg(not(target_os = "macos"))]
const PERMISSION_HINT: &str = "TableSide AI needs permission to simulate key presses.";

pub async fn copy(app: &AppHandle) -> Result<(), String> {
    run_chord(app, 'c').await
}

pub async fn paste(app: &AppHandle) -> Result<(), String> {
    run_chord(app, 'v').await
}

/// Runs Enigo on the Tauri main thread because macOS HIToolbox (`TSMGetInputSourceProperty`)
/// triggers `dispatch_assert_queue(main_queue)` (`SIGTRAP`) when invoked from worker threads.
async fn run_chord(app: &AppHandle, letter: char) -> Result<(), String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    app.run_on_main_thread(move || {
        let _ = tx.send(chord(letter));
    })
    .map_err(|e| format!("Couldn't schedule the keyboard action: {e}"))?;

    rx.await
        .map_err(|_| "Keyboard action was interrupted before finishing.".to_string())?
}

fn chord(letter: char) -> Result<(), String> {
    let mut enigo = Enigo::new(&EnigoSettings::default())
        .map_err(|e| format!("Couldn't control the keyboard ({e}). {PERMISSION_HINT}"))?;

    // Release Shift and Control briefly in case the user triggered Cmd/Ctrl+Shift+G and hasn't lifted them yet.
    let _ = enigo.key(Key::Shift, Direction::Release);
    let _ = enigo.key(Key::Control, Direction::Release);

    enigo
        .key(MODIFIER, Direction::Press)
        .map_err(|e| format!("Couldn't press the modifier key ({e}). {PERMISSION_HINT}"))?;

    let typed = enigo
        .key(Key::Unicode(letter), Direction::Click)
        .map_err(|e| format!("Couldn't send the key press ({e}). {PERMISSION_HINT}"));

    // Always let the modifier go, even if the letter failed.
    let released = enigo
        .key(MODIFIER, Direction::Release)
        .map_err(|e| format!("Couldn't release the modifier key ({e}). {PERMISSION_HINT}"));

    typed.and(released)
}
