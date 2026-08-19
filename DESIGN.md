# Meeting Transcriber Web Design System

## 0. Research Log

- Runtime reference: `http://localhost:8899/`, one local meeting-transcription screen inspected with browser DOM and `getComputedStyle` at the 1280px viewport.
- Extracted grammar: white header, light-gray page, 12px cards, 2px dashed upload zone, blue primary actions, one-line-per-word hotword editor, progress log, and TXT result panel.
- Skipped React tooling and external assets because this project has no React frontend and the target is a local single-screen utility.

## 1. Atmosphere & Identity

A quiet local workbench for turning a recording into an editable transcript. The signature is a clear handoff: the upload zone accepts the recording, the hotword card keeps recognition context visible, and the result card makes the TXT export the final action.

## 2. Color

| Role | Token | Value | Usage |
|------|-------|-------|-------|
| Page surface | `--color-page` | `#f5f6fa` | App background and result field |
| Card surface | `--color-card` | `#ffffff` | Header and cards |
| Text primary | `--color-text` | `#1f2430` | Headings and transcript |
| Text muted | `--color-muted` | `#6b7280` | Hints, labels, metadata |
| Border | `--color-border` | `#e2e5ec` | Cards, fields, separators |
| Accent | `--color-primary` | `#2f6fed` | Buttons, focus, active drop zone |
| Accent soft | `--color-primary-soft` | `#f0f5ff` | Active upload zone |
| Success | `--color-success` | `#16845a` | Completed state |
| Warning | `--color-warning` | `#d97706` | Quality warning |
| Error | `--color-danger` | `#dc2626` | Failed state |
| Log surface | `--color-log` | `#0f1420` | Processing log |
| Log text | `--color-log-text` | `#9fe8a0` | Processing log text |

Accent is reserved for actions and active states. Surfaces use borders and tonal contrast; no decorative gradients or imagery are needed for this operational tool.

## 3. Typography

| Level | Size | Weight | Line Height | Usage |
|-------|------|--------|-------------|-------|
| Page title | 18px | 600 | 1.4 | Header title |
| Section title | 15px | 500 | 1.4 | Card heading |
| Body | 16px | 400 | 1.6 | Upload copy and status |
| Body small | 14px | 400 | 1.6 | Transcript and actions |
| Caption | 12px | 400 | 1.4 | Hints and file metadata |
| Hotword editor | 13px | 400 | normal | Textarea |

Font stack: `-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif`. Monospace log text uses `ui-monospace, "SF Mono", Menlo, monospace`.

## 4. Spacing & Layout

All spacing uses a 4px base unit.

| Token | Value | Usage |
|-------|-------|-------|
| `--space-1` | 4px | Icon and label separation |
| `--space-2` | 8px | Compact control groups |
| `--space-3` | 12px | Field and log inner spacing |
| `--space-4` | 16px | Header and result padding |
| `--space-5` | 20px | Card separation |
| `--space-6` | 24px | Card padding |
| `--space-10` | 40px | Upload zone vertical padding |

Content width is 1040px with 24px page gutters on desktop. At widths below 640px, the page uses 16px gutters, the header stacks its tag below the title, and all controls remain one readable column without horizontal scrolling.

## 5. Components

### App header

- **Structure**: `header > h1 + status tag`
- **Variants**: desktop inline, mobile stacked
- **Spacing**: 16px vertical, 40px horizontal desktop; 16px mobile
- **States**: static
- **Accessibility**: page title is the `h1`; status tag is supplementary text
- **Motion**: none

### Upload card

- **Structure**: card heading, drop target, hidden file input, selected-file metadata, original audio player, progress region
- **Variants**: empty, file selected, audio playing, running, completed, error
- **Spacing**: 24px card padding; 40px/20px drop target padding
- **States**: default, hover, drag-over, focus, disabled while running, error
- **Accessibility**: keyboard-activatable button-like drop target, visible focus ring, file input label
- **Motion**: 200ms border/background transition; progress width transition only

### Original audio player

- **Structure**: native audio controls with an accessible label and selected-file object URL
- **States**: hidden, ready, playing, paused, ended
- **Behavior**: appears after an audio file is selected; releases the previous object URL when the selection changes or is cleared; while playing, stays fixed near the top of the viewport so playback remains reachable during scrolling
- **Accessibility**: native controls, explicit accessible name, keyboard and touch operable
- **Motion**: no decorative animation; fixed positioning communicates the active playback state

### Hotwords card

- **Structure**: heading, labelled textarea, TXT import button, save button, explanatory hint
- **Variants**: loaded, edited, saving, saved, error
- **Spacing**: 24px card padding; 10px textarea padding; 8px control gap
- **States**: default, hover, focus, disabled while saving, saved, error
- **Accessibility**: explicit label, keyboard focus, status announced through live region
- **Motion**: 150ms button opacity transition

### Result card

- **Structure**: heading, summary stats, transcript preformatted region, edit/download/minutes actions, editable transcript, speaker replacement controls, minutes panel, email address input
- **Variants**: hidden, populated, editing, saving, saved, generating minutes, minutes ready, email sending, quality warning
- **Spacing**: 24px card padding; 16px result field padding; 12px action gap
- **States**: loading, populated, warning
- **Accessibility**: result status is announced; transcript uses readable preformatted text; download is a real link
- **Motion**: opacity/transform entry only when shown; disabled under reduced motion

### Meeting minutes panel

- **Structure**: generated Markdown preview, minutes download action, email address input, send action, live status
- **States**: hidden, generating, ready, sending, sent, error
- **Behavior**: generates from the current saved transcript through Hermes; saving transcript edits invalidates the cached minutes; email sending prefers an authenticated local `gog` Gmail CLI and falls back to SMTP when `gog` is unavailable
- **Accessibility**: labelled email input, native download link, live status for generation and sending

### Result editor

- **Structure**: labelled textarea, source-speaker select, replacement-name input, replace-all action, cancel/save actions
- **States**: closed, editing, unsaved, saving, saved, error
- **Behavior**: direct text edits update the result preview immediately; speaker replacement changes every matching label while preserving timestamps; saved edits update the TXT download
- **Accessibility**: every control has an accessible label; save status uses a live region; editor remains usable at mobile widths

### Speaker voiceprint matching

- **Storage**: local JSON profile store at `~/.config/meeting-transcriber/speaker-profiles.json`
- **Enrollment**: when an edited transcript replaces a speaker label with a name and is saved, the matching
  time-aligned audio embedding is registered under that name
- **Recognition**: configured 3D-Speaker embeddings are compared with saved profiles; matches above cosine
  similarity `0.55` use the saved name, while low-confidence matches keep the original `SPEAKER_##` label
- **Diarization**: when at least two profiles exist and local segmentation assets are available, Web uses the
  profile count as the diarization cluster count before applying saved names
- **Fallback**: without a configured model, transcription and editing keep the existing VibeVoice-only behavior

### Button

- **Structure**: native `button` or `a` with label
- **Variants**: primary, secondary
- **Spacing**: 8px 18px padding; 8px radius
- **States**: default, hover, active, focus, disabled
- **Accessibility**: native keyboard behavior and visible focus ring
- **Motion**: 150ms opacity transition

## 6. Motion & Interaction

| Type | Duration | Easing | Usage |
|------|----------|--------|-------|
| Control feedback | 150ms | ease-out | Button opacity and focus |
| Drop-zone state | 200ms | ease-in-out | Drag-over border and tint |
| Progress | 400ms | ease | Progress width |

Only opacity, transform, background, border color, and progress width are animated. `prefers-reduced-motion` disables non-essential transitions.

## 7. Depth & Surface

Strategy: borders-only with tonal contrast. Cards use a 1px `--color-border` outline and white surface; the page and result field use `--color-page`. No box shadows are used.

## 8. Accessibility Constraints & Accepted Debt

### Constraints

- Target WCAG 2.2 AA contrast for body text and controls.
- Every input has a visible label or accessible name.
- Every interactive element is keyboard reachable with a visible focus state.
- Transcript text remains selectable and scrollable at mobile widths.
- Non-essential motion respects `prefers-reduced-motion`.

### Accepted Debt

| Item | Location | Why accepted | Owner / Exit |
|------|----------|--------------|--------------|
| No waveform preview | Upload card | The current product only needs transcription and TXT export | Add when audio review becomes a requested workflow |
| Polling rather than streaming progress | Result API | Reuses the existing synchronous pipeline with a small local server | Replace with event streaming if progress granularity becomes insufficient |
