# itube `screenplay.txt` Format Specification

This document defines the exact text format that itube's `make_video.py` (via
`script2scenes.py`) can parse. Any tool or LLM that produces a `screenplay.txt`
must follow this format, or parsing will fail (nameless faces, 0 scenes, wrong
voices, etc.).

Paste this spec to any assistant before asking it to write a screenplay, so the
output is guaranteed to load in `make_video.py`.

---

## Overall structure

```
[START_OF_SCRIPT]

<Character Asset Block 1>
<Character Asset Block 2>
...

[Title]: <title text>
[TitleImage]: <English image prompt>

[Scene 1]
...
[Scene 2]
...

[END_OF_SCRIPT]
```

The whole document is wrapped in `[START_OF_SCRIPT]` / `[END_OF_SCRIPT]`.
Order inside: character assets first, then the title page, then the numbered
scene sequence.

---

## Part 1 — Character Asset Blocks

Each character is **exactly three lines, each alone on its own line**:

```
[Character 1]: 名字
Gender: 男
Visual Profile (English): <English physical description>
```

- **Line 1 — `[Character N]: Name`** — N is a sequence number. The name must be
  alone on this line, never merged with other text or slash-joined. A missing
  name line breaks the whole character library and scrambles faces across the
  entire video. (This is Iron Law 2.)
- **Line 2 — `Gender: 男` or `Gender: 女`** (also accepts `male` / `female`).
  Drives voice selection. If omitted, gender is guessed from the profile text,
  which is unreliable, so always include it.
- **Line 3 — `Visual Profile (English): ...`** — a fixed, English-only
  appearance description. It must contain, in order and none omitted:
  1. gender/manner,
  2. explicit age (e.g. `early 20s`, `mid-teens`, `late 40s` — never vague or
     blank, or faces render too old; for young characters write `young` /
     `youthful` plus an age band),
  3. specific ethnicity (e.g. `Han Chinese`),
  4. at least 3 distinguishing bone/feature traits (eye spacing, eye shape,
     nose bridge, jaw shape, cheekbones, brows, lips).
  Then hairstyle + close-fitting clothing.
  Same-gender characters must be described clearly differently so faces are
  distinguishable. Do **not** just pile up beautiful/handsome/delicate.
  (Iron Law 4 — distinctiveness: at least 3 traits that set this face apart from
  every other character's.)
  Write **only permanent features + close-fitting clothing — no detachable
  props** (bags, weapons, phones, books), or the prop follows the character
  through every frame. (Iron Law 3.)

---

## Part 2 — Title Page

Placed inside `[START_OF_SCRIPT]`, after the character assets, before the scenes:

```
[Title]: <short title, about 12 characters>
[TitleImage]: <English poster-style image prompt>
```

- `[TitleImage]` must describe **pure imagery only** — no text/letters/
  calligraphy/typography words anywhere. End it with
  `no text, no letters, no calligraphy`. (Iron Law 9, which also governs every
  `Visual:` — see Key rules below.)

---

## Part 3 — Scene Sequence

Each scene is **exactly five lines, each alone on its own line**:

```
[Scene 1]
Type: Narration
Characters: 名字1, 名字2
Visual: <English FLUX image description>
Audio: <narration or dialogue line>
```

Field by field:

- **`[Scene N]`** — sequential scene number.
- **`Type:`** — one of:
  - `Narration` — voiceover over the visual.
  - `Dialogue - Name` — the named character speaks (e.g. `Type: Dialogue - 郭靖`). Do NOT use a `Speaker:` label.
  - `Silent` — a wordless "breathing" shot (establishing pan, atmosphere, an empty-scene beat; a silent reaction only if framed wide/from-behind, not a frontal face). No narration or dialogue. See the Silent-scene section below.
- **`Characters:`** — comma-separated names in frame, or `NONE`. Every name must
  be defined in a `[Character N]` block above; no undefined names. For narration
  scenes with multiple people, list them left-to-right matching the visual.
- **`Visual:`** — English image description. Whenever a defined character
  appears, write ethnicity + character name before the description (e.g.
  `Han Chinese warrior 郭靖`), never a generic `a warrior` / `a woman`, or FLUX
  defaults to Western faces. **Every Visual must also anchor time period, place,
  and ethnicity** (e.g. `Song-dynasty ancient China`, `1940s rural Ohio USA`,
  `present-day Tokyo`). Never write bare `soldiers / village / street / crowd` —
  FLUX will guess and drift to the wrong era, country, or ethnicity (e.g. a
  Song-dynasty village raid rendered as WWII German troops in a Soviet village).
  Historical/period pieces additionally anchor weapons and era style
  (`swords, no firearms, historical wuxia film still`); modern/sci-fi pieces
  anchor the matching clothing, architecture, and technology. This matters most
  for character-free environment/crowd scenes, which have no character profile
  to anchor them. (Iron Law 6.)
- **`Audio:`** — the spoken line, on a line that starts with the `Audio:` label.
  (The parser also accepts `Narration:` / `Dialogue:` as the label, but `Audio:`
  is standard.) Never write the spoken text as a bare unlabeled line.

---

## Key rules (Iron Laws / Dead Commands)

- **Dialogue scene = exactly one speaker, one face.** A `Type: Dialogue` scene
  lists only the speaker in `Characters:`, and `Visual:` shows only that one
  person as a clean, front-facing close-up (no dirt/mask/scar/veil), no second
  face in frame. This is required for lip-sync. To show a conversation, use
  consecutive single-person dialogue scenes (shot / reverse-shot). (Dead
  Command 6.)
- **Narration scene = free composition** — any camera angle (front/side/back,
  high/low), up to 4 people side by side. Encouraged to be cinematic.
- **Multi-person face-lock: max 4 people, narration only, side by side, no
  overlapping.**
- **Three-way order alignment (Iron Law 7):** in a multi-person scene, the
  order of names in `Characters:`, the left-to-right order in `Visual:`, and the
  reference-feed order must all match. Mark positions in `Visual:` with
  `Name on the left / on the right`. Misalignment locks the wrong face onto the
  wrong region.
- **Every scene must have both a `Visual:` line and an `Audio:` line.** (Iron
  Law 8.)
- **Anchor time, place, and ethnicity in every `Visual:` (Iron Law 6).** Never
  leave a scene generic enough for the model to guess the era, country, or
  ethnicity wrong. Period pieces also anchor weapons/era style (`no firearms`,
  `historical wuxia film still`). Character-free environment and crowd shots
  need this most.
- **No readable text anywhere in frame (Iron Law 9).** This governs
  `[TitleImage]` *and* every `Visual:`. FLUX cannot render correct text in any
  language, and its training data skews Latin, so an "ancient Chinese book" comes
  back covered in garbled English letters — which instantly breaks the period.
  So: (a) `[TitleImage]` describes pure imagery and ends with
  `no text, no letters, no calligraphy`; (b) whenever a `Visual:` includes a
  book, letter, plaque, sign, scroll, or inscription, state explicitly that it
  cannot be read — `closed`, `blurred`, `out of focus`, `seen from behind`,
  `text not legible`, `shallow depth of field`. Never write `pages turning`,
  `reading the letter`, or `close-up of the inscription`: those compositions ask
  the model to show writing it cannot spell. For Chinese books also specify the
  form: `thread-bound Chinese book, silk cover, vertical binding`.
- **Unhurried lines (Iron Law 11).** A per-scene length limit never means
  cramming a whole thought into one rushed sentence. One thought can and should
  unfold across several scenes — break at natural pauses and give each scene a
  single breath-unit (a clause, half a sentence, even a phrase). Three unhurried
  scenes for one sentence beats three sentences crushed into one scene. This
  keeps every scene within its limit while adding scenes naturally.
- **`NARRATOR`** is the reserved speaker for voiceover (no on-screen speaker);
  use it as the value after `Dialogue -` only if you truly mean an off-screen
  voice, otherwise use `Type: Narration`.

---

## Silent scenes (`Type: Silent`)

A silent scene is a wordless "breathing" shot that gives the ear a rest and lets
the picture and music carry the moment — an establishing pan (a temple, a
mansion, a battlefield), a silent emotional close-up, or a scene-setting caption
card. Use them sparingly to break up wall-to-wall narration (a common rhythm is
one silent shot every 8-12 spoken scenes).

Format — five lines, with two **optional** extra lines (`Caption:` and
`Duration:`) inserted between `Visual:` and `Audio:`:

```
[Scene N]
Type: Silent
Characters: NONE
Visual: <English image description>
Caption: <optional on-screen caption text, e.g. 嵩山少林·1678年5月>
Duration: <optional seconds, e.g. 6>
Audio: ""
```

- **`Audio:` must still be present**, written as empty quotes `""` (no narration).
- **`Caption:`** (optional) — burns a short on-screen caption (place/date/mood).
  Omit the line entirely if no caption is needed.
- **`Duration:`** (optional) — how many seconds the shot holds, decided by you
  per shot (e.g. a slow establishing pan can be longer). Integer or decimal.
  If omitted, the pipeline uses a sensible default (~4s).
- Silent scenes still obey the ethnicity rule and the single-person rule: if a
  person is shown, show exactly one, tagged with ethnicity + name.
- **Strongly prefer pure-environment Silent shots (`Characters: NONE`) — only
  scenery/objects/space in frame (mist, temple, market, doorway, candle flame,
  drifting cloud, empty room, snow road), no person at all.** The motion model
  only animates Silent shots where no frontal face is visible: a faceless shot
  becomes Wan i2v motion (subtle live movement — drifting snow, shifting light,
  a slow camera — i.e. the "breathing"). The moment a Silent shot shows a
  frontal face, the pipeline is forced to render it as a completely frozen still
  (no motion at all) to keep the mouth from moving — so the breathing is lost.
  Therefore: if a shot can be pure environment, never put a person in it;
  carry emotional pauses with atmosphere (candle, gauze curtain, doorway) or
  with a person shown **wide / from behind / in silhouette / in profile — never
  a close frontal face.** Pure-environment shots should be the majority of your
  Silent scenes.
- They still count toward the total scene count.

Silent scenes render as motion (in move mode) with no audio track, timed by
`Duration`.

- **Visual variety:** avoid many consecutive face close-ups. Intersperse
  establishing wide shots, action mid-shots, object/insert shots, and
  atmosphere shots.
- **Dramatic peaks (Iron Law 1):** identify the 2-4 moments the audience cares
  about most and slow down there — at least 7 consecutive scenes each, with
  facial close-ups, action broken into beats, atmosphere, and an emotional peak
  held on a Silent shot — to make them memory anchors. Peaks include signature
  set-pieces, romantic/sexual tension (testing, seduction, longing, parting),
  extreme emotion (shock, collapse, fury, despair, elation, reunion), action and
  life-or-death stakes (build → clash → reversal → decisive blow), and major
  turns (revelation, betrayal, choice: setup → eruption → aftermath). Transitional
  material (travel, housekeeping) gets compressed instead. Render romantic or
  sexual tension through cinematic restraint — eyes, bearing, light, proximity,
  a hand reaching and withdrawing — never explicit nudity.
- **Age words:** always give characters an explicit young/old age so faces don't
  drift old.

---

## Minimal valid example

```
[START_OF_SCRIPT]
[Character 1]: 郭靖
Gender: 男
Visual Profile (English): male, early 20s, young, Han Chinese, broad square face, thick straight brows, deep-set steady eyes, high cheekbones, strong square jaw, short black topknot, coarse brown tunic

[Title]: 射雕英雄
[TitleImage]: Cinematic Song-dynasty grassland at dawn, a lone archer silhouette, misty mountains, epic warm light, no text, no letters, no calligraphy

[Scene 1]
Type: Narration
Characters: NONE
Visual: Cinematic wide shot of a vast Mongolian grassland at dawn, mist over rolling hills, epic scale
Audio: 大漠孤烟，英雄初现。

[Scene 2]
Type: Dialogue - 郭靖
Characters: 郭靖
Visual: Frontal high-definition close-up of Han Chinese warrior 郭靖, steady determined eyes, front-facing, clean face
Audio: 我郭靖，绝不背信弃义。
[END_OF_SCRIPT]
```

---

## How itube generates screenplays (two paths, both produce this format)

1. **Apple Text Replacement macros** (`mzgg` / `xsgg` + `ggbase0/1/2/3`
   [+ `ggmove`]) — paste to a strong model (Claude/Gemini) to produce the four
   output files. Best for large works.
2. **`make_screenplay.py`** — local qwen generates a screenplay from raw prose:
   `./make_screenplay.py raw.txt out.screenplay.txt --book "NAME" --scenes 40 --characters 7`

Both must obey the format above so `make_video.py` can parse the result.
