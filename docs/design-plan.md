# DocScreen design plan

## Direction

DocScreen is a forensic examination bench for document reviewers: calm,
precise, trustworthy, and explicit about uncertainty. The interface treats
evidence as something to inspect rather than a verdict to consume. The only
bold visual surface is the darkroom evidence viewer; controls, metadata, and
tables stay quiet and structured.

## Tokens

### Colour

| Token | Value | Use |
|---|---|---|
| `bench` | `#ECEEF0` | Page background |
| `plate` | `#FFFFFF` | Panels and controls |
| `line` | `#D5D9DE` | Panel borders and dividers |
| `ink` | `#1B2330` | Primary text |
| `muted-ink` | `#5B6675` | Secondary text |
| `darkroom` | `#12161C` | Evidence viewer |
| `genuine` | `#1E7B5A` | Looks genuine |
| `closer-look` | `#B8761A` | Needs a closer look |
| `manipulated` | `#B42318` | Likely manipulated |
| `retake` | `#3E5C8A` | Retake photo |
| `focus` | `#2D6CDF` | Keyboard focus only |

The heat-map uses a magma-like perceptually uniform ramp from near-black
purple through magenta and orange to pale yellow. Every verdict signal pairs
colour with a word and an icon.

### Type

Atkinson Hyperlegible Next is self-hosted when available, with
`system-ui, sans-serif` as the fallback. The scale is deliberately small:

- `13px`: labels, table metadata, keyboard hints
- `15px`: body copy and controls
- `17px`: section headings
- `22px`: verdict and panel headings
- `32px`: primary risk presentation

Scores use tabular numerals. Sentence case is used everywhere.

### Shape and motion

- The viewer is sharp-edged because it is an instrument.
- Panels use a modest `8px` radius.
- Chips and status pills use a fully rounded radius.
- Borders establish hierarchy; shadows are rare and shallow.
- Light, dark, and high-contrast themes use the same structure.
- Reduced-motion users receive instant state changes and no decorative motion.

## Wireframes

### Desktop, 1440px

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ DocScreen / examination bench                    Theme  Help  Clear uploads │
├───────────────┬───────────────────────────────────────┬─────────────────────┤
│ HISTORY       │ EVIDENCE VIEWER                       │ VERDICT             │
│               │ ┌───────────────────────────────────┐ │ Looks genuine       │
│ + New screen  │ │                                   │ │ Risk band  0.12–0.28│
│               │ │       document + heat-map         │ │ Confidence  clear    │
│ Today         │ │             darkroom                │ │ Decision support... │
│ genuine       │ │                                   │ │                     │
│ photo edit    │ └───────────────────────────────────┘ │ Reasons             │
│               │ [layers] [opacity] [compare] [?]       │ 1. ...              │
│ Earlier       │                                        │ 2. ...              │
│ ...           │ ┌──────────────┐ ┌─────────────────┐  │                     │
│               │ │ upload plate │ │ pipeline stages │  │ MODULE BREAKDOWN    │
│               │ └──────────────┘ └─────────────────┘  │ fields / decision   │
└───────────────┴───────────────────────────────────────┴─────────────────────┘
```

### Mobile, 390px

```text
┌──────────────────────────────┐
│ DocScreen       history  ... │
├──────────────────────────────┤
│ EVIDENCE VIEWER              │
│ ┌──────────────────────────┐ │
│ │      darkroom image      │ │
│ └──────────────────────────┘ │
│ [layers] [opacity] [compare] │
├──────────────────────────────┤
│ Verdict bottom sheet          │
│ Looks genuine   risk band    │
│ reasons / modules / fields   │
└──────────────────────────────┘
```

The history rail becomes a drawer. Results become a bottom sheet while the
viewer stays first. Upload remains reachable from the empty viewer and from
the persistent “New screen” action.

## Interaction principles

1. Make the next action explicit when a state is empty, loading, or failed.
2. Show evidence provenance beside every reason and module.
3. Use the image as the shared navigation surface: reason hover highlights
   regions, region selection scrolls to the reason, and layer controls stay
   close to the viewer.
4. Never turn a confidence score into a verdict. Explain confidence in a
   tooltip and keep the “Decision support, not proof of forgery” line visible.
5. Keep reviewer decisions local to the result and make clear that the human
   decides.
6. Preserve keyboard access, visible focus, semantic headings, and reduced
   motion.

## Avoid-list review and revision

The plan was checked against the requested avoid list. It does not use a
generic hero banner, gradient wash, decorative numbering, all-caps eyebrow
labels, middle-dot metadata, identical card treatments, arrow buttons, or
entrance animations. The only numbered elements are evidence region markers
and ranked reasons because those numbers are functional navigation aids. The
darkroom is the one high-contrast visual anchor; the rest of the system uses
quiet plates and borders instead of promotional card styling.
