## Einops Highlighter (VS Code Extension)

Highlights axes in einops patterns so matching axes share the same color, and unmatched axes (added or removed) are highlighted in red.

### Features

- Colors identical axis names consistently across both sides of an einops pattern.
- Highlights axes present on only one side in red.
- Works with `rearrange`, `reduce`, `repeat`, `pack`, and `unpack` heuristically in Python/TS code.

### How it works

The extension searches for einops-like calls with a string pattern. It tokenizes the `'left -> right'` pattern to extract axis names and applies semantic decorations.

### Install & Build

Requires Bun.

```bash
bun install
bun run build
```

Then press F5 in VS Code to run the extension in a new Extension Development Host.

### Settings

- `einopsHighlighter.enabled` (default: true): Enable/disable the highlighter.
- `einopsHighlighter.languages` (default: ["python", "plaintext", "javascript", "typescript"]): Language IDs where highlighting runs.
- `einopsHighlighter.debounceMs` (default: 200): Debounce window for updates.

### Limitations

- Heuristic parsing: complex f-strings, template strings, or concatenations may not be detected.
- Axis detection is token-based; expressions or numeric constants are ignored.
- Does not analyze runtime code; purely static text matching.


