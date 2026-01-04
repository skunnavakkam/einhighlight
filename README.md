# Einops Syntax Highlighter

A VS Code extension that provides intelligent syntax highlighting for [einops](https://github.com/arogozhnikov/einops) tensor operation patterns.

## Features

- **Matched Dimensions**: Dimensions that appear on both sides of the `->` arrow get the same color, making it easy to track tensor reshaping
- **Created Dimensions**: Dimensions that only appear on the right side (new dimensions) are shown in **bold green with underline**
- **Deleted Dimensions**: Dimensions that only appear on the left side (reduced/removed) are shown in **bold red italic**

![Demo](demo.png)

## Supported Functions

The extension highlights patterns in these einops functions:

- `rearrange()`
- `reduce()`
- `repeat()`
- `einsum()`
- `pack()`
- `unpack()`

And einops layer classes:

- `Rearrange()`
- `Reduce()`
- `EinMix()`

## Example

```python
from einops import rearrange, reduce, repeat

# 'b' and 'c' are matched (same color on both sides)
# 'h' and 'w' are deleted (bold red italic - they're reduced)
x = reduce(tensor, 'b c h w -> b c', 'mean')

# 'b' and 'c' are matched
# 'h' and 'w' are created (bold green underline - new dimensions)
x = repeat(tensor, 'b c -> b c h w', h=4, w=4)

# All dimensions matched - each pair gets a distinct color
x = rearrange(tensor, 'b c h w -> b h w c')
```

## Installation

### From VSIX (Local)

1. Clone this repository
2. Install dependencies:
   ```bash
   bun install
   ```
3. Compile:
   ```bash
   bun run compile
   ```
4. Package the extension:
   ```bash
   bunx vsce package
   ```
5. Install the `.vsix` file in VS Code:
   - Open Command Palette (`Cmd+Shift+P` / `Ctrl+Shift+P`)
   - Run "Extensions: Install from VSIX..."
   - Select the generated `.vsix` file

### Development

1. Open this folder in VS Code
2. Run `bun install`
3. Press `F5` to launch the Extension Development Host
4. Open any Python file with einops patterns

## Configuration

| Setting                          | Default   | Description                                |
| -------------------------------- | --------- | ------------------------------------------ |
| `einopsHighlighter.enabled`      | `true`    | Enable/disable the highlighter             |
| `einopsHighlighter.colorPalette` | See below | Array of hex colors for matched dimensions |

### Default Color Palette

```json
[
  "#61AFEF",  // blue
  "#E5C07B",  // yellow
  "#C678DD",  // purple
  "#98C379",  // green
  "#E06C75",  // red
  "#56B6C2",  // cyan
  "#D19A66",  // orange
  "#BE5046"   // dark red
]
```

## How It Works

The extension parses einops pattern strings and:

1. Identifies dimensions on the left side of `->`
2. Identifies dimensions on the right side of `->`
3. Matches dimensions that appear on both sides
4. Assigns consistent colors to matched dimension pairs
5. Applies bold styling to created/deleted dimensions

## License

MIT

