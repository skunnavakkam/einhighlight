import * as vscode from 'vscode';

type AxisGroup = {
  name: string;
  ranges: vscode.Range[];
};

// Use VS Code's rainbow bracket theme colors to maximize diversity
const RAINBOW_THEME_KEYS: string[] = [
  'editorBracketHighlight.foreground1',
  'editorBracketHighlight.foreground2',
  'editorBracketHighlight.foreground3',
  'editorBracketHighlight.foreground4',
  'editorBracketHighlight.foreground5',
  'editorBracketHighlight.foreground6',
];

// Fallback hex colors roughly matching common rainbow bracket themes
const FALLBACK_RAINBOW: string[] = [
  '#ffd700', // gold
  '#da70d6', // orchid
  '#87cefa', // light sky blue
  '#32cd32', // lime green
  '#ffa07a', // light salmon
  '#00ced1', // dark turquoise
];

const REMOVED_COLOR = '#ff4d4f';

function isEnabled(): boolean {
  return vscode.workspace.getConfiguration('einopsHighlighter').get<boolean>('enabled', true);
}

function languages(): string[] {
  return vscode.workspace.getConfiguration('einopsHighlighter').get<string[]>('languages', ['python']);
}

function debounce<T extends (...args: any[]) => void>(fn: T, waitMs: number): T {
  let timeout: NodeJS.Timeout | undefined;
  return function(this: any, ...args: any[]) {
    if (timeout) clearTimeout(timeout);
    timeout = setTimeout(() => fn.apply(this, args), waitMs);
  } as T;
}

function findEinopsPatterns(text: string): { ranges: vscode.Range[]; leftRightPairs: Array<{ left: string; right: string; range: vscode.Range }>; } {
  const leftRightPairs: Array<{ left: string; right: string; range: vscode.Range }> = [];
  const ranges: vscode.Range[] = [];
  // Heuristic regexes to find einops-like calls across languages
  // Matches patterns like: rearrange(x, 'b c h w -> b (c h) w')
  // Support qualified calls like einops.rearrange and triple quotes
  const patterns: RegExp[] = [
    /(?:^|[^A-Za-z0-9_])(einops\s*\.)?(rearrange|reduce|repeat|pack|unpack)\s*\(\s*[^)]*?'''([\s\S]*?)'''/g,
    /(?:^|[^A-Za-z0-9_])(einops\s*\.)?(rearrange|reduce|repeat|pack|unpack)\s*\(\s*[^)]*?"""([\s\S]*?)"""/g,
    /(?:^|[^A-Za-z0-9_])(einops\s*\.)?(rearrange|reduce|repeat|pack|unpack)\s*\(\s*[^)]*?'([\s\S]*?)'/g,
    /(?:^|[^A-Za-z0-9_])(einops\s*\.)?(rearrange|reduce|repeat|pack|unpack)\s*\(\s*[^)]*?"([\s\S]*?)"/g,
  ];

  for (const regex of patterns) {
    let match: RegExpExecArray | null;
    while ((match = regex.exec(text)) !== null) {
      const pattern = match[match.length - 1];
      const op = match[2];
      // compute range by locating captured text within match[0]
      const relStart = match[0].lastIndexOf(pattern);
      const start = indexToPosition(text, match.index + relStart);
      const end = indexToPosition(text, match.index + relStart + pattern.length);
      const range = new vscode.Range(start, end);
      ranges.push(range);

      const arrowIdx = pattern.indexOf('->');
      if (arrowIdx !== -1) {
        const left = pattern.slice(0, arrowIdx).trim();
        const right = pattern.slice(arrowIdx + 2).trim();
        leftRightPairs.push({ left, right, range });
      } else if (op === 'pack' || op === 'unpack') {
        // pack/unpack use lists of axes, treat as single side
        leftRightPairs.push({ left: pattern.trim(), right: '', range });
      }
    }
  }

  return { ranges, leftRightPairs };
}

function indexToPosition(text: string, index: number): vscode.Position {
  let line = 0;
  let col = 0;
  for (let i = 0; i < index; i++) {
    if (text.charCodeAt(i) === 10) {
      line += 1;
      col = 0;
    } else {
      col += 1;
    }
  }
  return new vscode.Position(line, col);
}

function tokenizeAxes(side: string): string[] {
  // Split by spaces, parentheses, commas; keep tokens that look like axis names
  // Axis tokens are sequences of letters, numbers, and underscores starting with a letter
  const tokens = side
    .split(/[^A-Za-z0-9_]+/)
    .map(t => t.trim())
    .filter(t => /^[A-Za-z][A-Za-z0-9_]*$/.test(t));
  return tokens;
}

function computeAxisMap(left: string, right: string) {
  const leftAxes = tokenizeAxes(left);
  const rightAxes = tokenizeAxes(right);
  const leftSet = new Set(leftAxes);
  const rightSet = new Set(rightAxes);

  const common = new Set<string>();
  leftAxes.forEach(a => { if (rightSet.has(a)) common.add(a); });

  const removed = new Set<string>();
  leftAxes.forEach(a => { if (!rightSet.has(a)) removed.add(a); });

  const added = new Set<string>();
  rightAxes.forEach(a => { if (!leftSet.has(a)) added.add(a); });

  return { leftAxes, rightAxes, common, removed, added };
}

function* iterateTokenRanges(doc: vscode.TextDocument, fullRange: vscode.Range, text: string): IterableIterator<{ token: string; range: vscode.Range }>{
  const baseOffset = doc.offsetAt(fullRange.start);
  const regex = /[A-Za-z][A-Za-z0-9_]*/g;
  let m: RegExpExecArray | null;
  while ((m = regex.exec(text)) !== null) {
    const token = m[0];
    const start = doc.positionAt(baseOffset + m.index);
    const end = doc.positionAt(baseOffset + m.index + token.length);
    yield { token, range: new vscode.Range(start, end) };
  }
}

function djb2Hash(input: string): number {
  let hash = 5381;
  for (let i = 0; i < input.length; i++) {
    hash = ((hash << 5) + hash) ^ input.charCodeAt(i); // hash * 33 ^ c
  }
  return hash >>> 0;
}

function buildAxisColorIndex(doc: vscode.TextDocument, pairs: Array<{ left: string; right: string; range: vscode.Range }>, paletteSize: number): Map<string, number> {
  const axisToIndex = new Map<string, number>();
  let nextIndex = 0;
  for (const pair of pairs) {
    const { left, right, range } = pair;
    const { common } = computeAxisMap(left, right);
    const fullText = doc.getText(range);
    for (const { token } of iterateTokenRanges(doc, range, fullText)) {
      if (common.has(token) && !axisToIndex.has(token)) {
        // Assign in encounter order using rainbow sequence
        axisToIndex.set(token, nextIndex % paletteSize);
        nextIndex += 1;
      }
    }
  }
  // Fallback stable hashing for any remaining axes if needed
  for (const pair of pairs) {
    const { left, right } = pair;
    const tokens = new Set([...tokenizeAxes(left), ...tokenizeAxes(right)]);
    for (const t of tokens) {
      if (!axisToIndex.has(t)) {
        axisToIndex.set(t, djb2Hash(t) % paletteSize);
      }
    }
  }
  return axisToIndex;
}

function collectDecorationRanges(
  doc: vscode.TextDocument,
  pairs: Array<{ left: string; right: string; range: vscode.Range }>,
  axisToIndex: Map<string, number>,
  paletteSize: number,
): { colorRanges: vscode.Range[][]; redRanges: vscode.Range[] } {
  const colorRanges: vscode.Range[][] = Array.from({ length: paletteSize }, () => []);
  const redRanges: vscode.Range[] = [];

  for (const pair of pairs) {
    const { left, right, range } = pair;
    const { common, removed, added } = computeAxisMap(left, right);
    const fullText = doc.getText(range);
    for (const { token, range: r } of iterateTokenRanges(doc, range, fullText)) {
      if (common.has(token)) {
        const idx = axisToIndex.get(token) ?? 0;
        colorRanges[idx].push(r);
      } else if (removed.has(token) || added.has(token)) {
        redRanges.push(r);
      }
    }
  }

  return { colorRanges, redRanges };
}

function clearAllDecorations(editor: vscode.TextEditor, decos: vscode.TextEditorDecorationType[]) {
  for (const d of decos) editor.setDecorations(d, []);
}

let disposables: vscode.Disposable[] = [];

export function activate(context: vscode.ExtensionContext) {
  const removedDecoration = vscode.window.createTextEditorDecorationType({
    color: REMOVED_COLOR,
    fontWeight: 'bold',
    rangeBehavior: vscode.DecorationRangeBehavior.ClosedClosed,
  });

  const rainbowDecorations = RAINBOW_THEME_KEYS.map((key, i) =>
    vscode.window.createTextEditorDecorationType({
      color: FALLBACK_RAINBOW[i % FALLBACK_RAINBOW.length],
      textDecoration: `underline solid ${FALLBACK_RAINBOW[i % FALLBACK_RAINBOW.length]}`,
      rangeBehavior: vscode.DecorationRangeBehavior.ClosedClosed,
    })
  );

  function updateEditor(editor: vscode.TextEditor | undefined) {
    if (!editor) return;
    const doc = editor.document;
    if (!languages().includes(doc.languageId)) return;
    if (!isEnabled()) return;

    // Clear existing decorations
    clearAllDecorations(editor, [removedDecoration, ...rainbowDecorations]);

    const text = doc.getText();
    const { leftRightPairs } = findEinopsPatterns(text);
    if (leftRightPairs.length === 0) return;

    const axisToIndex = buildAxisColorIndex(doc, leftRightPairs, RAINBOW_THEME_KEYS.length);
    const { colorRanges, redRanges } = collectDecorationRanges(doc, leftRightPairs, axisToIndex, RAINBOW_THEME_KEYS.length);

    for (let i = 0; i < rainbowDecorations.length; i++) {
      editor.setDecorations(rainbowDecorations[i], colorRanges[i]);
    }
    editor.setDecorations(removedDecoration, redRanges);
  }

  const debouncedUpdate = debounce(() => updateEditor(vscode.window.activeTextEditor), vscode.workspace.getConfiguration('einopsHighlighter').get<number>('debounceMs', 200));

  disposables.push(
    vscode.window.onDidChangeActiveTextEditor(() => updateEditor(vscode.window.activeTextEditor)),
    vscode.workspace.onDidChangeTextDocument(debouncedUpdate),
    vscode.workspace.onDidOpenTextDocument(() => updateEditor(vscode.window.activeTextEditor)),
  );

  // Initial run
  updateEditor(vscode.window.activeTextEditor);

  context.subscriptions.push(...disposables);
}

export function deactivate() {
  for (const d of disposables) d.dispose();
  disposables = [];
}


