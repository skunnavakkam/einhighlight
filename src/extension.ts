import * as vscode from 'vscode';

// Einops function names to look for
const EINOPS_FUNCTIONS = ['rearrange', 'reduce', 'repeat', 'einsum', 'pack', 'unpack'];

interface DimensionInfo {
    name: string;
    range: vscode.Range;
    isLeftSide: boolean;
}

interface EinopsPattern {
    fullRange: vscode.Range;
    leftDimensions: DimensionInfo[];
    rightDimensions: DimensionInfo[];
    arrowPosition: number;
}

// Decoration types for different dimension states
let matchedDecorationTypes: vscode.TextEditorDecorationType[] = [];
let createdDecorationType: vscode.TextEditorDecorationType;
let deletedDecorationType: vscode.TextEditorDecorationType;

// Default color palette (One Dark inspired)
const DEFAULT_COLORS = [
    '#61AFEF', // blue
    '#E5C07B', // yellow
    '#C678DD', // purple
    '#98C379', // green
    '#E06C75', // red
    '#56B6C2', // cyan
    '#D19A66', // orange
    '#BE5046', // dark red
];

export function activate(context: vscode.ExtensionContext) {
    console.log('Einops Highlighter activated');

    // Initialize decoration types
    initializeDecorations();

    // Register event handlers
    let activeEditor = vscode.window.activeTextEditor;

    if (activeEditor) {
        triggerUpdateDecorations(activeEditor);
    }

    // Update decorations when active editor changes
    context.subscriptions.push(
        vscode.window.onDidChangeActiveTextEditor(editor => {
            activeEditor = editor;
            if (editor) {
                triggerUpdateDecorations(editor);
            }
        })
    );

    // Update decorations when document content changes
    context.subscriptions.push(
        vscode.workspace.onDidChangeTextDocument(event => {
            if (activeEditor && event.document === activeEditor.document) {
                triggerUpdateDecorations(activeEditor);
            }
        })
    );

    // Update decorations when configuration changes
    context.subscriptions.push(
        vscode.workspace.onDidChangeConfiguration(event => {
            if (event.affectsConfiguration('einopsHighlighter')) {
                initializeDecorations();
                if (activeEditor) {
                    triggerUpdateDecorations(activeEditor);
                }
            }
        })
    );
}

function initializeDecorations() {
    // Dispose existing decoration types
    matchedDecorationTypes.forEach(d => d.dispose());
    if (createdDecorationType) createdDecorationType.dispose();
    if (deletedDecorationType) deletedDecorationType.dispose();

    // Get configuration
    const config = vscode.workspace.getConfiguration('einopsHighlighter');
    const colors: string[] = config.get('colorPalette') || DEFAULT_COLORS;

    // Create decoration types for matched dimensions (each gets a unique color)
    matchedDecorationTypes = colors.map(color =>
        vscode.window.createTextEditorDecorationType({
            color: color,
            fontWeight: 'normal',
        })
    );

    // Created dimensions (only on right side) - bold with a distinctive color
    createdDecorationType = vscode.window.createTextEditorDecorationType({
        fontWeight: 'bold',
        color: '#98C379', // green for creation
        textDecoration: 'underline',
    });

    // Deleted dimensions (only on left side) - bold with a distinctive color
    deletedDecorationType = vscode.window.createTextEditorDecorationType({
        fontWeight: 'bold',
        color: '#E06C75', // red for deletion
        fontStyle: 'italic',
    });
}

let timeout: NodeJS.Timeout | undefined = undefined;

function triggerUpdateDecorations(editor: vscode.TextEditor) {
    if (timeout) {
        clearTimeout(timeout);
    }
    timeout = setTimeout(() => updateDecorations(editor), 100);
}

function updateDecorations(editor: vscode.TextEditor) {
    if (!editor || editor.document.languageId !== 'python') {
        return;
    }

    const config = vscode.workspace.getConfiguration('einopsHighlighter');
    if (!config.get('enabled', true)) {
        return;
    }

    const text = editor.document.getText();
    const patterns = findEinopsPatterns(text, editor.document);

    // Collect decorations by type
    const matchedDecorations: vscode.DecorationOptions[][] = matchedDecorationTypes.map(() => []);
    const createdDecorations: vscode.DecorationOptions[] = [];
    const deletedDecorations: vscode.DecorationOptions[] = [];

    for (const pattern of patterns) {
        // Find matching dimensions
        const leftNames = new Set(pattern.leftDimensions.map(d => d.name));
        const rightNames = new Set(pattern.rightDimensions.map(d => d.name));

        // Get matched dimension names
        const matchedNames = [...leftNames].filter(name => rightNames.has(name));

        // Assign colors to matched dimensions
        const colorMap = new Map<string, number>();
        matchedNames.forEach((name, index) => {
            colorMap.set(name, index % matchedDecorationTypes.length);
        });

        // Process left dimensions
        for (const dim of pattern.leftDimensions) {
            if (colorMap.has(dim.name)) {
                const colorIndex = colorMap.get(dim.name)!;
                matchedDecorations[colorIndex].push({ range: dim.range });
            } else {
                // Deleted dimension (only on left)
                deletedDecorations.push({ range: dim.range });
            }
        }

        // Process right dimensions
        for (const dim of pattern.rightDimensions) {
            if (colorMap.has(dim.name)) {
                const colorIndex = colorMap.get(dim.name)!;
                matchedDecorations[colorIndex].push({ range: dim.range });
            } else {
                // Created dimension (only on right)
                createdDecorations.push({ range: dim.range });
            }
        }
    }

    // Apply decorations
    matchedDecorationTypes.forEach((decorationType, index) => {
        editor.setDecorations(decorationType, matchedDecorations[index]);
    });
    editor.setDecorations(createdDecorationType, createdDecorations);
    editor.setDecorations(deletedDecorationType, deletedDecorations);
}

function findEinopsPatterns(text: string, document: vscode.TextDocument): EinopsPattern[] {
    const patterns: EinopsPattern[] = [];

    // Regex to find einops function calls with pattern strings
    // Matches: rearrange(x, 'pattern') or rearrange(x, "pattern")
    // The pattern is the SECOND argument (after tensor)
    const functionPattern = new RegExp(
        `(?:${EINOPS_FUNCTIONS.join('|')})\\s*\\([^,]*,\\s*(['"\`])([^'"\`]+)\\1`,
        'g'
    );

    let match;
    while ((match = functionPattern.exec(text)) !== null) {
        const patternString = match[2];
        // Find where the pattern string actually starts in the match
        const quoteChar = match[1];
        const patternStart = match.index + match[0].indexOf(quoteChar) + 1;

        const parsedPattern = parseEinopsPattern(patternString, patternStart, document);
        if (parsedPattern) {
            patterns.push(parsedPattern);
        }
    }

    // Match einops Layer classes where pattern is the FIRST argument
    // e.g., Rearrange('b c h w -> b (c h w)')
    // e.g., Reduce('b c h w -> b c', 'mean')
    // e.g., EinMix('b h w c -> b h w c_out', ...)
    const layerClasses = ['Rearrange', 'Reduce', 'EinMix', 'Repeat'];
    const layerPattern = new RegExp(
        `(?:${layerClasses.join('|')})\\s*\\(\\s*(['"\`])([^'"\`]+)\\1`,
        'g'
    );

    while ((match = layerPattern.exec(text)) !== null) {
        const patternString = match[2];
        // Find where the pattern string actually starts in the match
        const quoteChar = match[1];
        const patternStart = match.index + match[0].indexOf(quoteChar) + 1;

        const parsedPattern = parseEinopsPattern(patternString, patternStart, document);
        if (parsedPattern) {
            patterns.push(parsedPattern);
        }
    }

    return patterns;
}

function parseEinopsPattern(pattern: string, startOffset: number, document: vscode.TextDocument): EinopsPattern | null {
    // Find the arrow
    const arrowMatch = pattern.match(/->/);
    if (!arrowMatch || arrowMatch.index === undefined) {
        return null;
    }

    const arrowIndex = arrowMatch.index;
    const leftPart = pattern.substring(0, arrowIndex);
    const rightPart = pattern.substring(arrowIndex + 2);

    const leftDimensions = extractDimensions(leftPart, startOffset, document, true);
    const rightDimensions = extractDimensions(rightPart, startOffset + arrowIndex + 2, document, false);

    const startPos = document.positionAt(startOffset);
    const endPos = document.positionAt(startOffset + pattern.length);

    return {
        fullRange: new vscode.Range(startPos, endPos),
        leftDimensions,
        rightDimensions,
        arrowPosition: arrowIndex,
    };
}

function extractDimensions(part: string, startOffset: number, document: vscode.TextDocument, isLeftSide: boolean): DimensionInfo[] {
    const dimensions: DimensionInfo[] = [];

    // Match dimension names (alphanumeric identifiers, excluding numbers-only)
    // Handles: regular dims, dims with underscores, numbered dims like h1, w2
    // Also handles parenthesized groups like (h w)
    const dimPattern = /[a-zA-Z_][a-zA-Z0-9_]*/g;

    let match;
    while ((match = dimPattern.exec(part)) !== null) {
        const name = match[0];
        const dimStart = startOffset + match.index;
        const dimEnd = dimStart + name.length;

        const startPos = document.positionAt(dimStart);
        const endPos = document.positionAt(dimEnd);

        dimensions.push({
            name,
            range: new vscode.Range(startPos, endPos),
            isLeftSide,
        });
    }

    return dimensions;
}

export function deactivate() {
    // Clean up decoration types
    matchedDecorationTypes.forEach(d => d.dispose());
    if (createdDecorationType) createdDecorationType.dispose();
    if (deletedDecorationType) deletedDecorationType.dispose();
}

