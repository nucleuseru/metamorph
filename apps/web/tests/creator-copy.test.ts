import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  DEFAULT_VIDEO_PRESET,
  STYLE_SUGGESTIONS,
  composeVideoPrompt,
  findMatchingPreset,
} from "../src/lib/creator-copy.ts";

describe("grounded video prompt composition", () => {
  test("returns base preset unchanged when character has no appearance description", () => {
    assert.equal(composeVideoPrompt(DEFAULT_VIDEO_PRESET.value, null), DEFAULT_VIDEO_PRESET.value);
    assert.equal(composeVideoPrompt(DEFAULT_VIDEO_PRESET.value, "   "), DEFAULT_VIDEO_PRESET.value);
  });

  test("injects shorthand character traits cleanly into any selected preset", () => {
    const traits =
      "shoulder-length curly dark brown hair, tailored navy blazer over cream shirt and navy trousers.";
    const composed = composeVideoPrompt(DEFAULT_VIDEO_PRESET.value, traits);
    assert.ok(composed.includes("from the reference image, featuring shoulder-length curly"));
    assert.ok(composed.includes("matching lower garments"));
    assert.equal(findMatchingPreset(composed, traits)?.label, DEFAULT_VIDEO_PRESET.label);

    const charOnly = STYLE_SUGGESTIONS[0]!;
    const composedCharOnly = composeVideoPrompt(charOnly.value, traits);
    assert.ok(composedCharOnly.includes("keeping the original clothing"));
    assert.equal(findMatchingPreset(composedCharOnly, traits)?.label, charOnly.label);
  });

  test("preserves full custom edit directives on the default preset", () => {
    const fullDirective =
      "Replace the seated man with the silver-haired knight wearing steel armor, keeping lighting unchanged.";
    assert.equal(composeVideoPrompt(DEFAULT_VIDEO_PRESET.value, fullDirective), fullDirective);
    assert.equal(
      findMatchingPreset(fullDirective, fullDirective)?.label,
      DEFAULT_VIDEO_PRESET.label,
    );
  });
});
